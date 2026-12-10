#!/usr/bin/env python3
"""Prepare, train, and run an RVC model for WANGPEIYU -> YUSHUYAN conversion."""

import argparse
import datetime
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_RVC_ROOT = ROOT / "third_party" / "RVC-WebUI"
DEFAULT_DATASET = ROOT / "rvc_dataset" / "yushuyan"
DEFAULT_EXPERIMENT = "yushuyan_rvc"
AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg"}
EXECUTION_LOG = ROOT / "GPT_exed.txt"


def log_execution(command, cwd):
    timestamp = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    printable = " ".join(subprocess.list2cmdline([str(part)]) for part in command)
    working_directory = Path(cwd or ROOT).resolve()
    with EXECUTION_LOG.open("a", encoding="utf-8") as log:
        log.write(f"[{timestamp}] cwd={working_directory}\n{printable}\n\n")


def run(command, cwd=None, dry_run=False, extra_env=None):
    printable = " ".join(subprocess.list2cmdline([str(part)]) for part in command)
    print(f"+ {printable}")
    if not dry_run:
        log_execution(command, cwd)
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        if cwd:
            existing = env.get("PYTHONPATH")
            env["PYTHONPATH"] = (
                f"{cwd}{os.pathsep}{existing}" if existing else str(cwd)
            )
        subprocess.run(
            [str(part) for part in command],
            cwd=cwd,
            env=env,
            check=True,
        )


def require_file(path, purpose):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {purpose}: {path}")


def require_rvc(rvc_root):
    require_file(rvc_root / "train" / "train.py", "RVC checkout")
    require_file(rvc_root / "infer" / "cli.py", "RVC inference CLI")


def separate_vocals(python, source, output_dir, device, dry_run):
    run(
        [
            python, "-m", "demucs", "-n", "htdemucs",
            "--two-stems", "vocals", "--float32", "--device", device,
            "--out", output_dir, source,
        ],
        dry_run=dry_run,
        extra_env={"TORCH_HOME": str(ROOT / "tmp" / "demucs_cache")},
    )
    stems = output_dir / "htdemucs" / source.stem
    vocals, accompaniment = stems / "vocals.wav", stems / "no_vocals.wav"
    if not dry_run:
        require_file(vocals, "separated vocals")
    return vocals, accompaniment


def setup(args):
    rvc_root = args.rvc_root
    if rvc_root.exists():
        require_rvc(rvc_root)
        print(f"Using existing RVC checkout: {rvc_root}")
    else:
        rvc_root.parent.mkdir(parents=True, exist_ok=True)
        run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git",
                rvc_root,
            ],
            dry_run=args.dry_run,
        )

    print("\nUse the repository env/ Python 3.12 environment. Required model assets:")
    print("  assets/hubert_base/")
    print("  assets/rmvpe/rmvpe.pt")
    print("  assets/pretrained_v2/f0G40k.pth")
    print("  assets/pretrained_v2/f0D40k.pth")
    print("  logs/mute/")
    print("\nThe exact download commands are documented in:")
    print(f"  {rvc_root / 'README.md'}")


def prepare(args):
    source_dir = args.source.expanduser().resolve()
    output_dir = args.dataset.expanduser().resolve()
    if not source_dir.is_dir():
        raise NotADirectoryError(f"Target-speaker directory not found: {source_dir}")

    files = sorted(
        path for path in source_dir.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"No supported audio files in {source_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    converted = 0
    skipped = 0
    for index, source in enumerate(files, 1):
        output = output_dir / f"{index:03d}_{source.stem}.wav"
        if output.exists() and not args.overwrite:
            skipped += 1
            continue
        if args.vocals_only:
            separated_dir = output_dir.parent / (output_dir.name + "_separated") / f"{index:03d}"
            source, _ = separate_vocals(
                args.python, source, separated_dir, args.separation_device,
                args.dry_run,
            )
        temporary_output = output.with_suffix(".partial.wav")
        run(
            [
                args.ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                source,
                "-vn",
                "-ac",
                "1",
                "-ar",
                "40000",
                "-c:a",
                "pcm_s16le",
                temporary_output,
            ],
            dry_run=args.dry_run,
        )
        if not args.dry_run:
            temporary_output.replace(output)
        converted += 1

    print(f"Prepared {converted} files; skipped {skipped} existing files.")
    if args.vocals_only:
        print("Prepared vocals only; separated accompaniment is not used for training.")
    else:
        print("For good results these WAV files must contain vocals with weak/no accompaniment.")
        print("If the source MP3s include accompaniment, separate vocals before training.")


def validate_training_assets(rvc_root):
    required = [
        (rvc_root / "assets" / "hubert_base" / "pytorch_model.bin", "HuBERT model"),
        (rvc_root / "assets" / "rmvpe" / "rmvpe.pt", "RMVPE model"),
        (rvc_root / "assets" / "pretrained_v2" / "f0G40k.pth", "pretrained generator"),
        (rvc_root / "assets" / "pretrained_v2" / "f0D40k.pth", "pretrained discriminator"),
        (rvc_root / "logs" / "mute" / "0_gt_wavs" / "mute40k.wav", "mute training sample"),
    ]
    for path, purpose in required:
        require_file(path, purpose)


def write_training_files(rvc_root, experiment, dry_run):
    experiment_dir = rvc_root / "logs" / experiment
    gt_dir = experiment_dir / "0_gt_wavs"
    feature_dir = experiment_dir / "3_feature768"
    f0_dir = experiment_dir / "2a_f0"
    f0nsf_dir = experiment_dir / "2b-f0nsf"
    names = sorted(
        {path.stem for path in gt_dir.glob("*.wav")}
        & {path.stem for path in feature_dir.glob("*.npy")}
        & {path.name.removesuffix(".wav.npy") for path in f0_dir.glob("*.wav.npy")}
        & {path.name.removesuffix(".wav.npy") for path in f0nsf_dir.glob("*.wav.npy")}
    )
    if not names and not dry_run:
        raise RuntimeError("No aligned RVC training features were generated.")

    lines = [
        f"{gt_dir / (name + '.wav')}|"
        f"{feature_dir / (name + '.npy')}|"
        f"{f0_dir / (name + '.wav.npy')}|"
        f"{f0nsf_dir / (name + '.wav.npy')}|0"
        for name in names
    ]
    mute = rvc_root / "logs" / "mute"
    mute_line = (
        f"{mute / '0_gt_wavs' / 'mute40k.wav'}|"
        f"{mute / '3_feature768' / 'mute.npy'}|"
        f"{mute / '2a_f0' / 'mute.wav.npy'}|"
        f"{mute / '2b-f0nsf' / 'mute.wav.npy'}|0"
    )
    lines.extend([mute_line, mute_line])

    # Official RVC v2 uses the v1 40 kHz data/model layout; only 32/48 kHz
    # have separate v2 config files.
    config_source = rvc_root / "configs" / "v1" / "40k.json"
    require_file(config_source, "RVC 40k config")
    if dry_run:
        print(f"+ write {experiment_dir / 'filelist.txt'}")
        print(f"+ copy {config_source} -> {experiment_dir / 'config.json'}")
        return

    experiment_dir.mkdir(parents=True, exist_ok=True)
    (experiment_dir / "filelist.txt").write_text("\n".join(lines), encoding="utf-8")
    config = json.loads(config_source.read_text(encoding="utf-8"))
    (experiment_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def train(args):
    rvc_root = args.rvc_root.expanduser().resolve()
    dataset = args.dataset.expanduser().resolve()
    require_rvc(rvc_root)
    if not dataset.is_dir():
        raise NotADirectoryError(f"Prepared target dataset not found: {dataset}")
    if not args.dry_run:
        validate_training_assets(rvc_root)

    python = Path(os.path.abspath(os.path.expanduser(args.python)))
    if not python.is_file() and not args.dry_run:
        raise FileNotFoundError(f"RVC Python executable not found: {python}")

    workers = max(1, args.workers)
    experiment_dir = rvc_root / "logs" / args.experiment
    if not args.dry_run:
        experiment_dir.mkdir(parents=True, exist_ok=True)
    stages = {"preprocess", "features", "model", "index"}
    selected = stages if args.stage == "all" else {args.stage}

    if "preprocess" in selected:
        run(
            [
                python,
                "-m",
                "train.preprocess",
                dataset,
                "40000",
                str(workers),
                experiment_dir,
                "False",
                "3.7",
            ],
            cwd=rvc_root,
            dry_run=args.dry_run,
        )

    if "features" in selected:
        run(
            [
                python,
                "-m",
                "train.dataset.extract_f0",
                "cpu",
                experiment_dir,
                str(workers),
                "rmvpe",
            ],
            cwd=rvc_root,
            dry_run=args.dry_run,
        )
        run(
            [
                python,
                "-m",
                "train.dataset.extract_hubert_feature",
                args.device,
                "1",
                "0",
                experiment_dir,
                "v2",
                "false",
            ],
            cwd=rvc_root,
            dry_run=args.dry_run,
        )

    if "model" in selected:
        if not args.dry_run:
            (rvc_root / "assets" / "weights").mkdir(parents=True, exist_ok=True)
        write_training_files(rvc_root, args.experiment, args.dry_run)
        run(
            [
                python,
                "-m",
                "train.train",
                "-e",
                args.experiment,
                "-sr",
                "40k",
                "-f0",
                "1",
                "-bs",
                str(args.batch_size),
                "-te",
                "0" if args.until_stopped else str(args.epochs),
                "-se",
                str(args.save_every),
                "-pg",
                "assets/pretrained_v2/f0G40k.pth",
                "-pd",
                "assets/pretrained_v2/f0D40k.pth",
                "-l",
                "0" if args.keep_checkpoints else "1",
                "-c",
                "0",
                "-sw",
                "1",
                "-v",
                "v2",
            ],
            cwd=rvc_root,
            dry_run=args.dry_run,
        )

    if "index" in selected:
        if not args.dry_run:
            (rvc_root / "assets" / "indices").mkdir(parents=True, exist_ok=True)
        run(
            [
                python,
                "-m",
                "train.train_index",
                args.experiment,
                "v2",
                rvc_root / "assets" / "indices",
                str(workers),
                "single",
            ],
            cwd=rvc_root,
            dry_run=args.dry_run,
        )


def write_audio_output(audio, rate, output, intermediate, overwrite):
    import soundfile as sf

    if output.suffix.lower() in (".wav", ".flac"):
        sf.write(output, audio, rate)
    else:
        sf.write(intermediate, audio, rate, subtype="FLOAT")
        run([
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-y" if overwrite else "-n", "-i", intermediate, output,
        ])


def trim_vocal_silence(audio, rate):
    import numpy as np
    from librosa.effects import split

    if rate <= 0 or audio.ndim != 2 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Cannot trim empty, invalid or non-finite audio")
    hop = max(1, round(rate * 0.01))
    intervals = split(
        audio.T, top_db=45, ref=1.0, frame_length=hop * 2,
        hop_length=hop, aggregate=np.max,
    )
    if not len(intervals):
        raise ValueError("No audio above the -45 dBFS silence threshold")
    minimum_silence = round(rate * 0.5)
    padding = round(rate * 0.1)
    regions = []
    for start, end in intervals:
        start, end = int(start), int(end)
        if regions and start - regions[-1][1] < minimum_silence:
            regions[-1][1] = end
        else:
            regions.append([start, end])
    if regions[0][0] < minimum_silence:
        regions[0][0] = 0
    if len(audio) - regions[-1][1] < minimum_silence:
        regions[-1][1] = len(audio)
    regions = [
        (max(0, start - padding), min(len(audio), end + padding))
        for start, end in regions
    ]
    return np.concatenate([audio[start:end] for start, end in regions]), regions


def trim_vocal_file(vocals_path, output, dry_run, overwrite):
    print(f"Trim near-silent dry-vocal intervals (-45 dBFS, >=0.5s, 0.1s padding): "
          f"{vocals_path} -> {output}")
    if dry_run:
        return
    import soundfile as sf

    if output.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output}")
    audio, rate = sf.read(vocals_path, dtype="float32", always_2d=True)
    trimmed, regions = trim_vocal_silence(audio, rate)
    write_audio_output(
        trimmed, rate, output, vocals_path.parent / "trimmed.wav", overwrite,
    )
    print(f"Dry-vocal inspection: {len(audio) / rate:.3f}s -> "
          f"{len(trimmed) / rate:.3f}s; removed "
          f"{(len(audio) - len(trimmed)) / rate:.3f}s; "
          f"retained {len(regions)} regions. Timeline no longer matches accompaniment.")


def mix_accompaniment(vocals_path, accompaniment_path, output, dry_run, overwrite):
    print(f"Mix generated vocals {vocals_path} with original accompaniment "
          f"{accompaniment_path} -> {output}")
    if dry_run:
        return
    import math
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    if output.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output}")
    vocals, rate = sf.read(vocals_path, dtype="float32", always_2d=True)
    accompaniment, source_rate = sf.read(
        accompaniment_path, dtype="float32", always_2d=True,
    )
    for audio in (vocals, accompaniment):
        if not audio.size or not np.isfinite(audio).all():
            raise ValueError("Cannot mix empty or non-finite audio")
    if vocals.shape[1] not in (1, accompaniment.shape[1]):
        raise ValueError("Generated vocals have incompatible audio channels")
    if abs(len(vocals) / rate - len(accompaniment) / source_rate) > max(
        1.0, len(accompaniment) / source_rate * 0.01,
    ):
        raise ValueError("Generated vocals and accompaniment durations do not match")
    if source_rate != rate:
        divisor = math.gcd(rate, source_rate)
        accompaniment = resample_poly(
            accompaniment, rate // divisor, source_rate // divisor, axis=0,
        )
    frames = max(len(vocals), len(accompaniment))
    mixed = np.pad(vocals, ((0, frames - len(vocals)), (0, 0))) + np.pad(
        accompaniment, ((0, frames - len(accompaniment)), (0, 0)),
    )
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        gain = 0.99 / peak
        mixed *= gain
        print(f"Mix peak normalization applied to prevent clipping: gain={gain:.6f}")
    write_audio_output(
        mixed, rate, output, vocals_path.parent / "mixed.wav", overwrite,
    )


def infer(args):
    if args.trim_silence and args.with_accompaniment:
        raise ValueError("Silence trimming cannot be combined with accompaniment mixing")
    rvc_root = args.rvc_root.expanduser().resolve()
    require_rvc(rvc_root)
    python = Path(os.path.abspath(os.path.expanduser(args.python)))
    source = args.input.expanduser().resolve()
    output = args.output.expanduser().resolve()
    inference_output = output
    if args.vocals_only or args.with_accompaniment or args.trim_silence:
        if output.suffix.lower() not in (".wav", ".flac", ".mp3", ".m4a"):
            raise ValueError("Separated inference requires an output audio filename")
        if output == source:
            raise ValueError("Separated inference cannot overwrite its input")
        if not args.dry_run:
            require_file(source, "input audio")
            if output.exists() and not args.overwrite:
                raise FileExistsError(f"Output already exists: {output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            work_dir = Path(tempfile.mkdtemp(
                prefix=output.stem + "_stems_", dir=output.parent,
            ))
        else:
            work_dir = output.parent / (output.stem + "_stems")
    if args.vocals_only or args.with_accompaniment:
        source, accompaniment = separate_vocals(
            python, source, work_dir, args.separation_device, args.dry_run,
        )
        if args.with_accompaniment:
            if not args.dry_run:
                require_file(accompaniment, "separated accompaniment")
    if args.with_accompaniment or args.trim_silence:
        inference_output = work_dir / "generated_vocals.wav"
    command = [
        python,
        "-m",
        "infer.cli",
        "--model",
        args.model.expanduser().resolve(),
        "--input",
        source,
        "--output",
        inference_output,
        "--f0-method",
        "rmvpe",
        "--pitch",
        str(args.pitch),
        "--index-rate",
        str(args.index_rate),
        "--protect",
        str(args.protect),
        "--rms-mix-rate",
        str(args.rms_mix_rate),
    ]
    if args.index:
        command.extend(["--index", args.index.expanduser().resolve()])
    if args.overwrite:
        command.append("--overwrite")
    run(command, cwd=rvc_root, dry_run=args.dry_run)
    if args.with_accompaniment:
        mix_accompaniment(
            inference_output, accompaniment, output, args.dry_run, args.overwrite,
        )
    if args.trim_silence:
        trim_vocal_file(inference_output, output, args.dry_run, args.overwrite)
    if args.vocals_only or args.with_accompaniment:
        print("Vocal separation may retain some accompaniment or introduce artifacts.")


def export_model(args):
    rvc_root = args.rvc_root.expanduser().resolve()
    require_rvc(rvc_root)
    checkpoint = args.checkpoint.expanduser().resolve()
    require_file(checkpoint, "RVC generator checkpoint")
    weights_dir = rvc_root / "assets" / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    python = Path(os.path.abspath(os.path.expanduser(args.python)))
    script = (
        "from train.process_ckpt import extract_small_model\n"
        f"result = extract_small_model({str(checkpoint)!r}, {args.name!r}, "
        f"'40k', 1, {args.info!r}, 'v2')\n"
        "print(result)\n"
        "raise SystemExit(0 if result == '成功' else result)\n"
    )
    run([python, "-c", script], cwd=rvc_root, dry_run=args.dry_run)
    print(f"Model: {weights_dir / (args.name + '.pth')}")


def doctor(args):
    print(f"Project root: {ROOT}")
    print(f"RVC root:     {args.rvc_root}")
    print(f"RVC checkout: {'OK' if (args.rvc_root / 'train' / 'train.py').is_file() else 'MISSING'}")
    print(f"ffmpeg:       {shutil.which('ffmpeg') or 'MISSING'}")
    print(f"dataset:      {'OK' if args.dataset.is_dir() else 'MISSING'}")
    python = Path(args.python).expanduser()
    print(f"RVC Python:   {'OK' if python.is_file() else 'MISSING'} ({python})")


def build_parser():
    parser = argparse.ArgumentParser(
        description="High-quality RVC singing conversion pipeline for YUSHUYAN timbre."
    )
    parser.add_argument("--rvc-root", type=Path, default=DEFAULT_RVC_ROOT)
    parser.add_argument(
        "--python",
        default=str(ROOT / "env" / "bin" / "python"),
        help="Python executable from this project's virtual environment",
    )
    parser.add_argument("--dry-run", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)

    setup_parser = subparsers.add_parser("setup", help="clone the official RVC project")
    setup_parser.set_defaults(func=setup)

    prepare_parser = subparsers.add_parser(
        "prepare", help="convert target-speaker recordings to the RVC dataset format"
    )
    prepare_parser.add_argument("--source", type=Path, default=ROOT / "YUSHUYAN")
    prepare_parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    prepare_parser.add_argument("--ffmpeg", default="ffmpeg")
    prepare_parser.add_argument("--overwrite", action="store_true")
    prepare_parser.add_argument("--vocals-only", action="store_true",
                                help="separate vocals with Demucs before preparing the dataset")
    prepare_parser.add_argument("--separation-device", default="cpu")
    prepare_parser.set_defaults(func=prepare)

    train_parser = subparsers.add_parser("train", help="run RVC preprocessing and training")
    train_parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    train_parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    train_parser.add_argument(
        "--stage",
        choices=["all", "preprocess", "features", "model", "index"],
        default="all",
        help="run the whole workflow or resume from one individual stage",
    )
    train_parser.add_argument("--epochs", type=int, default=200)
    train_parser.add_argument("--save-every", type=int, default=25)
    train_parser.add_argument("--until-stopped", action="store_true",
                              help="train continuously until manually stopped")
    train_parser.add_argument("--keep-checkpoints", action="store_true",
                              help="retain every full generator/discriminator checkpoint pair")
    train_parser.add_argument("--batch-size", type=int, default=4)
    train_parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    train_parser.add_argument("--device", default="cpu")
    train_parser.set_defaults(func=train)

    infer_parser = subparsers.add_parser("infer", help="convert new audio with a trained RVC model")
    infer_parser.add_argument("--model", type=Path, required=True)
    infer_parser.add_argument("--index", type=Path)
    infer_parser.add_argument("--input", type=Path, required=True)
    infer_parser.add_argument("--output", type=Path, required=True)
    infer_parser.add_argument("--pitch", type=int, default=0)
    infer_parser.add_argument("--index-rate", type=float, default=0.75)
    infer_parser.add_argument("--protect", type=float, default=0.33)
    infer_parser.add_argument("--rms-mix-rate", type=float, default=1.0)
    infer_parser.add_argument("--overwrite", action="store_true")
    output_modes = infer_parser.add_mutually_exclusive_group()
    output_modes.add_argument(
        "--vocals-only", action="store_true",
        help="separate the input and convert only its vocals, without mixing accompaniment",
    )
    output_modes.add_argument(
        "--with-accompaniment", action="store_true",
        help="mix the input's separated accompaniment with the generated vocals",
    )
    infer_parser.add_argument("--separation-device", default="cpu")
    infer_parser.add_argument(
        "--trim-silence", action="store_true",
        help="remove near-silent intervals from generated dry vocals for inspection "
             "(-45 dBFS, minimum 0.5s, 0.1s padding); cannot mix accompaniment",
    )
    infer_parser.set_defaults(func=infer)

    export_parser = subparsers.add_parser(
        "export", help="export a compact inference model from a generator checkpoint"
    )
    export_parser.add_argument("--checkpoint", type=Path, required=True)
    export_parser.add_argument("--name", required=True)
    export_parser.add_argument("--info", default="exported training checkpoint")
    export_parser.set_defaults(func=export_model)

    doctor_parser = subparsers.add_parser("doctor", help="check local RVC prerequisites")
    doctor_parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    doctor_parser.set_defaults(func=doctor)
    return parser


def main():
    args = build_parser().parse_args()
    args.rvc_root = args.rvc_root.expanduser().resolve()
    args.func(args)


if __name__ == "__main__":
    main()
