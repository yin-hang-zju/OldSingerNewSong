import itertools
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

import rvc_pipeline

RVC_ROOT = rvc_pipeline.DEFAULT_RVC_ROOT
sys.path.insert(0, str(RVC_ROOT))
from train import utils


class CheckpointTests(unittest.TestCase):
    def test_selects_latest_complete_pair_not_partial_or_unpaired(self):
        def paths(pattern):
            prefix = Path(pattern).name[0]
            steps = [20, 100, 110] if prefix == "G" else [20, 100]
            return [f"/logs/experiment/{prefix}_{step}.pth" for step in steps]

        with mock.patch.object(utils.glob, "glob", side_effect=paths):
            with self.assertLogs(level="WARNING"):
                pair = utils.latest_checkpoint_pair("/logs/experiment")
        self.assertEqual(pair, ("/logs/experiment/G_100.pth",
                                "/logs/experiment/D_100.pth"))

    def test_missing_pair_does_not_restart_from_pretrained(self):
        with mock.patch.object(utils.glob, "glob", side_effect=[["G_100.pth"], []]):
            with self.assertRaisesRegex(RuntimeError, "No complete G/D"):
                utils.latest_checkpoint_pair(".")
        with mock.patch.object(utils.glob, "glob", return_value=[]):
            self.assertIsNone(utils.latest_checkpoint_pair("."))

    def test_resume_starts_after_saved_epoch_and_restores_both_optimizers(self):
        net_g, net_d, optim_g, optim_d = [object() for _ in range(4)]
        with mock.patch.object(utils, "load_checkpoint",
                               return_value=(None, None, 0.001, 10)) as load:
            next_epoch, step = utils.restore_training_state(
                ("G", "D"), net_g, net_d, optim_g, optim_d, 1836)
        self.assertEqual((next_epoch, step), (11, 18360))
        self.assertEqual(load.call_args_list, [
            mock.call("G", net_g, optim_g), mock.call("D", net_d, optim_d)])

    def test_resume_rejects_mismatched_and_corrupt_checkpoints(self):
        with mock.patch.object(utils, "load_checkpoint", side_effect=[
                (None, None, 0.001, 10), (None, None, 0.001, 9)]):
            with self.assertRaisesRegex(RuntimeError, "epochs differ"):
                utils.restore_training_state(("G", "D"), None, None, None, None, 10)
        with mock.patch.object(utils, "load_checkpoint", side_effect=ValueError("corrupt")):
            with self.assertRaisesRegex(ValueError, "corrupt"):
                utils.restore_training_state(("G", "D"), None, None, None, None, 10)

    def test_continuous_training_has_no_epoch_limit(self):
        self.assertEqual(list(itertools.islice(utils.training_epochs(9999, 0), 4)),
                         [9999, 10000, 10001, 10002])
        self.assertEqual(list(utils.training_epochs(9, 10)), [9, 10])

    def test_checkpoint_only_replaces_destination_after_successful_save(self):
        model, optimizer = mock.Mock(), mock.Mock()
        with mock.patch.object(utils.torch, "save") as save:
            with mock.patch.object(utils.os, "replace") as replace:
                utils.save_checkpoint(model, optimizer, 0.001, 10, "G_100.pth")
                self.assertEqual(save.call_args.args[1], "G_100.pth.partial")
                self.assertEqual(save.call_args.args[0]["iteration"], 10)
                replace.assert_called_once_with("G_100.pth.partial", "G_100.pth")
        with mock.patch.object(utils.torch, "save", side_effect=OSError("disk full")):
            with mock.patch.object(utils.os, "replace") as replace:
                with self.assertRaises(OSError):
                    utils.save_checkpoint(model, optimizer, 0.001, 10, "G_100.pth")
                replace.assert_not_called()


class PipelineTests(unittest.TestCase):
    def inference_args(self, *options):
        return rvc_pipeline.build_parser().parse_args([
            "--dry-run", "infer", "--model", "model.pth",
            "--input", "song.mp3", "--output", "converted.wav", *options,
        ])

    def test_default_inference_keeps_original_input(self):
        args = self.inference_args()
        with mock.patch.object(rvc_pipeline, "run") as run:
            rvc_pipeline.infer(args)
        run.assert_called_once()
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--input") + 1],
                         Path("song.mp3").resolve())
        self.assertEqual(command[command.index("--output") + 1],
                         Path("converted.wav").resolve())

    def test_vocals_only_separates_before_converting_without_mixing(self):
        args = self.inference_args("--vocals-only")
        with mock.patch.object(rvc_pipeline, "run") as run:
            with mock.patch.object(rvc_pipeline, "mix_accompaniment") as mix:
                rvc_pipeline.infer(args)
        separate, convert = run.call_args_list
        self.assertIn("demucs", separate.args[0])
        command = convert.args[0]
        self.assertEqual(command[command.index("--input") + 1].name, "vocals.wav")
        self.assertEqual(command[command.index("--output") + 1],
                         Path("converted.wav").resolve())
        mix.assert_not_called()

    def test_accompaniment_mode_mixes_only_original_background_and_generated_vocals(self):
        args = self.inference_args("--with-accompaniment")
        with mock.patch.object(rvc_pipeline, "run") as run:
            with mock.patch.object(rvc_pipeline, "mix_accompaniment") as mix:
                rvc_pipeline.infer(args)
        command = run.call_args_list[1].args[0]
        generated = command[command.index("--output") + 1]
        self.assertEqual(command[command.index("--input") + 1].name, "vocals.wav")
        self.assertEqual(generated.name, "generated_vocals.wav")
        self.assertEqual(mix.call_args.args[0], generated)
        self.assertEqual(mix.call_args.args[1].name, "no_vocals.wav")
        self.assertEqual(mix.call_args.args[2], Path("converted.wav").resolve())

    def test_output_modes_are_mutually_exclusive(self):
        with mock.patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                self.inference_args("--vocals-only", "--with-accompaniment")

    def test_existing_output_is_rejected_before_separation(self):
        args = self.inference_args("--vocals-only")
        args.dry_run = False
        with mock.patch.object(Path, "is_file", return_value=True):
            with mock.patch.object(Path, "exists", return_value=True):
                with mock.patch.object(rvc_pipeline, "run") as run:
                    with self.assertRaises(FileExistsError):
                        rvc_pipeline.infer(args)
        run.assert_not_called()

    def test_separation_failure_does_not_fall_back_to_mixed_input(self):
        args = self.inference_args("--vocals-only")
        with mock.patch.object(rvc_pipeline, "run", side_effect=RuntimeError("failed")) as run:
            with self.assertRaisesRegex(RuntimeError, "failed"):
                rvc_pipeline.infer(args)
        self.assertEqual(run.call_count, 1)

    def test_trim_silence_uses_retained_untrimmed_vocals_then_writes_inspection_output(self):
        for options in [("--trim-silence",), ("--vocals-only", "--trim-silence")]:
            with self.subTest(options=options):
                args = self.inference_args(*options)
                with mock.patch.object(rvc_pipeline, "run") as run:
                    with mock.patch.object(rvc_pipeline, "trim_vocal_file") as trim:
                        rvc_pipeline.infer(args)
                command = run.call_args_list[-1].args[0]
                generated = command[command.index("--output") + 1]
                self.assertEqual(generated.name, "generated_vocals.wav")
                self.assertNotEqual(generated, args.output.resolve())
                trim.assert_called_once_with(generated, args.output.resolve(), True, False)
                input_audio = command[command.index("--input") + 1]
                if args.vocals_only:
                    self.assertEqual(input_audio.name, "vocals.wav")
                else:
                    self.assertEqual(input_audio, args.input.resolve())

    def test_trim_silence_rejects_accompaniment_before_running_any_command(self):
        args = self.inference_args("--trim-silence", "--with-accompaniment")
        with mock.patch.object(rvc_pipeline, "run") as run:
            with self.assertRaisesRegex(ValueError, "accompaniment"):
                rvc_pipeline.infer(args)
        run.assert_not_called()

    def test_continuous_training_keeps_full_checkpoints_and_small_models(self):
        args = rvc_pipeline.build_parser().parse_args([
            "--dry-run", "train", "--stage", "model",
            "--until-stopped", "--keep-checkpoints", "--save-every", "10",
        ])
        with mock.patch.object(rvc_pipeline, "run") as run:
            rvc_pipeline.train(args)
        command = run.call_args.args[0]
        for flag, value in [("-te", "0"), ("-l", "0"), ("-sw", "1"), ("-se", "10")]:
            self.assertEqual(command[command.index(flag) + 1], value)

    def test_vocal_dataset_uses_only_vocals_not_accompaniment(self):
        args = rvc_pipeline.build_parser().parse_args([
            "--dry-run", "prepare", "--source", "YUSHUYAN",
            "--dataset", "rvc_dataset/yushuyan_vocals", "--vocals-only",
        ])
        with mock.patch.object(Path, "iterdir", return_value=iter([Path("song.mp3")])):
            with mock.patch.object(Path, "is_file", return_value=True):
                with mock.patch.object(Path, "exists", return_value=False):
                    with mock.patch.object(Path, "mkdir"):
                        with mock.patch.object(rvc_pipeline, "run") as run:
                            rvc_pipeline.prepare(args)
        separate, convert = run.call_args_list
        self.assertIn("demucs", separate.args[0])
        source = convert.args[0][convert.args[0].index("-i") + 1]
        self.assertEqual(source.name, "vocals.wav")
        self.assertTrue(str(separate.kwargs["extra_env"]["TORCH_HOME"]).startswith(
            str(rvc_pipeline.ROOT)))


class SilenceTrimTests(unittest.TestCase):
    def test_trims_long_near_silent_gaps_and_preserves_all_vocal_samples(self):
        quiet = np.full((1000, 1), 0.0001, dtype=np.float32)
        soft = np.full((500, 1), 0.01, dtype=np.float32)
        loud = np.full((500, 1), 0.2, dtype=np.float32)
        audio = np.concatenate([quiet, soft, quiet, loud, quiet])
        trimmed, regions = rvc_pipeline.trim_vocal_silence(audio, 1000)
        self.assertEqual(len(regions), 2)
        self.assertLess(len(trimmed), 1600)
        self.assertEqual(np.count_nonzero(trimmed == 0.01), len(soft))
        self.assertEqual(np.count_nonzero(trimmed == 0.2), len(loud))
        self.assertGreaterEqual(regions[0][0], 0)
        self.assertLess(regions[-1][1], len(audio))
        np.testing.assert_array_equal(trimmed, np.concatenate([
            audio[start:end] for start, end in regions
        ]))

    def test_keeps_short_pauses_unchanged(self):
        voice = np.full((400, 1), 0.1, dtype=np.float32)
        audio = np.concatenate([voice, np.zeros((100, 1)), voice])
        trimmed, _ = rvc_pipeline.trim_vocal_silence(audio, 1000)
        np.testing.assert_array_equal(trimmed, audio)

    def test_stereo_phase_cancellation_does_not_remove_audible_audio(self):
        audio = np.tile([0.1, -0.1], (1000, 1)).astype(np.float32)
        trimmed, _ = rvc_pipeline.trim_vocal_silence(audio, 1000)
        np.testing.assert_array_equal(trimmed, audio)

    def test_rejects_all_quiet_empty_and_non_finite_audio(self):
        for audio in [
            np.zeros((1000, 1)), np.full((1000, 1), 0.0001),
            np.zeros((0, 1)), np.array([[np.nan]]),
        ]:
            with self.subTest(shape=audio.shape):
                with self.assertRaises(ValueError):
                    rvc_pipeline.trim_vocal_silence(audio, 1000)


class AccompanimentMixTests(unittest.TestCase):
    def mix(self, vocals, accompaniment, vocal_rate=4, background_rate=4):
        with mock.patch.object(sf, "read", side_effect=[
            (vocals, vocal_rate), (accompaniment, background_rate),
        ]):
            with mock.patch.object(sf, "write") as write:
                with mock.patch.object(Path, "exists", return_value=False):
                    rvc_pipeline.mix_accompaniment(
            Path("generated.wav"), Path("no_vocals.wav"),
            Path("mixed.wav"), False, False,
                    )
        return write

    def test_stereo_mix_keeps_background_and_pads_short_vocals_without_attenuation(self):
        vocals = np.array([[0.1], [0.2]], dtype=np.float32)
        accompaniment = np.array([[0.2, 0.3], [0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
        write = self.mix(vocals, accompaniment)
        np.testing.assert_allclose(
            write.call_args.args[1], [[0.3, 0.4], [0.3, 0.4], [0.3, 0.4]],
        )

    def test_background_resampling_preserves_stereo_and_vocal_alignment(self):
        vocals = np.full((4, 1), 0.1, dtype=np.float32)
        accompaniment = np.array([[0.1, 0.2], [0.1, 0.2]], dtype=np.float32)
        write = self.mix(vocals, accompaniment, background_rate=2)
        mixed = write.call_args.args[1]
        self.assertEqual(mixed.shape, (4, 2))
        self.assertEqual(write.call_args.args[2], 4)
        np.testing.assert_allclose(mixed[:, 1] - 0.1, 2 * (mixed[:, 0] - 0.1),
                       atol=1e-7)

    def test_mix_normalizes_only_when_sum_would_clip(self):
        write = self.mix(np.array([[0.8], [0.1]]), np.array([[0.8], [0.3]]))
        np.testing.assert_allclose(write.call_args.args[1], [[0.99], [0.2475]])

    def test_mix_rejects_invalid_audio_and_mismatched_durations(self):
        for vocals, background in [
            (np.array([[np.nan]]), np.array([[0.2]])),
            (np.zeros((0, 1)), np.array([[0.2]])),
            (np.ones((1, 1)), np.ones((20, 1))),
        ]:
            with self.subTest(vocals=vocals.shape, background=background.shape):
                with self.assertRaises(ValueError):
                    self.mix(vocals, background)


if __name__ == "__main__":
    unittest.main()
