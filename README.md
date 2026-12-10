[English](#english) | [简体中文](#chinese)

<a id="english"></a>

# Peking Opera Voice Conversion: Wang Peiyu → Yu Shuyan-style Vocals

Use `rvc_pipeline.py` to convert recordings by Wang Peiyu or other singers into
Yu Shuyan-style vocals. Export generated vocals alone, or mix them with the
input recording's separated accompaniment. The pipeline uses
[RVC v2](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI),
HuBERT, RMVPE, and FAISS. CPU training is supported on Macs without NVIDIA GPUs.

This is a **voice-conversion experiment**, not historical audio restoration or
an authentic Yu Shuyan performance. Lyrics, melody, rhythm, and phrasing come
primarily from the input singer; the model does not necessarily reproduce the
target singer's full technique. RVC trains on the target singer's recordings
without requiring matching songs or sentence-aligned recordings from both singers.
The DTW + BiLSTM + Griffin-Lim implementation in `learnMp3.py` is an earlier
experimental baseline, not the workflow recommended here.

> **Responsible use:** Process only audio you have the necessary rights or
> permission to use, and follow platform rules. Public playback does not imply
> permission to download, train on, or redistribute a recording. This guide
> grants no rights to third-party recordings, models, or performers' voices.
> Label shared results as AI voice conversion; do not present them as authentic recordings.

## 1. Environment and dependencies (menv)

Run the commands below from the **repository root** in bash/zsh on macOS.
The tested configuration uses Apple Silicon, Python **3.12.14**, and PyTorch
**2.4.1**. For Linux/CUDA, follow upstream RVC's compatible environment setup
rather than applying the macOS dependency versions unchanged.

### 1.1 Install system tools and create a virtual environment

On a Mac with [Homebrew](https://brew.sh/) installed:

```bash
brew install git ffmpeg uv
uv python install 3.12
uv venv --python 3.12 menv
source menv/bin/activate
python --version
ffmpeg -version
```

`menv/` is simply the virtual environment directory, not a separate application.
An existing `env/` environment can also be used. Do not recreate or upgrade an
environment while a training process is using it.

### 1.2 Which dependencies to install

| File / package | Purpose | Needed here? |
| --- | --- | --- |
| `requirements-rvc-macos.txt` | RVC training, features, and inference on macOS/Python 3.12; includes torch, torchaudio, FAISS, NumPy, librosa, etc. | Yes |
| `demucs==4.0.1` | Vocal separation for `--vocals-only` and `--with-accompaniment` | Yes; installed in addition to the requirements file |
| `huggingface_hub[cli]` | Download HuBERT, RMVPE, and pretrained weights | Yes; installed separately |
| `yt-dlp` | Retrieve Bilibili audio where downloading is permitted | For the download workflow |
| `requirements.txt` | Earlier spectral-regression and other experiments | Not for this RVC environment |

```bash
uv pip install --python menv/bin/python -r requirements-rvc-macos.txt \
  'demucs==4.0.1' 'huggingface_hub[cli]>=0.34,<1' yt-dlp
```

**Do not also install `requirements.txt` into this environment.** It requires
NumPy >= 2 and librosa >= 0.11, conflicting with the RVC file's NumPy < 2 and
librosa < 0.11 constraints. The Python `ffmpeg-python` package does not replace
the system `ffmpeg` executable.

Alternatively, if you have system Python 3.12 and prefer not to use uv, create
a new environment with:

```bash
python3.12 -m venv menv
source menv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-rvc-macos.txt \
  'demucs==4.0.1' 'huggingface_hub[cli]>=0.34,<1' yt-dlp
```

An environment created by uv may not include pip. If you see
`No module named pip`, use `uv pip install --python menv/bin/python ...` instead.

### 1.3 Initialize RVC and download base models

The CLI **defaults to `env/bin/python` for subprocesses**. When using `menv`,
pass `--python` explicitly; activating the environment alone is not enough.
Define this shell function in your current terminal to simplify the commands
below. It is a local helper, not a separately installed executable:

```bash
rvc() {
  "$VIRTUAL_ENV/bin/python" rvc_pipeline.py \
    --python "$VIRTUAL_ENV/bin/python" "$@"
}
rvc setup
```

The equivalent full command is
`menv/bin/python rvc_pipeline.py --python menv/bin/python setup`.
In a new terminal, reactivate the environment, return to the repository root,
and define the function again.

`setup` only clones/checks upstream RVC; it does not install dependencies or
download models. The tested upstream commit is
`81eed5e8f68b6bed1789f682fe78cdd324495afc`. In a **fresh checkout with no local
modifications**, pin `third_party/RVC-WebUI/` to that revision:

```bash
git -C third_party/RVC-WebUI checkout --detach \
  81eed5e8f68b6bed1789f682fe78cdd324495afc
```

Download assets from upstream's
[Hugging Face model repository](https://huggingface.co/lj1995/VoiceConversionWebUI)
and preserve these paths:

```bash
hf download lj1995/VoiceConversionWebUI --revision main \
  --include 'hubert_base/*' --local-dir third_party/RVC-WebUI/assets
hf download lj1995/VoiceConversionWebUI rmvpe.pt --revision main \
  --local-dir third_party/RVC-WebUI/assets/rmvpe
hf download lj1995/VoiceConversionWebUI --revision main \
  --include 'pretrained_v2/f0G40k.pth' 'pretrained_v2/f0D40k.pth' \
  --local-dir third_party/RVC-WebUI/assets
hf download lj1995/VoiceConversionWebUI mute.zip --revision main \
  --local-dir third_party/RVC-WebUI/.model-downloads
python -m zipfile -e third_party/RVC-WebUI/.model-downloads/mute.zip \
  third_party/RVC-WebUI/logs
```

```text
third_party/RVC-WebUI/
├── assets/hubert_base/{config.json,preprocessor_config.json,pytorch_model.bin}
├── assets/rmvpe/rmvpe.pt
├── assets/pretrained_v2/{f0G40k.pth,f0D40k.pth}
└── logs/mute/              # Includes 0_gt_wavs, 3_feature768, 2a_f0, 2b-f0nsf
```

The first vocal-separation run also downloads Demucs `htdemucs` weights to
`tmp/demucs_cache/` and needs network access. Do not load `.pth` files from
untrusted sources.

## 2. Obtain dry-vocal training data from Bilibili

### 2.1 Select recordings and record their provenance

The local experiment used this reference:
[Yu Shuyan, Yuchang Jian, separated vocals/accompaniment](https://b23.tv/aURGv9Z)
(`BV1eL3izMEeE`). At the time, the collection contained 31 recordings, each with
separate vocal and accompaniment parts. Links and platform APIs may change.
This reference is not permission to use the recordings or a guarantee of availability.

Select the part labeled **“干声” (dry vocals)** and verify the actual recorded
singer. **Do not use the accompaniment part as training data.** Exclude AI
imitations, mixed singers, and mislabeled recordings. Split training/holdout
sets by original recording, not by slices of the same recording. Record each
BVID, part number, title, URL, permission basis, duration, and processing steps.
“Dry vocals” may already be algorithmically separated; listen for accompaniment
leakage, distortion, missing syllables, and silence.

### 2.2 Prefer permitted audio downloads

Check the page for the actual vocal part first. The `p=1` below is **only an
example**; replace it with the correct part:

```bash
mkdir -p downloads/yushuyan_raw data/yushuyan_dry data/yushuyan_holdout
URL='https://www.bilibili.com/video/BV1eL3izMEeE/?p=1'
python -m yt_dlp --no-playlist --list-formats "$URL"
python -m yt_dlp --no-playlist --no-overwrites \
  -f 'bestaudio' -o 'downloads/yushuyan_raw/%(id)s.%(ext)s' "$URL"
```

Convert the downloaded file to WAV. For example, if it is named `recording.m4a`:

```bash
ffmpeg -hide_banner -loglevel error -n \
  -i downloads/yushuyan_raw/recording.m4a \
  -vn -ac 1 -ar 40000 -c:a pcm_s16le data/yushuyan_dry/recording.wav
ffmpeg -hide_banner -loglevel error -xerror \
  -i data/yushuyan_dry/recording.wav -f null -
```

`recording.m4a` is a placeholder: substitute the actual downloaded filename.
`-n` prevents overwriting. Preserve originals, repeat for other recordings, and
put holdout recordings in `data/yushuyan_holdout/`, outside the training source directory.

If you encounter HTTP 403/567, do not rename an HTML error page as audio, retry
repeatedly, or bypass access restrictions. Ask the uploader for the files.
Consider the recording method below only when normal playback is permitted and
you have the necessary recording and training rights.

### 2.3 Optional: record the video's audio during normal browser playback

When direct downloading failed, the local experiment used normal playback in an
isolated Chrome profile and recorded **only that video's audio track** through
`HTMLVideoElement.captureStream()` and `MediaRecorder`. It did not capture the
microphone or system-wide audio and required no microphone permission.
This does not separate vocals: select the dry-vocal part first. Recording runs
at normal speed and takes approximately the playback duration.

To reproduce manually, open the permitted dry-vocal page in an isolated Chrome
profile, disable autoplay-next, and confirm playback works. Once the page is
stable and the player has loaded, run the following in the developer console.
Never paste untrusted console code. This snippet captures the first `<video>`
element's audio and downloads `vocals.webm` after playback ends. Keep the page
open; both the browser and the website must support the required APIs.

```javascript
await (async () => {
  const video = document.querySelector("video");
  if (!video || video.readyState < 2 ||
      !Number.isFinite(video.duration) || video.duration <= 0) {
    throw new Error("Load and verify the correct dry-vocal part first");
  }
  if (!video.captureStream ||
      !MediaRecorder.isTypeSupported("audio/webm;codecs=opus")) {
    throw new Error("This browser does not support the required recording APIs");
  }
  video.pause();
  video.loop = false;
  video.muted = true;
  video.playbackRate = 1;
  if (video.currentTime > 0.01) {
    await new Promise((resolve, reject) => {
      video.addEventListener("seeked", resolve, {once: true});
      video.addEventListener("error", () => reject(new Error("Seek failed")), {once: true});
      video.currentTime = 0;
    });
  }
  const stream = video.captureStream();
  try {
    const tracks = stream.getAudioTracks();
    if (tracks.length !== 1) throw new Error("Expected exactly one audio track");
    const recorder = new MediaRecorder(new MediaStream(tracks), {
      mimeType: "audio/webm;codecs=opus", audioBitsPerSecond: 128000
    });
    const chunks = [];
    recorder.ondataavailable = event => {
      if (event.data.size) chunks.push(event.data);
    };
    const stopped = new Promise((resolve, reject) => {
      recorder.onstop = resolve;
      recorder.onerror = event => reject(event.error);
    });
    let timer;
    const ended = new Promise((resolve, reject) => {
      video.addEventListener("ended", resolve, {once: true});
      video.addEventListener("error", () => reject(new Error("Playback failed")), {once: true});
      timer = setTimeout(() => reject(new Error("Playback timed out; check buffering or pauses")),
                         (video.duration + 30) * 1000);
    });
    recorder.start(1000);
    try {
      await video.play();
      await Promise.race([
        ended,
        stopped.then(() => { throw new Error("Recording stopped before playback ended"); })
      ]);
    } finally {
      clearTimeout(timer);
      if (recorder.state !== "inactive") recorder.stop();
    }
    await stopped;
    const url = URL.createObjectURL(new Blob(chunks, {type: recorder.mimeType}));
    const link = document.createElement("a");
    link.href = url;
    link.download = "vocals.webm";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  } finally {
    for (const track of stream.getTracks()) track.stop();
  }
})();
```

Playback ending stops the recorder and triggers the download. Check duration,
non-silence, and actual content before training. Move the WebM into
`downloads/yushuyan_raw/` and convert it to 40 kHz mono WAV using the ffmpeg
commands in section 2.2. WebM here contains lossy Opus, not original master audio.
Do not train on failed, incomplete, or silent recordings. Historical automation
scripts under the local `tmp/` directory are not public interfaces; this guide
does not depend on them.

## 3. Prepare the training dataset

If the collected recordings already contain dry vocals, do not separate them again:

```bash
rvc prepare --source data/yushuyan_dry \
  --dataset rvc_dataset/yushuyan_bili_dry
```

If you only have Yu Shuyan recordings with accompaniment, use this alternative:

```bash
rvc prepare --source YUSHUYAN \
  --dataset rvc_dataset/yushuyan_vocals --vocals-only \
  --separation-device cpu
```

`prepare` scans only the source directory's top level and supports
MP3/WAV/FLAC/M4A/AAC/OGG. It produces 40 kHz mono PCM WAV files, skips existing
destination files by default, and leaves original recordings unchanged. Do not
arbitrarily change the input file list for an existing destination; use a new
dataset directory and experiment name when changing datasets. Separated
accompaniment is excluded from training, but Demucs cannot guarantee complete
accompaniment removal from historical recordings.

Check paths and imports (`doctor` is not a full dependency/audio-quality check):

```bash
rvc doctor --dataset rvc_dataset/yushuyan_bili_dry
python -c "import torch, torchaudio, demucs, faiss, librosa, soundfile, transformers; print('imports OK')"
```

## 4. Train and locate model files

### 4.1 Start with a 30-epoch experiment

Create a small listening experiment before increasing the epoch count. These
commands use a separate experiment name, leaving historical `yushuyan_rvc`
experiments untouched. **Choose another name if this experiment already exists**
to avoid unintentionally resuming it.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

rvc train --dataset rvc_dataset/yushuyan_bili_dry \
  --experiment yushuyan_bili_dry --stage preprocess --workers 2
rvc train --dataset rvc_dataset/yushuyan_bili_dry \
  --experiment yushuyan_bili_dry --stage features --workers 2 --device cpu
rvc train --dataset rvc_dataset/yushuyan_bili_dry \
  --experiment yushuyan_bili_dry --stage model --workers 2 \
  --epochs 30 --batch-size 1 --save-every 10 --keep-checkpoints
rvc train --dataset rvc_dataset/yushuyan_bili_dry \
  --experiment yushuyan_bili_dry --stage index --workers 2
```

The stages perform slicing/preprocessing, RMVPE pitch and HuBERT feature extraction,
model fine-tuning, and FAISS index building. Alternatively, run all stages in one
command (`--stage all` is the default):

```bash
rvc train --dataset rvc_dataset/yushuyan_bili_dry \
  --experiment yushuyan_bili_dry --epochs 30 --batch-size 1 \
  --workers 2 --device cpu --save-every 10 --keep-checkpoints
```

Choose one workflow; do not run the same experiment concurrently. In this
wrapper, training's `--device` controls **HuBERT extraction**. The F0 command uses
CPU explicitly, while upstream selects the model-training device. Training on
the tested Mac used CPU; `--device mps` does not move the full training process
to the Apple GPU. Consult upstream for CUDA configuration; no CUDA timing was measured here.

Generated paths relative to `third_party/RVC-WebUI/`:

| Path | Purpose |
| --- | --- |
| `logs/yushuyan_bili_dry/` | Slices, F0, features, logs, and G/D training checkpoints |
| `logs/yushuyan_bili_dry/G_*.pth`, `D_*.pth` | Full checkpoints including optimizer state, not direct inference models |
| `assets/weights/yushuyan_bili_dry_e<epoch>_s<step>.pth` | Periodic listening/inference models |
| `assets/weights/yushuyan_bili_dry.pth` | Final inference model after a finite run completes normally |
| `logs/yushuyan_bili_dry/added_*.index` | Usable retrieval index populated with features |
| `assets/indices/yushuyan_bili_dry_added_*.index` | Link to the usable index; the filename includes IVF parameters |

The index is **not** named simply `yushuyan_bili_dry.index`; do not select
`trained_*.index`. `--keep-checkpoints` retains every saved full G/D pair, each
approximately 1.2 GiB in the local experiment. Allow enough disk space.
Compact inference models cannot replace full G/D checkpoints for resuming
training. Unsaved updates are lost if the process exits.

**Continuous-training/resume limitation:** The wrapper exposes `--until-stopped`,
but local long-running experiments also modified upstream `train/train.py` and
`train/utils.py` for unlimited epochs, paired G/D restoration, and atomic saves.
Those changes are not currently tracked/distributed with the main repository.
A checkout obtained through `setup` therefore does not guarantee unlimited
training or identical resume behavior. For public reproduction, start with the
finite workflow above; do not assume the local continuous-training/resume
extensions ship with this repository. A fixed epoch count is not an audio-quality guarantee.

### 4.2 Measured training time

Local run on 2026-11-29: **Apple M3 Max, 16-core CPU, 128 GiB unified memory,
macOS arm64, Python 3.12.14, PyTorch 2.4.1, CPU training**. Training used 29
dry-vocal recordings totaling **64.576 minutes**, plus 2 held-out recordings
totaling **9.036 minutes**, batch size 1, workers 2, and the thread settings
above. Another CPU training job was running simultaneously: this is a shared-load
measurement, not an exclusive-machine benchmark.

| Stage | Measured time |
| --- | --- |
| Preprocessing | About 6 seconds |
| RMVPE + HuBERT extraction | About 1 minute 50 seconds |
| 30 training epochs (13,890 steps) | About **5 hours 10 minutes**, averaging 10 minutes 21 seconds/epoch |
| FAISS index building | About 8 seconds |
| One direct conversion of a 312-second input | About 2 minutes 6 seconds, excluding Demucs and mixing |
| Complete experiment including before/after conversions | About 5 hours 16 minutes |

These figures exclude installation, downloads, and browser recording. Dataset
duration, usable slice count, threads, machine load, pitch extraction, and storage
affect runtime; the figures are not a promise for every Mac/GPU. Thirty epochs
provide an initial listening checkpoint. Lower loss or successful technical
validation alone does not establish better perceived quality.

## 5. Generate Yu Shuyan-style recordings

In the same terminal, select the model trained in section 4 and supply your own
input MP3:

```bash
MODEL='third_party/RVC-WebUI/assets/weights/yushuyan_bili_dry.pth'
INPUT='WANGPEIYU/1_zhuofangcao_WPY.mp3'
mkdir -p OUTPUT
```

### 5.1 Generated vocals only

```bash
rvc infer --model "$MODEL" --input "$INPUT" \
  --output OUTPUT/zhuofangcao_generated_vocals.wav \
  --vocals-only --index-rate 0
```

Demucs separates the input first; only Wang Peiyu's vocal track enters RVC.
The output contains generated vocals without deliberately mixed accompaniment.
“Dry” means minimal accompaniment, not guaranteed perfect isolation.

### 5.2 Generated vocals with the original recording's accompaniment

```bash
rvc infer --model "$MODEL" --input "$INPUT" \
  --output OUTPUT/zhuofangcao_with_original_accompaniment.wav \
  --with-accompaniment --index-rate 0
```

Only the separated original accompaniment is mixed with generated vocals;
Wang Peiyu's vocal track is not intentionally mixed back in. Separation leakage
may remain. Mixing aligns sample rates, preserves accompaniment channels, and
reduces overall gain when necessary to prevent clipping.

### 5.3 Remove near-silent vocal gaps for inspection

```bash
rvc infer --model "$MODEL" --input "$INPUT" \
  --output OUTPUT/zhuofangcao_vocals_trimmed.wav \
  --vocals-only --trim-silence --index-rate 0
```

`--trim-silence` removes near-silent intervals with RMS below **-45 dBFS**
lasting at least **0.5 seconds**, including internal gaps, with approximately
**0.1-second** boundary padding. Short pauses remain. It trims generated output,
not the dataset or model. This is level-based detection, not precise vocal
recognition; very quiet syllables may be removed. Entirely below-threshold audio
raises an error. For already-dry inputs, omit `--vocals-only`.

Trimming changes the timeline and **cannot be combined with
`--with-accompaniment`**. One local example shortened 312.04 seconds to 204.58
seconds, removing 107.46 seconds while retaining the untrimmed intermediate.

### 5.4 Retrieval and common options

The examples above disable retrieval with `--index-rate 0` to audition the model
alone. Locate this experiment's index to enable retrieval:

```bash
find third_party/RVC-WebUI/assets/indices -name 'yushuyan_bili_dry_added_*.index'
```

Set `INDEX` to an actual returned path; do not use the placeholder literally:

```bash
INDEX='actual path to the added index file'
rvc infer --model "$MODEL" --index "$INDEX" --index-rate 0.75 \
  --input "$INPUT" --output OUTPUT/zhuofangcao_indexed_vocals.wav \
  --vocals-only --pitch 0 --protect 0.33 --rms-mix-rate 1
```

| Option | Meaning |
| --- | --- |
| `--pitch 0` | No transposition; values are semitones, not automatic singer-range adaptation |
| `--index-rate 0` / `0.75` | Disable / enable retrieval; nonzero values require a usable matching index |
| `--vocals-only` / `--with-accompaniment` | Mutually exclusive; without either, input is converted directly with no automatic separation |
| `--separation-device cpu` | Separation device; defaults to CPU |
| `--overwrite` | Explicitly permit replacing existing output; disabled by default |

Separation/trimming modes require a **single input file** and an output filename
with a WAV, FLAC, MP3, or M4A extension. Change the output extension to select
the format. Intermediate stems remain beside the output in a `*_stems_*`
directory; mixing/trimming also retains `generated_vocals.wav`. Originals are
unchanged. Intermediates are not automatically cleaned up; archive them to manage disk use.

## 6. Local results and reproduction boundaries

The local experiment `yushuyan_bili_dry_20261128` produced these files.
Their presence locally **does not mean they are distributed with the public repository**:

```text
third_party/RVC-WebUI/assets/weights/
  yushuyan_bili_dry_20261128_e30_s13890.pth
OUTPUT/TEST/yushuyan_bili_dry_20261128/
  zhuofangcao_baseline_vocals_e60.wav
  zhuofangcao_bili_dry_e30.wav
  comparison.json
  validation.json
OUTPUT/TEST/yushuyan_bili_vocal_modes_20261129/
  zhuofangcao_generated_vocals.wav
  zhuofangcao_with_original_accompaniment.wav
  zhuofangcao_generated_vocals_trimmed.wav
```

If you have these local assets, replace section 5's `MODEL` with the full e30
model path above. Both comparison clips are approximately 312 seconds at 40 kHz
and passed non-silence, finite-value, and decoding checks. No blind listening
conclusion is available, and the baseline used a different epoch count:
**the new dataset has not been shown to improve perceived quality**. Holdouts
were excluded from training, but a full subjective or quantitative generalization
evaluation has not been completed.

View all options and run the existing unit tests:

```bash
rvc --help
rvc train --help
rvc infer --help
python -m unittest test_rvc_pipeline
```

The wrapper appends external commands and timestamps to `GPT_exed.txt`.
Save detailed training output separately. `--dry-run` is a global option placed
before the subcommand. It previews training commands, but is not a completely
write-free sandbox: some directories may still be created.

```bash
rvc --dry-run train --dataset rvc_dataset/yushuyan_bili_dry \
  --experiment yushuyan_bili_dry --epochs 30 --batch-size 1 --workers 2
```

## 7. Before publishing

Treat rights to the Python wrapper, third-party RVC code, base models,
recordings, and generated samples separately. Attribution does not grant
redistribution permission. See `third_party/RVC-WebUI/LICENSE` for upstream code
and each model's release page for its terms. The main repository currently has
no root `LICENSE`; before publishing it as an open-source project, maintainers
still need to select and add a license for code they own. This document does
not grant one on their behalf.

Do not blindly run `git add .`. Review `menv/`, `env/`, browser profiles,
cookies/tokens, downloads, checkpoints, private recordings, logs, and generated
audio before uploading. `third_party/` and `tmp/` are not currently tracked
release content in the main repository. Package, review, and version any
continuous-training patches separately before distributing them. This guide
does not rely on machine-specific absolute paths, historical PIDs, or unpublished
model download URLs.

---

[English](#english) | [简体中文](#chinese)

<a id="chinese"></a>

# 京剧音色转换：王珮瑜 → 仿余叔岩

使用 `rvc_pipeline.py` 将王珮瑜等演员的录音转换为仿余叔岩音色，支持只输出
生成干声，或将生成干声与输入录音的原伴奏混合。底层采用
[RVC v2](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)、
HuBERT、RMVPE 和 FAISS，可在没有 NVIDIA 显卡的 Mac 上以 CPU 完成训练。

这是**音色转换实验**，不是历史录音修复或余叔岩本人演唱。输入的唱词、旋律、
节奏和行腔主要来自原演员，模型不能保证学会目标演员的全部唱法。
RVC 只需要目标演员的录音训练，不要求两位演员同曲、逐句配对。
`learnMp3.py` 中的 DTW + BiLSTM + Griffin-Lim 为早期实验基线，不是本文推荐流程。

> **使用边界**：仅处理自己拥有相应权利或已获许可的音频，遵守平台规则。
> 公开可播放不等于允许下载、训练或再分发。本文不授予任何第三方录音、模型或
> 演员声音的使用权；分享结果时应明确标注“AI 音色转换”，不要冒充本人录音。

## 1. 环境与依赖（menv）

以下命令在**仓库根目录**、macOS 的 bash/zsh 中运行。实测组合为 Apple Silicon、
Python **3.12.14**、PyTorch **2.4.1**；Linux/CUDA 请按上游 RVC 配置兼容环境，
不要直接套用 macOS 的依赖版本。

### 1.1 安装系统工具并创建虚拟环境

已安装 [Homebrew](https://brew.sh/) 的 Mac：

```bash
brew install git ffmpeg uv
uv python install 3.12
uv venv --python 3.12 menv
source menv/bin/activate
python --version
ffmpeg -version
```

`menv/` 是虚拟环境目录名，不是单独的软件。已有 `env/` 环境也可使用，但不要在
训练过程中重新创建或升级正在使用的环境。

### 1.2 安装哪些依赖

| 文件 / 包 | 用途 | 本流程是否需要 |
| --- | --- | --- |
| `requirements-rvc-macos.txt` | macOS/Python 3.12 的 RVC 训练、特征和推理依赖，包含 torch、torchaudio、FAISS、NumPy、librosa 等 | 是 |
| `demucs==4.0.1` | 从带伴奏输入分离人声；`--vocals-only`、`--with-accompaniment` 使用 | 是，单独安装 |
| `huggingface_hub[cli]` | 下载 HuBERT、RMVPE 和预训练权重 | 是，单独安装 |
| `yt-dlp` | 获取获准下载的 Bilibili 音轨 | 使用下载方案时安装 |
| `requirements.txt` | 原频谱回归等实验依赖 | 不用于本文 RVC 环境 |

```bash
uv pip install --python menv/bin/python -r requirements-rvc-macos.txt \
  'demucs==4.0.1' 'huggingface_hub[cli]>=0.34,<1' yt-dlp
```

**不要再往同一环境安装 `requirements.txt`**：它要求 NumPy >= 2、
librosa >= 0.11，与 RVC 文件的 NumPy < 2、librosa < 0.11 冲突。
Python 的 `ffmpeg-python` 包也不能代替系统 `ffmpeg`。

有系统 Python 3.12、希望不用 uv 时，可改用下面这一组命令创建新环境：

```bash
python3.12 -m venv menv
source menv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-rvc-macos.txt \
  'demucs==4.0.1' 'huggingface_hub[cli]>=0.34,<1' yt-dlp
```

uv 创建的环境可能没有 pip；遇到 `No module named pip`，直接使用前面的
`uv pip install --python menv/bin/python ...` 即可。

### 1.3 初始化 RVC 与基础模型

本项目的 CLI **默认把子进程交给 `env/bin/python`**。使用 `menv` 时必须显式传
`--python`；只激活虚拟环境还不够。为便于复制后续命令，在当前终端定义一个
shell 函数（它不是需要另装的命令）：

```bash
rvc() {
  "$VIRTUAL_ENV/bin/python" rvc_pipeline.py \
    --python "$VIRTUAL_ENV/bin/python" "$@"
}
rvc setup
```

等价的完整调用是
`menv/bin/python rvc_pipeline.py --python menv/bin/python setup`。
新终端需要重新激活环境、回到仓库根目录并定义此函数。

`setup` 只克隆/检查上游，不安装依赖，也不下载模型。实测所用上游提交为
`81eed5e8f68b6bed1789f682fe78cdd324495afc`；在**刚克隆、无本地修改**的
`third_party/RVC-WebUI/` 中可固定到该版本：

```bash
git -C third_party/RVC-WebUI checkout --detach \
  81eed5e8f68b6bed1789f682fe78cdd324495afc
```

从上游指定的 [Hugging Face 模型库](https://huggingface.co/lj1995/VoiceConversionWebUI)
下载资源，保持如下路径：

```bash
hf download lj1995/VoiceConversionWebUI --revision main \
  --include 'hubert_base/*' --local-dir third_party/RVC-WebUI/assets
hf download lj1995/VoiceConversionWebUI rmvpe.pt --revision main \
  --local-dir third_party/RVC-WebUI/assets/rmvpe
hf download lj1995/VoiceConversionWebUI --revision main \
  --include 'pretrained_v2/f0G40k.pth' 'pretrained_v2/f0D40k.pth' \
  --local-dir third_party/RVC-WebUI/assets
hf download lj1995/VoiceConversionWebUI mute.zip --revision main \
  --local-dir third_party/RVC-WebUI/.model-downloads
python -m zipfile -e third_party/RVC-WebUI/.model-downloads/mute.zip \
  third_party/RVC-WebUI/logs
```

```text
third_party/RVC-WebUI/
├── assets/hubert_base/{config.json,preprocessor_config.json,pytorch_model.bin}
├── assets/rmvpe/rmvpe.pt
├── assets/pretrained_v2/{f0G40k.pth,f0D40k.pth}
└── logs/mute/              # 含 0_gt_wavs、3_feature768、2a_f0、2b-f0nsf
```

首次人声分离还会下载 Demucs `htdemucs` 权重，缓存位于
`tmp/demucs_cache/`，需要联网。不要加载不可信来源的 `.pth` 文件。

## 2. 从 Bilibili 获取干声训练数据

### 2.1 选数据与保留来源

本地实验参考入口：[余叔岩《鱼肠剑》干声伴奏分离](https://b23.tv/aURGv9Z)
（`BV1eL3izMEeE`）。当时的合集有 31 条录音，每条包含独立的干声和伴奏分 P。
链接与平台接口可能变化；此处仅说明来源，不代表授权或保证现在仍可获取。

选中标题为“干声”的分 P，核对录音演员，**不要下载伴奏分 P 当作训练数据**。
排除 AI 合成、多人混唱和误标录音。按原始录音划分训练/留出集，不要将同一录音的
不同切片分到两边。记录 BVID、分 P、标题、URL、授权依据、时长和处理方式。
“干声”也可能是算法分离的结果，应试听检查锣鼓残留、失真、缺字和静音。

### 2.2 优先下载获准获取的音轨

先在网页确认实际干声分 P；下面的 `p=1` **只是示例**，需要按页面替换：

```bash
mkdir -p downloads/yushuyan_raw data/yushuyan_dry data/yushuyan_holdout
URL='https://www.bilibili.com/video/BV1eL3izMEeE/?p=1'
python -m yt_dlp --no-playlist --list-formats "$URL"
python -m yt_dlp --no-playlist --no-overwrites \
  -f 'bestaudio' -o 'downloads/yushuyan_raw/%(id)s.%(ext)s' "$URL"
```

将实际下载文件转成 WAV，例如下载结果为 `recording.m4a`：

```bash
ffmpeg -hide_banner -loglevel error -n \
  -i downloads/yushuyan_raw/recording.m4a \
  -vn -ac 1 -ar 40000 -c:a pcm_s16le data/yushuyan_dry/recording.wav
ffmpeg -hide_banner -loglevel error -xerror \
  -i data/yushuyan_dry/recording.wav -f null -
```

`recording.m4a` 是占位文件名，请替换成上一步实际输出。`-n` 避免覆盖；
保留原始文件。其余录音重复执行，留出录音放入 `data/yushuyan_holdout/`，
不要混入后面传给训练的目录。

遇到 HTTP 403/567，不要把错误 HTML 改名为音频后继续训练，也不要反复重试或
绕过访问限制；可以联系上传者取得文件。只有正常网页播放被允许、且你拥有相应
录制和训练许可时，才考虑下面的录制方法。

### 2.3 可选：正常浏览器播放时录制视频音轨

本地实验在下载失败后，通过独立 Chrome 配置正常播放，再用
`HTMLVideoElement.captureStream()` 与 `MediaRecorder` 录制**该视频的音轨**。
未录麦克风，也未内录整台电脑的声音；无需授予麦克风权限。
这不会自动分离人声，仍必须播放“干声”分 P。录制按 1 倍速进行，耗时约等于播放时长。

手动复现：使用独立 Chrome 配置打开获准录制的干声页面，关闭自动连播，先确认
播放正常。等页面稳定、播放器加载完成后，在开发者工具 Console 中执行下面代码。
不要粘贴来自不可信来源的控制台代码；下段仅捕获当前页面首个 `<video>` 的音轨，
结束后下载 `vocals.webm`。需保持页面打开，浏览器及网站必须支持此 API。

```javascript
await (async () => {
  const video = document.querySelector("video");
  if (!video || video.readyState < 2 ||
      !Number.isFinite(video.duration) || video.duration <= 0) {
    throw new Error("请先加载并确认正确的干声分 P");
  }
  if (!video.captureStream ||
      !MediaRecorder.isTypeSupported("audio/webm;codecs=opus")) {
    throw new Error("当前浏览器不支持所需录音 API");
  }
  video.pause();
  video.loop = false;
  video.muted = true;
  video.playbackRate = 1;
  if (video.currentTime > 0.01) {
    await new Promise((resolve, reject) => {
      video.addEventListener("seeked", resolve, {once: true});
      video.addEventListener("error", () => reject(new Error("定位失败")), {once: true});
      video.currentTime = 0;
    });
  }
  const stream = video.captureStream();
  try {
    const tracks = stream.getAudioTracks();
    if (tracks.length !== 1) throw new Error("未获得唯一音轨");
    const recorder = new MediaRecorder(new MediaStream(tracks), {
      mimeType: "audio/webm;codecs=opus", audioBitsPerSecond: 128000
    });
    const chunks = [];
    recorder.ondataavailable = event => {
      if (event.data.size) chunks.push(event.data);
    };
    const stopped = new Promise((resolve, reject) => {
      recorder.onstop = resolve;
      recorder.onerror = event => reject(event.error);
    });
    let timer;
    const ended = new Promise((resolve, reject) => {
      video.addEventListener("ended", resolve, {once: true});
      video.addEventListener("error", () => reject(new Error("播放失败")), {once: true});
      timer = setTimeout(() => reject(new Error("播放超时，请检查缓冲或暂停")),
                         (video.duration + 30) * 1000);
    });
    recorder.start(1000);
    try {
      await video.play();
      await Promise.race([
        ended,
        stopped.then(() => { throw new Error("录音在播放结束前停止"); })
      ]);
    } finally {
      clearTimeout(timer);
      if (recorder.state !== "inactive") recorder.stop();
    }
    await stopped;
    const url = URL.createObjectURL(new Blob(chunks, {type: recorder.mimeType}));
    const link = document.createElement("a");
    link.href = url;
    link.download = "vocals.webm";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  } finally {
    for (const track of stream.getTracks()) track.stop();
  }
})();
```

播放结束时录制器停止并触发下载；验证时长、非静音和实际内容后再用于训练。
将下载的 WebM 放入
`downloads/yushuyan_raw/`，按 2.2 节的 ffmpeg 命令转为 40 kHz 单声道 WAV。
WebM 是有损 Opus 录制，不是原始母带；报错、不完整或静音文件不可直接入库。
本机历史自动化脚本在 `tmp/`，不是公开发行接口，本文流程不依赖这些文件。

## 3. 准备训练集

如果收集到的已经是干声，不再重复做人声分离：

```bash
rvc prepare --source data/yushuyan_dry \
  --dataset rvc_dataset/yushuyan_bili_dry
```

如果只有带伴奏的余叔岩录音，改用：

```bash
rvc prepare --source YUSHUYAN \
  --dataset rvc_dataset/yushuyan_vocals --vocals-only \
  --separation-device cpu
```

`prepare` 只扫描源目录第一层，支持 MP3/WAV/FLAC/M4A/AAC/OGG，生成 40 kHz、
单声道 PCM WAV；已有目标文件默认跳过，不修改原录音。不要对同一目标目录随意
更换输入文件清单；更换数据时使用新的数据集目录和实验名。
分离后的伴奏不参与训练；即使使用 Demucs，也不能保证完全去掉老唱片的伴奏。

可快速检查依赖和路径（`doctor` 不是完整依赖/音频质量检查）：

```bash
rvc doctor --dataset rvc_dataset/yushuyan_bili_dry
python -c "import torch, torchaudio, demucs, faiss, librosa, soundfile, transformers; print('imports OK')"
```

## 4. 训练与模型文件

### 4.1 先跑 30 轮实验

推荐先完成小规模试听，再决定是否增加轮数。下面采用同一个独立实验名，
不会覆盖历史 `yushuyan_rvc` 实验。**已有同名实验时换一个新名字**，避免意外续训。

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

rvc train --dataset rvc_dataset/yushuyan_bili_dry \
  --experiment yushuyan_bili_dry --stage preprocess --workers 2
rvc train --dataset rvc_dataset/yushuyan_bili_dry \
  --experiment yushuyan_bili_dry --stage features --workers 2 --device cpu
rvc train --dataset rvc_dataset/yushuyan_bili_dry \
  --experiment yushuyan_bili_dry --stage model --workers 2 \
  --epochs 30 --batch-size 1 --save-every 10 --keep-checkpoints
rvc train --dataset rvc_dataset/yushuyan_bili_dry \
  --experiment yushuyan_bili_dry --stage index --workers 2
```

四步分别执行切片预处理、RMVPE 音高/HuBERT 特征提取、模型微调、FAISS 索引构建。
也可一次运行（`--stage all` 是默认值）：

```bash
rvc train --dataset rvc_dataset/yushuyan_bili_dry \
  --experiment yushuyan_bili_dry --epochs 30 --batch-size 1 \
  --workers 2 --device cpu --save-every 10 --keep-checkpoints
```

两种写法选一种，不要并发运行同名实验。`--device` 在本包装器的训练流程中
控制 **HuBERT 特征提取**；F0 命令固定使用 CPU，模型训练设备由上游自动选择。
本机模型训练使用 CPU，不能通过 `--device mps` 把完整训练切换到 Apple GPU。
CUDA 设备、版本与显存配置应参考上游文档，本文没有 CUDA 耗时实测。

生成文件相对于 `third_party/RVC-WebUI/`：

| 路径 | 用途 |
| --- | --- |
| `logs/yushuyan_bili_dry/` | 切片、F0、特征、日志及 G/D 训练断点 |
| `logs/yushuyan_bili_dry/G_*.pth`、`D_*.pth` | 含优化器状态的完整断点，不是直接推理模型 |
| `assets/weights/yushuyan_bili_dry_e<轮数>_s<步数>.pth` | 每隔指定轮数保存的试听模型 |
| `assets/weights/yushuyan_bili_dry.pth` | 正常完成有限轮数训练后生成的最终推理模型 |
| `logs/yushuyan_bili_dry/added_*.index` | 加入特征后的可用检索索引 |
| `assets/indices/yushuyan_bili_dry_added_*.index` | 指向可用索引的链接，名称包含 IVF 等参数 |

索引文件**不是**固定命名的 `yushuyan_bili_dry.index`，也不要选 `trained_*.index`。
`--keep-checkpoints` 保留各次完整 G/D 对，本地每对约 1.2 GiB，长期训练需预留空间。
推理小模型不能代替 G/D 完整断点续训；进程退出后，未写入断点的更新不会保留。

**持续训练与续训限制**：包装器提供 `--until-stopped`，但本机长期实验还修改了
上游的 `train/train.py`、`train/utils.py`，用于无限轮次、完整 G/D 配对恢复与
原子保存。这些修改目前没有随主仓库跟踪发布；直接 `setup` 克隆得到的版本
不能据此保证无限训练或相同续训行为。公开复现请先使用上述有限轮数流程；
不要把本机持续训练和可靠续训当作已经随仓库提供的功能。有限轮数也不是音质保证。

### 4.2 实测需要多久

2026-11-29 本地实验：**Apple M3 Max，16 核 CPU，128 GiB 统一内存，macOS arm64，
Python 3.12.14，PyTorch 2.4.1，CPU 训练**。29 条干声共 **64.576 分钟**，
另留出 2 条共 **9.036 分钟**；batch size 1、workers 2，线程环境变量如上。
同时还有另一项 CPU 训练运行，因此这是共享负载下的记录，不是独占机器基准。

| 阶段 | 实测用时 |
| --- | --- |
| 预处理 | 约 6 秒 |
| RMVPE + HuBERT 特征 | 约 1 分 50 秒 |
| 模型训练 30 轮（13,890 step） | 约 **5 小时 10 分**，平均约 10 分 21 秒/轮 |
| FAISS 索引 | 约 8 秒 |
| 312 秒输入的一次直接转换 | 约 2 分 6 秒，不含 Demucs 分离和伴奏混音 |
| 含训练前后两次试听的完整实验 | 约 5 小时 16 分 |

不包括安装、下载和浏览器录制。数据时长、有效切片数量、线程数、机器负载、
音高提取和硬盘都会影响耗时；不能把该数字当成所有 Mac/GPU 的承诺。
30 轮只用于建立可试听起点，训练损失降低或技术验证通过不证明主观音质更好。

## 5. 生成仿余叔岩录音

在同一终端设定模型和输入；模型来自第 4 节自己的训练，输入 MP3 需自行准备：

```bash
MODEL='third_party/RVC-WebUI/assets/weights/yushuyan_bili_dry.pth'
INPUT='WANGPEIYU/1_zhuofangcao_WPY.mp3'
mkdir -p OUTPUT
```

### 5.1 只生成干声

```bash
rvc infer --model "$MODEL" --input "$INPUT" \
  --output OUTPUT/zhuofangcao_generated_vocals.wav \
  --vocals-only --index-rate 0
```

先用 Demucs 分离输入，只将王珮瑜人声送入 RVC，输出生成干声，不混入伴奏。
“干声”是尽可能少伴奏，不保证完全无伴奏残留。

### 5.2 生成干声 + 王珮瑜原录音的伴奏

```bash
rvc infer --model "$MODEL" --input "$INPUT" \
  --output OUTPUT/zhuofangcao_with_original_accompaniment.wav \
  --with-accompaniment --index-rate 0
```

仅把分离出的原伴奏加到生成干声上，不主动混回王珮瑜人声；分离泄漏仍可能存在。
混音自动统一采样率、保留伴奏声道，并在峰值过高时统一降低增益，避免削波。

### 5.3 去掉干声中的近静音，便于试听

```bash
rvc infer --model "$MODEL" --input "$INPUT" \
  --output OUTPUT/zhuofangcao_vocals_trimmed.wav \
  --vocals-only --trim-silence --index-rate 0
```

`--trim-silence` 按固定阈值去除 RMS 低于 **-45 dBFS**、至少 **0.5 秒**的
近静音区间（含内部间隔），保留约 **0.1 秒**边界余量；短停顿保留。
这只裁剪生成结果，不改变训练集或模型，且不是精确的人声识别，极轻的唱词可能
被误裁。全程低于阈值会报错。已有干声输入可省略 `--vocals-only`。

裁剪会改变时间轴，因此**不能与 `--with-accompaniment` 同用**。
本机示例从 312.04 秒缩至 204.58 秒，移除 107.46 秒；未裁剪样本保留。

### 5.4 开启检索与常用参数

以上用 `--index-rate 0` 关闭检索，便于先听模型本身。要使用本实验索引：

```bash
find third_party/RVC-WebUI/assets/indices -name 'yushuyan_bili_dry_added_*.index'
```

把实际查到的一个路径填入 `INDEX`，不要原样使用占位文件名：

```bash
INDEX='实际的 added 索引文件路径'
rvc infer --model "$MODEL" --index "$INDEX" --index-rate 0.75 \
  --input "$INPUT" --output OUTPUT/zhuofangcao_indexed_vocals.wav \
  --vocals-only --pitch 0 --protect 0.33 --rms-mix-rate 1
```

| 参数 | 含义 |
| --- | --- |
| `--pitch 0` | 不转调；单位为半音，不会自动解决男女声/音域差异 |
| `--index-rate 0` / `0.75` | 关闭检索 / 使用索引；不为 0 时需有可用的匹配索引 |
| `--vocals-only` / `--with-accompaniment` | 互斥；不加两者则直接转换输入，不自动去伴奏 |
| `--separation-device cpu` | 分离设备，默认 CPU |
| `--overwrite` | 显式允许覆盖已有输出，默认不覆盖 |

上述分离/裁剪模式要求**单个输入文件**和带扩展名的输出文件，支持
WAV、FLAC、MP3、M4A；改输出扩展名即可选择格式。中间文件保存在输出旁的
`*_stems_*` 目录，包括分离轨；混音/裁剪时也保留 `generated_vocals.wav`。
原始输入不会改动。这些中间文件不会自动清理，需要自行归档以控制空间。

## 6. 本地实验结果与复现边界

本机已有实验 `yushuyan_bili_dry_20261128`，其文件**不代表已随开源仓库分发**：

```text
third_party/RVC-WebUI/assets/weights/
  yushuyan_bili_dry_20261128_e30_s13890.pth
OUTPUT/TEST/yushuyan_bili_dry_20261128/
  zhuofangcao_baseline_vocals_e60.wav
  zhuofangcao_bili_dry_e30.wav
  comparison.json
  validation.json
OUTPUT/TEST/yushuyan_bili_vocal_modes_20261129/
  zhuofangcao_generated_vocals.wav
  zhuofangcao_with_original_accompaniment.wav
  zhuofangcao_generated_vocals_trimmed.wav
```

持有这些本地文件时，可将第 5 节 `MODEL` 替换为上述 e30 模型完整路径。
旧/新试听均约 312 秒、40 kHz，通过非静音、有限数值和解码等技术检查；
尚无盲听结论，且对照模型轮数不同，**不能宣称新数据一定提升了音质**。
留出集没有参与训练，但尚未形成完整的主观评测或量化泛化报告。

查看全部参数和运行现有单元测试：

```bash
rvc --help
rvc train --help
rvc infer --help
python -m unittest test_rvc_pipeline
```

包装器执行的外部命令及时间追加到 `GPT_exed.txt`；训练详细输出应另行保存。
`--dry-run` 是全局参数，位于子命令前，可预览训练命令，但它不是完全无文件写入的
沙箱（某些目录仍可能创建）：

```bash
rvc --dry-run train --dataset rvc_dataset/yushuyan_bili_dry \
  --experiment yushuyan_bili_dry --epochs 30 --batch-size 1 --workers 2
```

## 7. 开源发布注意事项

本仓库的 Python 包装器、第三方 RVC 代码、基础模型、录音和生成样本的权利应分别
处理；引用来源不等于获得再分发许可。上游代码许可见
`third_party/RVC-WebUI/LICENSE`，各模型以其发布页许可为准。
主仓库目前没有根目录 `LICENSE`，正式作为开源项目发布前，维护者仍需选定并补充
适用于自有代码的许可证；本文不代为授权。

不要直接 `git add .`：`menv/`、`env/`、浏览器配置、cookies/令牌、下载数据、
训练断点、私人音频、日志和生成结果不应未经检查上传。`third_party/` 和 `tmp/`
目前不是主仓库跟踪的发行内容；如需发布持续训练补丁，应先单独整理、审查并明确
版本。本文不依赖本机绝对路径、历史进程 PID 或未发布的模型下载地址。
