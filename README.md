[![CI](https://img.shields.io/github/actions/workflow/status/Gosayram/gs-tts/ci.yml?branch=main)](https://github.com/Gosayram/gs-tts/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**English** | [Русский](README.ru.md)

# gs-tts — Russian TTS pipeline

A registry of open datasets with license gating → download → cleaning → stress
marks → fine-tuning of [tiny-voca-ru](https://huggingface.co/egnch/tiny-voca-ru) → ONNX.
macOS (Apple Silicon) and Linux/NVIDIA.

- **18 MB ONNX** (~4.5M params) — the lightweight niche: vosk-tts ships 747 MB,
  TeraTTSv2 1.17 GB
- **Quality is measured, not claimed**: CER via a light ASR on a fixed 200-phrase
  set, RTF, duration ratio — see [docs/mechanism.md](docs/mechanism.md)
- **Rust where it is heavy**: data cleaning and audio decoding run natively
  (rayon + symphonia); Python remains only for training and the text frontend

## Datasets

| Key | Contents | License | Commercial | Download |
|---|---|---|---|---|
| `dialogs` | Masha 9.9 h / Dima 6.2 h / Sveta 4.4 h, stress marks applied | OpenRAIL | yes, with restrictions | automatic (HF) |
| `denis`, `dmitri` | male Mozilla voices, ~2 h | CC0 | yes | manual (Data Collective, API key), WEBM → WAV via ffmpeg |
| `librispeech-ru` | LibriVox audiobooks, ~98 h | Public domain (US) | yes | downloaded; NeMo JSONL manifests (train/dev/test) |
| `tonebooks`, `tonewebinars` | Vikhrmodels audiobooks and webinars | Apache-2.0 | yes | automatic (HF); parquet → metadata.csv conversion |
| `espeech-webinars` | webinars, ~800 h | Apache-2.0 | yes | manual (tar ~70 GB in parts) |
| `common-voice-ru` | Mozilla crowdsourced | CC0 | yes | manual (gated on HF) |
| `tiny-voca-ru-dataset` | the base model's own set, 20,287 clips / 23.8 h, F+M | CC-BY-4.0 | yes | automatic (HF) |
| `tonespeak` | Vikhrmodels, ~29 h with intonation descriptions | Apache-2.0 | yes | automatic (HF); parquet → conversion |
| `common-voice-21-ru` | Mozilla crowdsourced, ~220 h | CC0 | yes | automatic (HF, ungated parquet) |
| `rudevices` | device readings, ~369 h | CC-BY-4.0 | yes | automatic (HF); verify layout |
| `rulibrispeech-hf` | RuLS (SLR96) as parquet | CC-BY-4.0 | yes | automatic (HF); original tar is Public domain |
| `espeech-buldjat` / `tuchniyzhab` / `upvote` | YouTube segments, 54/306/296 h | Apache-2.0 | yes | automatic (HF); speaker via diarization |
| `yodalingua-ru` | YodaLingua Russian | CC-BY-4.0 | yes | manual (gated on HF) |
| `betterset` | the TeraTTS training set | Apache-2.0 | yes | manual (gated auto on HF) |
| `sova` | SOVA: RuAudiobooksDevices 298 h (manual annot.), RuDevices 101 h; 32,328 h total | CC-BY-4.0 | yes | manual (Yandex Disk tars) |
| `espeech-podcasts` | podcasts, ~3200 h | CC-BY-NC | **no** | blocked by policy |
| `golos-opus` | Golos ASR corpus | CC-BY-NC | **no** | blocked by policy |
| `elevenlabs-ru` | synthetic ElevenLabs voices | CC-BY-NC | **no** | blocked by policy |
| `notebooklm-ru` | NotebookLM readings | CC-BY-NC | **no** | blocked by policy |
| `biggest-ru-book` | audiobooks, large | not stated | **no** | blocked by policy |
| `ruslan` | large corpus | CC-BY-NC-SA | **no** | blocked by policy |
| `balalaika` | large corpus | CC-BY-NC-ND | **no** | blocked by policy |

A new dataset is a single `DatasetSpec` entry in `src/gs_tts/registry.py`. The policy has
two modes: commercial (default) is fail-closed — NC/ND and "other/unknown" stop the
download; personal non-commercial (`--personal`) allows NC sets (`ruslan`, `golos-opus`) —
keep the model private. Alternative engines — [docs/tts-engines.md](docs/tts-engines.md).

## Quick start

```bash
uv sync                 # light deps; tests and ruff work without PyTorch
uv run pytest

uv sync --extra train   # training stack: torch, librosa, transformers…
uv run gs-tts download --dataset dialogs --speaker M --emotion neutral
uv run gs-tts base      # base model + LICENSE/NOTICE into base/
uv run gs-tts clean     # rejects go to work/clean/rejected.jsonl
uv run gs-tts prepare   # stress marks and alignment → work/prepared
uv run gs-tts train --device cpu --steps 5000 --save-every 500
uv run gs-tts export
uv run gs-tts speak --voice masha --text "На двери старинного замка висел ржавый замок."

# everything in one command; steps are skipped by .done markers, training resumes from last.pt:
uv run gs-tts all --text "Пробная фраза."
```

Other voices: `--speaker D` + `--init-voice M --voice dima`. Emotions are repeatable:
`--emotion neutral --emotion calm`.

## Language packs and text matching

`uv sync --extra frontend` installs the tiny-voca-ru frontend (pure Python + numpy,
no torch): normalization, stress marks (dictionary + RUAccent neural model),
homograph resolution, G2P with palatalization, voicing and vowel reduction.
The language pack `packs/main.json` sits on top:

```json
{
  "replace": [["\\bLLM\\b", "эл эл эм"]],
  "words": {"дожил": "дож+ил", "фавикон": "ф+авикон"}
}
```

```bash
uv run gs-tts pack                                        # validate the pack
uv run gs-tts read --text "Дожил дед, gs-tts и LLM."      # report: word → reading → IPA → pause
uv run gs-tts read --file chapter.txt --stress full --json work/read.json
uv run gs-tts speak --pack packs/main.json --text "..." --voice masha
```

- **Overlay report**: each word with stress and «ё», per-word IPA transcription
  (ˈ marks the stressed vowel; cross-word assimilations are not shown) and a
  recommended pause: `, ; :` ≈250–300 ms, `—` ≈350, `…` ≈400, `. ! ?` ≈550.
  Punctuation is part of the model inventory and is voiced as pauses.
- **Matching**: `replace` — regex before normalization (brands, Latin, abbreviations);
  `words` — exact readings on word boundaries, case-insensitive, longest keys first.
  Initialisms go with **spaces** ("эл эл эм"): a hyphen turns them into one phonetic
  word with clitics and breaks the articulation.
- **Validation**: «+» only before a vowel, keys without «+», regex without empty
  matches. Unreadable leftovers (Latin without a replace rule) are rejected with a hint.

## Rust mechanism

The hot paths live in the `rust/gs-tts` crate (fast, no libsndfile): cleaning is
parallelized over cores (rayon), MP3/WAV/FLAC decoding — symphonia. Python remains
only for training (torch) and the tiny-voca-ru text frontend — both are called as
subprocesses.

```bash
cargo test --manifest-path rust/gs-tts/Cargo.toml
cargo run --manifest-path rust/gs-tts/Cargo.toml -- clean \
  --metadata work/metadata.csv --audio-root data/dialogs --out work/clean
```

The mechanism design and the measurable quality protocol — [docs/mechanism.md](docs/mechanism.md).

## Dataset builder from your own audiobooks

`gs-tts build-dataset` turns a folder of audiobooks (.mp3/.m4b/.wav/.flac) into a
LJSpeech-style training set in one pass: Silero VAD slices speech on pauses (2–12 s),
whisper.cpp (Metal on Apple Silicon) transcribes, tempo/hallucination filters drop
defects, output is `wavs/` + `metadata.csv` + `gs_metadata.csv` (`audio,text,speaker`
— feeds straight into `clean`/`prepare`). Resumable per source file; VAD and Whisper
models download on first run. No ffmpeg needed — decoding is symphonia.

```bash
caffeinate -i cargo run --release --manifest-path rust/gs-tts/Cargo.toml -- \
  build-dataset --input raw_books --out dataset_out --speaker myvoice
```

Running it on your own recordings is the license-clean way to add training data.

## Speed on Mac and MPS

A 20-step run with the heavy phase enabled:

```bash
time caffeinate -i uv run gs-tts train --device cpu --steps 20 --save-every 100 --out work/speedtest
```

Multiply `elapsed` between steps 15 and 20 (in the log) by 1000. One Apple GPU
operation computes in float64 — MPS needs a CPU-offload patch of `_pulse_train_and_phase`
in `tiny_voca_ru/model.py` first; then try `--device mps`.

> [!WARNING]
> Intel Macs are untested and unsupported: PyTorch builds in the pinned versions are
> Apple Silicon only.

## Resume after an interruption

`gs-tts train` sees `work/run/last.pt` and switches to resume mode — on any device:
start on the Mac, continue on a rented NVIDIA card (copy `work/prepared`, `base/`,
bring back `work/run/`). The CUDA index for a rented machine:

<details>
<summary>uv configuration for CUDA wheels</summary>

```toml
[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cu126" }]
```

</details>

## Credits and licenses

```bash
uv run gs-tts credits   # builds CREDITS.md from the registry — ship it next to the model
```

The base model terms — `base/LICENSE` and `base/NOTICE` after `gs-tts base`.

## Development

```bash
uv run ruff check --fix . && uv run ruff format .
uv run mypy src tests
pre-commit install
cargo test --manifest-path rust/gs-tts/Cargo.toml
```

CI (`.github/workflows/ci.yml`): ruff + mypy strict + pytest and rustfmt + clippy
(`-D warnings`) + cargo test on push/PR. The `Dockerfile` — onnxruntime inference,
dependencies via `uv sync --frozen --no-dev`.

## Limitations

- The full `dialogs` download is ~5.6 GB; the per-voice filter runs after the whole
  repository is downloaded (shortcut: file names are not guaranteed — check the layout
  and add `allow_patterns`).
- `clean` does not transcode or resample: reject flags and loudness only; WEBM goes
  through ffmpeg first.
