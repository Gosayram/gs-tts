[![CI](https://img.shields.io/github/actions/workflow/status/Gosayram/gs-tts/ci.yml?branch=main)](https://github.com/Gosayram/gs-tts/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[English](README.md) | **Русский**

# gs-tts — русский TTS-конвейер

Реестр открытых датасетов с проверкой лицензий → скачивание → очистка → ударения →
дообучение [tiny-voca-ru](https://huggingface.co/egnch/tiny-voca-ru) → ONNX.
macOS (Apple Silicon) и Linux/NVIDIA.

- **18 МБ ONNX** (~4,5M параметров) — лёгкая ниша: vosk-tts везёт 747 МБ,
  TeraTTSv2 — 1,17 ГБ
- **Качество измеряется, а не заявляется**: CER через лёгкий ASR на фиксированном
  сете из 200 фраз, RTF, отношение длительностей — см. [docs/mechanism.md](docs/mechanism.md)
- **Rust там, где тяжело**: очистка данных и декодирование аудио — нативно
  (rayon + symphonia); Python остаётся только для обучения и текстового фронтенда

## Датасеты

| Ключ | Что внутри | Лицензия | Коммерция | Скачивание |
|---|---|---|---|---|
| `dialogs` | Masha 9,9 ч / Dima 6,2 ч / Sveta 4,4 ч, ударения проставлены | OpenRAIL | да, с ограничениями | автоматически (HF) |
| `denis`, `dmitri` | мужские голоса Mozilla, ~2 ч | CC0 | да | вручную (Data Collective, API-ключ), WEBM → WAV через ffmpeg |
| `librispeech-ru` | аудиокниги LibriVox, ~98 ч | Public domain (US) | да | скачан; NeMo JSONL-манифесты (train/dev/test) |
| `tonebooks`, `tonewebinars` | аудиокниги и вебинары Vikhrmodels | Apache-2.0 | да | автоматически (HF); parquet → конвертация в metadata.csv |
| `espeech-webinars` | вебинары, ~800 ч | Apache-2.0 | да | вручную (tar ~70 ГБ частями) |
| `common-voice-ru` | краудсорс Mozilla | CC0 | да | вручную (gated на HF) |
| `tiny-voca-ru-dataset` | родной сет базовой модели, 20 287 клипов / 23,8 ч, F+M | CC-BY-4.0 | да | автоматически (HF) |
| `tonespeak` | Vikhrmodels, ~29 ч с описаниями интонаций | Apache-2.0 | да | автоматически (HF); parquet → конвертация |
| `common-voice-21-ru` | краудсорс Mozilla, ~220 ч | CC0 | да | автоматически (HF, ungated parquet) |
| `rudevices` | начитка устройств, ~369 ч | CC-BY-4.0 | да | автоматически (HF); проверить раскладку |
| `rulibrispeech-hf` | RuLS (SLR96) в parquet | CC-BY-4.0 | да | автоматически (HF); оригинальный tar — Public domain |
| `espeech-buldjat` / `tuchniyzhab` / `upvote` | YouTube-сегменты, 54/306/296 ч | Apache-2.0 | да | автоматически (HF); спикер — диаризация |
| `yodalingua-ru` | YodaLingua Russian | CC-BY-4.0 | да | вручную (gated на HF) |
| `betterset` | тренировочный сет TeraTTS | Apache-2.0 | да | вручную (gated auto на HF) |
| `sova` | SOVA: RuAudiobooksDevices 298 ч (ручная разметка), RuDevices 101 ч; всего 32 328 ч | CC-BY-4.0 | да | вручную (тары с Яндекс Диска) |
| `espeech-podcasts` | подкасты, ~3200 ч | CC-BY-NC | **нет** | заблокирован политикой |
| `golos-opus` | ASR-корпус Golos | CC-BY-NC | **нет** | заблокирован политикой |
| `elevenlabs-ru` | синтетические голоса ElevenLabs | CC-BY-NC | **нет** | заблокирован политикой |
| `notebooklm-ru` | начитка NotebookLM | CC-BY-NC | **нет** | заблокирован политикой |
| `biggest-ru-book` | аудиокниги, крупный | не заявлена | **нет** | заблокирован политикой |
| `ruslan` | большой корпус | CC-BY-NC-SA | **нет** | заблокирован политикой |
| `balalaika` | большой корпус | CC-BY-NC-ND | **нет** | заблокирован политикой |

Новый датасет — одна запись `DatasetSpec` в `src/gs_tts/registry.py`. Политика — два режима:
commercial (по умолчанию) — fail-closed, NC/ND и «other/unknown» останавливают скачивание;
личный некоммерческий — флаг `--personal` разрешает NC-наборы (`ruslan`, `golos-opus`),
модель держите приватной. Альтернативные движки синтеза — [docs/tts-engines.md](docs/tts-engines.md).

## Быстрый старт

```bash
uv sync                 # лёгкие зависимости; тесты и ruff работают без PyTorch
uv run pytest

uv sync --extra train   # стек обучения: torch, librosa, transformers…
uv run gs-tts download --dataset dialogs --speaker M --emotion neutral
uv run gs-tts base      # базовая модель + LICENSE/NOTICE в base/
uv run gs-tts clean     # брак в work/clean/rejected.jsonl
uv run gs-tts prepare   # ударения и выравнивание → work/prepared
uv run gs-tts train --device cpu --steps 5000 --save-every 500
uv run gs-tts export
uv run gs-tts speak --voice masha --text "На двери старинного замка висел ржавый замок."

# всё одной командой; шаги пропускаются по маркерам .done, обучение продолжается с last.pt:
uv run gs-tts all --text "Пробная фраза."
```

Другие голоса: `--speaker D` + `--init-voice M --voice dima`. Эмоции повторяемо:
`--emotion neutral --emotion calm`.

## Языковые пакеты и сопоставление текста

`uv sync --extra frontend` ставит фронтенд tiny-voca-ru (чистый Python + numpy, без torch):
нормализация, ударения (словарь + нейро-модель RUAccent), омографы, G2P с палатализацией,
озвончением и редукцией гласных. Поверх него работает языковой пакет `packs/main.json`:

```json
{
  "replace": [["\\bLLM\\b", "эл эл эм"]],
  "words": {"дожил": "дож+ил", "фавикон": "ф+авикон"}
}
```

```bash
uv run gs-tts pack                                        # валидация пакета
uv run gs-tts read --text "Дожил дед, gs-tts и LLM."      # отчёт: слово → чтение → IPA → пауза
uv run gs-tts read --file глава.txt --stress full --json work/read.json
uv run gs-tts speak --pack packs/main.json --text "..." --voice masha
```

- **Отчёт наложения**: каждое слово с ударениями и «ё», пословная IPA-транскрипция
  (ˈ — ударная гласная; межсловные ассимиляции не показаны) и рекомендованная пауза:
  `, ; :` ≈250–300 мс, `—` ≈350, `…` ≈400, `. ! ?` ≈550. Знаки препинания входят в
  инвентарь модели и звучат как паузы.
- **Сопоставление**: `replace` — regex до нормализации (бренды, латиница, аббревиатуры);
  `words` — точные чтения по границам слов, без учёта регистра, длинные ключи первыми.
  Аббревиатуры-инициалы пишите через **пробелы** («эл эл эм»): дефис превращает их в одно
  фонетическое слово с клитиками и ломает артикуляцию.
- **Валидация**: «+» только перед гласной, ключи без «+», regex без совпадений в пустой
  строке. Нечитаемый остаток (латиница без replace-правила) отклоняется с подсказкой.

## Rust-механизм

Горячие пути конвейера — в крейте `rust/gs-tts` (быстро и без libsndfile): очистка
параллелится по ядрам (rayon), декодер MP3/WAV/FLAC — symphonia. Python остаётся только
для обучения (torch) и текстового фронтенда tiny-voca-ru — оба вызываются как subprocess.

```bash
cargo test --manifest-path rust/gs-tts/Cargo.toml
cargo run --manifest-path rust/gs-tts/Cargo.toml -- clean \
  --metadata work/metadata.csv --audio-root data/dialogs --out work/clean
```

Дизайн механизма и измеримый протокол качества — [docs/mechanism.md](docs/mechanism.md).

## Сборка датасета из своих аудиокниг

`gs-tts build-dataset` превращает папку аудиокниг (.mp3/.m4b/.wav/.flac) в тренировочный
сет формата LJSpeech за один прогон: Silero VAD режет речь по паузам (2–12 с),
whisper.cpp (Metal на Apple Silicon) расшифровывает, фильтры темпа и галлюцинаций
отсеивают брак, на выходе `wavs/` + `metadata.csv` + `gs_metadata.csv`
(`audio,text,speaker` — сразу входит в `clean`/`prepare`). Продолжается с места
остановки по файлам; модели VAD и Whisper скачиваются при первом запуске. ffmpeg не нужен —
декодер symphonia.

```bash
caffeinate -i cargo run --release --manifest-path rust/gs-tts/Cargo.toml -- \
  build-dataset --input raw_books --out dataset_out --speaker myvoice
```

Начитка своих собственных записей — лицензионно чистый способ наращивать данные.

## Скорость на Mac и MPS

Замер 20 шагов с включённой тяжёлой фазой:

```bash
time caffeinate -i uv run gs-tts train --device cpu --steps 20 --save-every 100 --out work/speedtest
```

Умножьте `elapsed` между шагами 15 и 20 (в логе) на 1000. У Apple GPU одна операция
модели считает в float64 — MPS нужен патч переноса `_pulse_train_and_phase` в
`tiny_voca_ru/model.py` на CPU; после него попробуйте `--device mps`.

> [!WARNING]
> Mac на Intel не проверен и не поддерживается: сборки PyTorch в зафиксированных
> версиях — только Apple Silicon.

## Продолжение после обрыва

`gs-tts train` сам видит `work/run/last.pt` и переходит в режим resume — на любом
устройстве: начните на Mac, продолжите на арендованной NVIDIA-карте (перенос
`work/prepared`, `base/`, обратно `work/run/`). CUDA-индекс для чужой машины:

<details>
<summary>настройка uv для CUDA-колёс</summary>

```toml
[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cu126" }]
```

</details>

## Кредиты и лицензии

```bash
uv run gs-tts credits   # соберёт CREDITS.md из реестра — кладите рядом с моделью в приложении
```

Условия базовой модели — `base/LICENSE` и `base/NOTICE` после `gs-tts base`.

## Разработка

```bash
uv run ruff check --fix . && uv run ruff format .
uv run mypy src tests
pre-commit install
cargo test --manifest-path rust/gs-tts/Cargo.toml
```

CI (`.github/workflows/ci.yml`): ruff + mypy strict + pytest и rustfmt + clippy
(`-D warnings`) + cargo test на push/PR. `Dockerfile` — инференс на onnxruntime,
зависимости через `uv sync --frozen --no-dev`.

## Ограничения

- Полное скачивание `dialogs` ~5,6 ГБ; фильтр по голосу идёт после скачивания всего
  репозитория (shortcut: имена файлов не гарантированы — уточните раскладку и добавьте
  `allow_patterns`).
- `clean` не перекодирует и не ресемплирует: только брак-флаги и громкость; WEBM сначала
  через ffmpeg.
