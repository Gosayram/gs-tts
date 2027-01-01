# CLAUDE.md / AGENTS.md

Источник истины — этот файл; `AGENTS.md` — симлинк на него (для агентов, читающих AGENTS.md).

Конвейер данных и дообучения русского TTS — обёртка над пакетом `tiny-voca-ru`
(CLI: `tiny-voca-ru-prepare/train/export/speak`).

## Команды

- `uv sync` — лёгкий venv; `uv run pytest`; `uv run ruff check --fix .`; `uv run ruff format .`; `uv run mypy src tests`
- Rust (`rust/gs-tts`): `cargo fmt --check`; `cargo clippy --all-targets -- -D warnings`; `cargo test` — CI runs all three
- Тяжёлое — extras: `uv sync --extra train` (torch-стек), `--extra onnx` (инференс).
- **Не импортируйте torch в `src/gs_tts/`**: чистый venv, тесты и CI не должны его требовать.
  Очистка живёт на numpy + soundfile, обучение вызывается через CLI-обёртки.

## Правила

- Лицензии — два режима: commercial (по умолчанию) запрещает NC/ND/unknown; personal
  (`--personal` в download, некоммерческое личное пользование) разрешает NC/ND (ruslan,
  golos), unknown запрещён и там. Изменение политики делайте вместе с тестом
  в `tests/test_registry.py`.
- Причины брака — стабильные английские ключи (`bad_duration`, `duration_out_of_range`,
  `empty_text`, `silent`, `clipping`, `unsupported_format` в Python, `decode_error` в Rust).
- Язык: код, комментарии, docstring и сообщения CLI — английский по умолчанию;
  README.md — английский, русский перевод в README.ru.md, держите их синхронно.
- Языки процессов: тяжёлая обработка данных — в Rust (`rust/gs-tts`); Python остаётся только
  для обучения и текстового фронтенда tiny-voca-ru, вызовы — subprocess с файловым/JSON-интерфейсом.
- Рабочий `metadata.csv`: колонки `audio,text,speaker`, UTF-8, разделитель запятая; пути аудио
  относительны переданного audio-root.
- Путь шагов: `work/metadata.csv` → `work/clean/` → `work/prepared` → `work/run` → `work/onnx`.
  Данные (`data/`, `work/`, `base/`, `test_results/`) в git не попадают.
- Новый датасет = одна запись `DatasetSpec` в `registry.DATASETS`, без новых веток в коде скачивания.
- Обёртки шагов (`run.train_cmd` и др.) — чистые функции: тестируем аргументы команд, не запуская обучение.
- Ресурсы личной машины: обучение/prepare — с лимитами (`OMP/MKL/NUMEXPR/RAYON_NUM_THREADS=4`,
  `nice -n 10`, `--batch-frames 4500`) — не забирайте все 12 ядер у пользователя.
  Замер времени делайте ровно в той же конфигурации, в которой пойдёт полный прогон.
- Обёртки шагов (`run.train_cmd` и др.) — чистые функции: тестируем аргументы команд, не запуская обучение.
- Языковые пакеты (`packs/*.json`): валидация в `pack.load_pack` («+» только перед гласной,
  ключи без «+»); слова пакета — точные чтения по границам слов до normalize; латиница и
  аббревиатуры — только через `replace`, иначе фронтенд отклоняет текст. Чтения аббревиатур —
  через пробелы («эл эл эм»): дефис = одно фонетическое слово с клитиками в G2P.
- `read`/`overlay` требует extra `frontend`; импорт tiny_voca_ru ленивый, тесты — `importorskip`.

## Коммиты

Сообщение — по правилам `~/.aicommit_prompt`: одна строка `[TYPE] - description;`
(TYPE: ADD, UPD, FIX, BUGFIX, FEATURE, REFACTOR, STYLE, LINT, RULE, CI, INIT, DOCS, TEST),
английский императив, до 130 символов, без тела и футера. README, lock-файлы и версии —
шум: в сабжект не попадают, пока есть содержательные изменения. Изменения коммитятся
кусками по смыслу, не всё сразу.
