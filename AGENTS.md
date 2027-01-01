# AGENTS.md

Конвейер данных и дообучения русского TTS — обёртка над пакетом `tiny-voca-ru`
(CLI: `tiny-voca-ru-prepare/train/export/speak`).

## Команды

- `uv sync` — лёгкий venv; `uv run pytest`; `uv run ruff check --fix .`; `uv run ruff format .`; `uv run mypy src tests`
- Тяжёлое — extras: `uv sync --extra train` (torch-стек), `--extra onnx` (инференс).
- **Не импортируйте torch в `src/gs_tts/`**: чистый venv, тесты и CI не должны его требовать.
  Очистка живёт на numpy + soundfile, обучение вызывается через CLI-обёртки.

## Правила

- Лицензии fail-closed: NC/ND/unknown → отказ в `registry.ensure_allowed`. Изменение политики
  политики делайте вместе с тестом в `tests/test_registry.py`.
- Причины брака — стабильные английские ключи (`bad_duration`, `duration_out_of_range`,
  `empty_text`, `silent`, `clipping`, `unsupported_format`); сообщения пользователю — по-русски.
- Рабочий `metadata.csv`: колонки `audio,text,speaker`, UTF-8, разделитель запятая; пути аудио
  относительны переданного audio-root.
- Путь шагов: `work/metadata.csv` → `work/clean/` → `work/prepared` → `work/run` → `work/onnx`.
  Данные (`data/`, `work/`, `base/`) в git не попадают.
- Новый датасет = одна запись `DatasetSpec` в `registry.DATASETS`, без новых веток в коде скачивания.
- Обёртки шагов (`run.train_cmd` и др.) — чистые функции: тестируем аргументы команд, не запуская обучение.
