"""Оркестратор: чистые сборщики команд tiny-voca-ru + маркеры .done для `gs-tts all`."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

PREPARE = "tiny-voca-ru-prepare"
TRAIN = "tiny-voca-ru-train"
EXPORT = "tiny-voca-ru-export"
SPEAK = "tiny-voca-ru-speak"


def which(name: str, extra: str) -> str:
    """Путь к CLI tiny-voca-ru; без него — понятная подсказка вместо traceback."""
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"{name} не найден — установите: uv sync --extra {extra}")
    return found


def prepare_cmd(tool: str, metadata: Path, audio_root: Path, out: Path) -> list[str]:
    return [
        tool,
        "--metadata",
        str(metadata),
        "--audio-root",
        str(audio_root),
        "--output",
        str(out),
        "--stress",
        "full",
    ]


def train_cmd(
    tool: str,
    prepared: Path,
    base: Path,
    run: Path,
    steps: int,
    save_every: int,
    device: str,
    init_voice: str,
) -> list[str]:
    """Свежий запуск с init-from или продолжение с last.pt, если он уже есть."""
    common = [
        "--data-dir",
        str(prepared),
        "--output",
        str(run),
        "--steps",
        str(steps),
        "--save-every",
        str(save_every),
        "--device",
        device,
    ]
    last = run / "last.pt"
    if last.exists():
        return [tool, "--resume", str(last), *common]
    return [tool, "--init-from", str(base), "--init-voice", init_voice, *common]


def export_cmd(tool: str, run: Path, out: Path) -> list[str]:
    return [tool, "--checkpoint", str(run / "best"), "--output", str(out)]


def speak_cmd(tool: str, model: Path, voice: str, text: str, out: Path) -> list[str]:
    return [
        tool,
        "--model",
        str(model),
        "--backend",
        "onnx",
        "--voice",
        voice,
        "--stress",
        "full",
        "--text",
        text,
        "--output",
        str(out),
    ]


def run_cmd(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def is_done(step_dir: Path) -> bool:
    return (step_dir / ".done").exists()


def mark_done(step_dir: Path) -> None:
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / ".done").write_text("", encoding="utf-8")
