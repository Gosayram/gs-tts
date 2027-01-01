"""CLI gs-tts: подкоманды конвейера от реестра до ONNX."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from . import clean as clean_mod
from . import download as dl_mod
from . import run as run_mod
from .registry import DATASETS, LicenseBlocked, credits_lines


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gs-tts",
        description="Реестр датасетов → лицензии → скачивание → очистка → ударения"
        " → обучение → ONNX",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="проверить лицензию, скачать датасет, отобрать фразы")
    d.add_argument("--dataset", choices=sorted(DATASETS), default="dialogs")
    d.add_argument("--speaker", action="append", help="код голоса из реестра (повторяемо)")
    d.add_argument("--emotion", action="append", help="эмоция в метаданных (повторяемо)")
    d.add_argument("--min-dur", type=float, default=1.0)
    d.add_argument("--max-dur", type=float, default=15.0)
    d.add_argument("--data", default="data")
    d.add_argument("--out", default="work/metadata.csv")
    d.set_defaults(func=cmd_download)

    b = sub.add_parser("base", help="скачать базовую модель и её LICENSE/NOTICE")
    b.add_argument("--out", default="base")
    b.set_defaults(func=cmd_base)

    c = sub.add_parser("clean", help="брак и громкость → work/clean/")
    c.add_argument("--metadata", default="work/metadata.csv")
    c.add_argument("--audio-root", default="data/dialogs")
    c.add_argument("--out", default="work/clean")
    c.set_defaults(func=cmd_clean)

    pr = sub.add_parser("prepare", help="ударения и выравнивание (tiny-voca-ru-prepare)")
    pr.add_argument("--metadata", default="work/clean/metadata.csv")
    pr.add_argument("--audio-root", default="work/clean")
    pr.add_argument("--out", default="work/prepared")
    pr.set_defaults(func=cmd_prepare)

    t = sub.add_parser("train", help="дообучение (tiny-voca-ru-train), продолжает с last.pt")
    t.add_argument("--prepared", default="work/prepared")
    t.add_argument("--base", default="base")
    t.add_argument("--out", default="work/run")
    t.add_argument("--steps", type=int, default=5000)
    t.add_argument("--save-every", type=int, default=500)
    t.add_argument("--device", default="cpu", help="cpu | mps (после патча) | cuda")
    t.add_argument("--init-voice", default="F")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("export", help="ONNX из лучшей контрольной точки")
    e.add_argument("--run", default="work/run")
    e.add_argument("--out", default="work/onnx")
    e.set_defaults(func=cmd_export)

    s = sub.add_parser("speak", help="озвучить текст ONNX-моделью")
    s.add_argument("--model", default="work/onnx")
    s.add_argument("--voice", default="masha")
    s.add_argument("--text", required=True)
    s.add_argument("--out", default="test.wav")
    s.set_defaults(func=cmd_speak)

    cr = sub.add_parser("credits", help="собрать CREDITS.md из реестра")
    cr.add_argument("--only", help="ключи через запятую, по умолчанию все")
    cr.add_argument("--out", default="CREDITS.md")
    cr.set_defaults(func=cmd_credits)

    a = sub.add_parser("all", help="весь конвейер; готовые шаги пропускаются по маркерам .done")
    a.add_argument("--dataset", choices=sorted(DATASETS), default="dialogs")
    a.add_argument("--speaker", action="append")
    a.add_argument("--emotion", action="append")
    a.add_argument("--steps", type=int, default=5000)
    a.add_argument("--save-every", type=int, default=500)
    a.add_argument("--device", default="cpu")
    a.add_argument("--init-voice", default="F")
    a.add_argument("--voice", default="masha")
    a.add_argument("--text", help="озвучка в конце; без текста шаг пропускается")
    a.add_argument("--work", default="work")
    a.add_argument("--data", default="data")
    a.set_defaults(func=cmd_all)
    return p


def run_download(
    dataset: str,
    speakers: set[str],
    emotions: set[str],
    data: str,
    out: str,
    min_dur: float = 1.0,
    max_dur: float = 15.0,
) -> None:
    summary = dl_mod.download_dataset(
        dataset, speakers, emotions, Path(data), Path(out), min_dur, max_dur
    )
    print(summary)


def run_prepare(metadata: str, audio_root: str, out: str) -> None:
    tool = run_mod.which(run_mod.PREPARE, "train")
    cmd = run_mod.prepare_cmd(tool, Path(metadata), Path(audio_root), Path(out))
    run_mod.run_cmd(cmd)


def run_train(
    prepared: str, base: str, out: str, steps: int, save_every: int, device: str, init_voice: str
) -> None:
    cmd = run_mod.train_cmd(
        run_mod.which(run_mod.TRAIN, "train"),
        Path(prepared),
        Path(base),
        Path(out),
        steps,
        save_every,
        device,
        init_voice,
    )
    run_mod.run_cmd(cmd)


def run_export(run_dir: str, out: str) -> None:
    cmd = run_mod.export_cmd(run_mod.which(run_mod.EXPORT, "onnx"), Path(run_dir), Path(out))
    run_mod.run_cmd(cmd)


def run_speak(model: str, voice: str, text: str, out: str) -> None:
    tool = run_mod.which(run_mod.SPEAK, "onnx")
    cmd = run_mod.speak_cmd(tool, Path(model), voice, text, Path(out))
    run_mod.run_cmd(cmd)


def cmd_download(args: argparse.Namespace) -> None:
    speakers = set(args.speaker) if args.speaker else {"M"}
    emotions = set(args.emotion) if args.emotion else {"neutral"}
    run_download(args.dataset, speakers, emotions, args.data, args.out, args.min_dur, args.max_dur)


def cmd_base(args: argparse.Namespace) -> None:
    print(dl_mod.fetch_base(Path(args.out)))


def cmd_clean(args: argparse.Namespace) -> None:
    print(clean_mod.clean_metadata(Path(args.metadata), Path(args.audio_root), Path(args.out)))


def cmd_prepare(args: argparse.Namespace) -> None:
    run_prepare(args.metadata, args.audio_root, args.out)


def cmd_train(args: argparse.Namespace) -> None:
    run_train(
        args.prepared,
        args.base,
        args.out,
        args.steps,
        args.save_every,
        args.device,
        args.init_voice,
    )


def cmd_export(args: argparse.Namespace) -> None:
    run_export(args.run, args.out)


def cmd_speak(args: argparse.Namespace) -> None:
    run_speak(args.model, args.voice, args.text, args.out)


def cmd_credits(args: argparse.Namespace) -> None:
    keys = [k.strip() for k in args.only.split(",")] if args.only else list(DATASETS)
    missing = [k for k in keys if k not in DATASETS]
    if missing:
        raise RuntimeError(f"нет в реестре: {', '.join(missing)}")
    Path(args.out).write_text("\n".join(credits_lines(keys)) + "\n", encoding="utf-8")
    print(f"{args.out}: {len(keys)} источников")


def cmd_all(args: argparse.Namespace) -> None:
    work = Path(args.work)
    data = Path(args.data)
    speakers = set(args.speaker) if args.speaker else {"M"}
    emotions = set(args.emotion) if args.emotion else {"neutral"}

    def download() -> None:
        run_download(args.dataset, speakers, emotions, args.data, str(work / "metadata.csv"))

    def base() -> None:
        print(dl_mod.fetch_base(Path("base")))

    def clean() -> None:
        cmd_clean(
            argparse.Namespace(
                metadata=str(work / "metadata.csv"),
                audio_root=str(data / args.dataset),
                out=str(work / "clean"),
            )
        )

    def prepare() -> None:
        run_prepare(str(work / "clean/metadata.csv"), str(work / "clean"), str(work / "prepared"))

    def train() -> None:
        run_train(
            str(work / "prepared"),
            "base",
            str(work / "run"),
            args.steps,
            args.save_every,
            args.device,
            args.init_voice,
        )

    def export() -> None:
        run_export(str(work / "run"), str(work / "onnx"))

    def speak() -> None:
        if args.text:
            run_speak(str(work / "onnx"), args.voice, args.text, "test.wav")
        else:
            print("speak: пропущен (--text не задан)")

    marks = work / ".steps"
    steps: list[tuple[str, Path, Callable[[], None]]] = [
        ("download", marks / "download", download),
        ("base", marks / "base", base),
        ("clean", marks / "clean", clean),
        ("prepare", marks / "prepare", prepare),
        ("train", marks / "train", train),
        ("export", marks / "export", export),
        ("speak", marks / "speak", speak),
    ]
    for name, marker_dir, fn in steps:
        if run_mod.is_done(marker_dir):
            print(f"{name}: готово — пропуск")
            continue
        print(f"{name}: ...")
        fn()
        run_mod.mark_done(marker_dir)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], None] | None = getattr(args, "func", None)
    if handler is None:
        parser.print_help()
        return 2
    try:
        handler(args)
    except (LicenseBlocked, RuntimeError, OSError, subprocess.CalledProcessError) as e:
        print(f"ошибка: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
