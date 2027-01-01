"""CLI gs-tts: pipeline subcommands from registry to ONNX."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from . import clean as clean_mod
from . import download as dl_mod
from . import run as run_mod
from .pack import apply_pack, load_pack
from .registry import DATASETS, LicenseBlocked, credits_lines


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gs-tts",
        description="Dataset registry → licenses → download → cleaning → stress marks"
        " → training → ONNX",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="check the license, download the dataset, select phrases")
    d.add_argument("--dataset", choices=sorted(DATASETS), default="dialogs")
    d.add_argument("--speaker", action="append", help="voice code from the registry (repeatable)")
    d.add_argument("--emotion", action="append", help="emotion in the metadata (repeatable)")
    d.add_argument(
        "--personal",
        action="store_true",
        help="personal non-commercial mode: NC licenses (ruslan, golos…) are allowed",
    )
    d.add_argument("--min-dur", type=float, default=1.0)
    d.add_argument("--max-dur", type=float, default=15.0)
    d.add_argument("--data", default="data")
    d.add_argument("--out", default="work/metadata.csv")
    d.set_defaults(func=cmd_download)

    b = sub.add_parser("base", help="download the base model and its LICENSE/NOTICE")
    b.add_argument("--out", default="base")
    b.set_defaults(func=cmd_base)

    c = sub.add_parser("clean", help="defects and loudness → work/clean/")
    c.add_argument("--metadata", default="work/metadata.csv")
    c.add_argument("--audio-root", default="data/dialogs")
    c.add_argument("--out", default="work/clean")
    c.set_defaults(func=cmd_clean)

    pr = sub.add_parser("prepare", help="stress marks and alignment (tiny-voca-ru-prepare)")
    pr.add_argument("--metadata", default="work/clean/metadata.csv")
    pr.add_argument("--audio-root", default="work/clean")
    pr.add_argument("--out", default="work/prepared")
    pr.set_defaults(func=cmd_prepare)

    t = sub.add_parser("train", help="fine-tuning (tiny-voca-ru-train), resumes from last.pt")
    t.add_argument("--prepared", default="work/prepared")
    t.add_argument("--base", default="base")
    t.add_argument("--out", default="work/run")
    t.add_argument("--steps", type=int, default=5000)
    t.add_argument("--save-every", type=int, default=500)
    t.add_argument("--device", default="cpu", help="cpu | mps (after the patch) | cuda")
    t.add_argument("--init-voice", default="F")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("export", help="ONNX from the best checkpoint")
    e.add_argument("--run", default="work/run")
    e.add_argument("--out", default="work/onnx")
    e.set_defaults(func=cmd_export)

    s = sub.add_parser("speak", help="read text aloud with the ONNX model")
    s.add_argument("--model", default="work/onnx")
    s.add_argument("--voice", default="masha")
    s.add_argument("--text", required=True)
    s.add_argument(
        "--pack", default=None, help="language pack: replacements and readings before speech"
    )
    s.add_argument("--out", default="test.wav")
    s.set_defaults(func=cmd_speak)

    r = sub.add_parser(
        "read", help="match against the language pack: words → stress → IPA → pauses"
    )
    grp = r.add_mutually_exclusive_group(required=True)
    grp.add_argument("--text")
    grp.add_argument("--file")
    r.add_argument("--pack", default=None, help="packs/main.json by default, if it exists")
    r.add_argument("--stress", choices=("lite", "full", "none"), default="lite")
    r.add_argument("--json", dest="json_out", default=None, help="save the report as JSON")
    r.set_defaults(func=cmd_read)

    pk = sub.add_parser("pack", help="validate a language pack")
    pk.add_argument("--pack", default="packs/main.json")
    pk.set_defaults(func=cmd_pack)

    cr = sub.add_parser("credits", help="build CREDITS.md from the registry")
    cr.add_argument("--only", help="comma-separated keys, all by default")
    cr.add_argument("--out", default="CREDITS.md")
    cr.set_defaults(func=cmd_credits)

    a = sub.add_parser(
        "all", help="the whole pipeline; finished steps are skipped by .done markers"
    )
    a.add_argument("--dataset", choices=sorted(DATASETS), default="dialogs")
    a.add_argument("--speaker", action="append")
    a.add_argument("--emotion", action="append")
    a.add_argument("--steps", type=int, default=5000)
    a.add_argument("--save-every", type=int, default=500)
    a.add_argument("--device", default="cpu")
    a.add_argument("--init-voice", default="F")
    a.add_argument("--voice", default="masha")
    a.add_argument("--text", help="speech at the end; the step is skipped without text")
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
    commercial: bool = True,
) -> None:
    summary = dl_mod.download_dataset(
        dataset, speakers, emotions, Path(data), Path(out), min_dur, max_dur, commercial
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
    if args.personal:
        print("personal mode: NC licenses allowed — keep the model private")
    run_download(
        args.dataset,
        speakers,
        emotions,
        args.data,
        args.out,
        args.min_dur,
        args.max_dur,
        commercial=not args.personal,
    )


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
    text = args.text
    if args.pack:
        text, _ = apply_pack(text, load_pack(Path(args.pack)))
    run_speak(args.model, args.voice, text, args.out)


def _resolve_pack(path: str | None) -> str | None:
    """An explicit path must exist; without one — packs/main.json if present."""
    if path:
        if not Path(path).exists():
            raise RuntimeError(f"language pack not found: {path}")
        return path
    default = "packs/main.json"
    return default if Path(default).exists() else None


def cmd_read(args: argparse.Namespace) -> None:
    from .read import overlay, report, rows_json

    text = args.text or Path(args.file).read_text(encoding="utf-8")
    rows = overlay(text, _resolve_pack(args.pack), args.stress)
    if args.json_out:
        Path(args.json_out).write_text(rows_json(rows), encoding="utf-8")
        print(f"{args.json_out}: {len(rows)} rows")
    print(report(rows))


def cmd_pack(args: argparse.Namespace) -> None:
    pack = load_pack(Path(args.pack))
    print(f"{args.pack}: ok — replace: {len(pack.replace)}, words: {len(pack.words)}")


def cmd_credits(args: argparse.Namespace) -> None:
    keys = [k.strip() for k in args.only.split(",")] if args.only else list(DATASETS)
    missing = [k for k in keys if k not in DATASETS]
    if missing:
        raise RuntimeError(f"not in the registry: {', '.join(missing)}")
    Path(args.out).write_text("\n".join(credits_lines(keys)) + "\n", encoding="utf-8")
    print(f"{args.out}: {len(keys)} sources")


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
            print("speak: skipped (--text not set)")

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
            print(f"{name}: done — skipping")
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
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
