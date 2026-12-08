"""Command-line interface: ``reliamed audit | corrupt | demo``."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from . import __version__
from .corruptions import CORRUPTIONS, DESCRIPTIONS, corrupt


def _cmd_audit(args) -> int:
    from .io import load_predictions_csv
    from .report import build_report

    y, probs, names = load_predictions_csv(args.csv, args.label_col)
    doc, metrics = build_report(y, probs, names, title=args.title, alpha=args.alpha, source=Path(args.csv).name)
    out = Path(args.out)
    out.write_text(doc, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    o = metrics["overall"]
    print(f"{metrics['n_samples']} cases | accuracy {o['accuracy']:.3f} | ECE {o['ece']:.4f} | "
          f"Brier {o['brier']:.4f} | AURC {o['aurc']:.4f}")
    if "temperature" in metrics:
        print(f"temperature scaling T={metrics['temperature']:.3f}: held-out ECE "
              f"{metrics['eval_before']['ece']:.4f} -> {metrics['eval_after']['ece']:.4f}")
    print(f"report written to {out.resolve()}")
    return 0


def _load_image(path) -> np.ndarray:
    img = Image.open(path)
    img = img.convert("L") if img.mode not in ("RGB", "RGBA") else img.convert("RGB")
    return np.asarray(img, dtype=float) / 255.0


def _cmd_corrupt(args) -> int:
    x = _load_image(args.image)
    names = args.names or list(CORRUPTIONS)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    count = 0
    for name in names:
        for s in args.severities:
            y = corrupt(x, name, s, args.seed)
            Image.fromarray(np.uint8(np.round(y * 255))).save(out / f"{stem}_{name}_s{s}.png")
            count += 1
    if args.grid:
        from .plots import corruption_grid
        fig = corruption_grid(x, names, severities=tuple(args.severities), seed=args.seed)
        fig.savefig(out / f"{stem}_grid.png", bbox_inches="tight")
    print(f"wrote {count} corrupted images to {out.resolve()}")
    return 0


def _cmd_list(_args) -> int:
    width = max(map(len, CORRUPTIONS))
    for name in CORRUPTIONS:
        print(f"{name:<{width}}  {DESCRIPTIONS[name]}")
    return 0


def _cmd_demo(args) -> int:
    from .datasets import phantom, synthetic_overconfident_predictions

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    y, p, names = synthetic_overconfident_predictions()
    csv_path = out / "demo_predictions.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label"] + [f"prob_{n}" for n in names])
        for yi, row in zip(y, p):
            w.writerow([int(yi)] + [f"{v:.6f}" for v in row])
    Image.fromarray(np.uint8(phantom() * 255)).save(out / "phantom.png")
    print(f"demo files written to {out.resolve()}")
    args.csv, args.label_col, args.out, args.json = str(csv_path), None, str(out / "demo_report.html"), None
    args.title, args.alpha = "Demo: over-confident brain-MRI classifier (synthetic)", 0.1
    return _cmd_audit(args)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="reliamed", description="Reliability auditing for medical AI.")
    parser.add_argument("--version", action="version", version=f"reliamed {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    a = sub.add_parser("audit", help="Calibration, selective-prediction and conformal report from a predictions CSV")
    a.add_argument("csv", help="CSV with a label column and prob_<class> columns")
    a.add_argument("--label-col", default=None)
    a.add_argument("--alpha", type=float, default=0.1, help="conformal miscoverage (0.1 = 90%% coverage)")
    a.add_argument("--title", default="Model reliability report")
    a.add_argument("--out", default="reliability_report.html")
    a.add_argument("--json", default=None, help="also save metrics as JSON")
    a.set_defaults(func=_cmd_audit)

    c = sub.add_parser("corrupt", help="Write corrupted copies of an image for robustness testing")
    c.add_argument("image")
    c.add_argument("--out", default="corrupted")
    c.add_argument("--names", nargs="*", choices=list(CORRUPTIONS), default=None)
    c.add_argument("--severities", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--grid", action="store_true", help="also save an overview grid")
    c.set_defaults(func=_cmd_corrupt)

    sub.add_parser("list", help="List available corruptions").set_defaults(func=_cmd_list)

    d = sub.add_parser("demo", help="Generate demo data and an example report")
    d.add_argument("--out", default="reliamed_demo")
    d.set_defaults(func=_cmd_demo)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
