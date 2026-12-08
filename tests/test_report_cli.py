import csv
import json

import numpy as np

from reliamed.cli import main
from reliamed.datasets import synthetic_overconfident_predictions
from reliamed.io import load_predictions_csv
from reliamed.report import build_report


def write_csv(path, y, p, names, label_as_name=False):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label"] + [f"prob_{n}" for n in names])
        for yi, row in zip(y, p):
            w.writerow([names[yi] if label_as_name else yi] + list(row))


def test_load_csv_integer_and_name_labels(tmp_path):
    y, p, names = synthetic_overconfident_predictions(n=50)
    for as_name in (False, True):
        path = tmp_path / f"p{as_name}.csv"
        write_csv(path, y, p, names, as_name)
        y2, p2, n2 = load_predictions_csv(path)
        np.testing.assert_array_equal(y, y2)
        np.testing.assert_allclose(p, p2)
        assert n2 == names


def test_build_report_contains_sections():
    y, p, names = synthetic_overconfident_predictions(n=800)
    doc, metrics = build_report(y, p, names)
    assert "<html" in doc and "Key findings" in doc and "Prediction sets" in doc
    assert metrics["temperature"] > 1
    assert metrics["eval_after"]["ece"] < metrics["eval_before"]["ece"]
    assert metrics["conformal"]["coverage"] > 0.85
    json.dumps(metrics)  # serialisable


def test_cli_audit_and_corrupt(tmp_path, capsys):
    y, p, names = synthetic_overconfident_predictions(n=300)
    path = tmp_path / "preds.csv"
    write_csv(path, y, p, names)
    out = tmp_path / "r.html"
    js = tmp_path / "m.json"
    assert main(["audit", str(path), "--out", str(out), "--json", str(js)]) == 0
    assert out.exists() and js.exists()
    assert "ECE" in capsys.readouterr().out

    from PIL import Image
    from reliamed.datasets import phantom
    img = tmp_path / "x.png"
    Image.fromarray(np.uint8(phantom(64) * 255)).save(img)
    assert main(["corrupt", str(img), "--out", str(tmp_path / "c"), "--names", "ghosting", "spike",
                 "--severities", "1", "5"]) == 0
    assert len(list((tmp_path / "c").glob("*.png"))) == 4


def test_cli_reports_bad_csv(tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    assert main(["audit", str(bad)]) == 2
    assert "error" in capsys.readouterr().err
