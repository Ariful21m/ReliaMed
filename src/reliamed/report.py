"""Self-contained HTML reliability report."""
from __future__ import annotations

import base64
import html
import io
import json
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np

from . import __version__
from .audit import METRIC_INFO, audit_predictions
from .plots import confidence_histogram, reliability_diagram, risk_coverage_plot


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _verdicts(r: dict) -> list[tuple[str, str]]:
    """Plain-language findings with a severity tag ('ok', 'warn', 'bad')."""
    o = r["overall"]
    out = []
    if o["ece"] < 0.03:
        out.append(("ok", f"Well calibrated: confidence matches accuracy to within {o['ece']:.1%} on average."))
    elif o["ece"] < 0.08:
        out.append(("warn", f"Moderately miscalibrated (ECE {o['ece']:.3f}). Recalibrate before clinical use."))
    else:
        out.append(("bad", f"Poorly calibrated (ECE {o['ece']:.3f}). Its probabilities should not be shown to clinicians as-is."))
    if r["n_samples"] < 500:
        out.append(("warn", f"Only {r['n_samples']} cases: calibration estimates are noisy at this size "
                            "(even a perfectly calibrated model typically shows ECE of 0.02-0.05). Use 500+ cases if possible."))
    conf = r["probs"].max(axis=1).mean()
    if conf - o["accuracy"] > 0.03:
        out.append(("warn", f"Over-confident: mean confidence {conf:.1%} vs accuracy {o['accuracy']:.1%}."))
    elif o["accuracy"] - conf > 0.03:
        out.append(("warn", f"Under-confident: mean confidence {conf:.1%} vs accuracy {o['accuracy']:.1%}."))
    if "temperature" in r:
        b, a = r["eval_before"]["ece"], r["eval_after"]["ece"]
        verb = "reduces" if a < b else "does not reduce"
        out.append(("ok" if a < b else "warn",
                    f"Temperature scaling (T = {r['temperature']:.2f}) {verb} held-out ECE from {b:.3f} to {a:.3f} "
                    "without changing accuracy."))
    if "conformal" in r:
        c = r["conformal"]
        tag = "ok" if c["coverage"] >= c["target_coverage"] - 0.02 else "warn"
        out.append((tag, f"Conformal prediction sets cover the true label in {c['coverage']:.1%} of held-out cases "
                         f"(target {c['target_coverage']:.0%}) with {c['avg_set_size']:.2f} labels per case on average; "
                         f"{c['singleton_rate']:.0%} of cases get a single, confident label."))
        worst = int(np.nanargmin(c["per_class_coverage"]))
        if c["per_class_coverage"][worst] < c["target_coverage"] - 0.05:
            out.append(("warn", f"Coverage is lowest for '{r['class_names'][worst]}' "
                                f"({c['per_class_coverage'][worst]:.1%}); consider class-conditional conformal prediction."))
    out.append(("ok" if o["acc_at_80"] - o["accuracy"] > 0.02 else "warn",
                f"Deferring the 20% least-confident cases raises accuracy from {o['accuracy']:.1%} to {o['acc_at_80']:.1%}."))
    return out


def build_report(y_true, probs, class_names=None, title: str = "Model reliability report",
                 alpha: float = 0.1, source: str = "") -> tuple[str, dict]:
    """Return ``(html, metrics)`` for a set of predictions."""
    r = audit_predictions(y_true, probs, alpha=alpha, class_names=class_names)
    figs = {
        "rel": _png(reliability_diagram(r["y"], r["probs"], title="All cases")),
        "hist": _png(confidence_histogram(r["y"], r["probs"])),
        "rc": _png(risk_coverage_plot(r["y"], r["probs"])),
    }
    if "temperature" in r:
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.0), dpi=130)
        reliability_diagram(r["y_eval"], r["probs_eval"], title="Held-out, before", ax=axes[0])
        reliability_diagram(r["y_eval"], r["probs_eval_scaled"], title=f"Held-out, after T = {r['temperature']:.2f}", ax=axes[1])
        fig.tight_layout()
        figs["ts"] = _png(fig)

    def row(key):
        label, better, info = METRIC_INFO[key]
        cells = [f"<td>{html.escape(label)}<div class='info'>{html.escape(info)}</div></td>",
                 f"<td class='num'>{r['overall'][key]:.4f}</td>"]
        if "eval_before" in r:
            b, a = r["eval_before"][key], r["eval_after"][key]
            improved = (a < b) if better == "lower" else (a > b)
            cls = "good" if improved and abs(a - b) > 1e-4 else ""
            cells += [f"<td class='num'>{b:.4f}</td>", f"<td class='num {cls}'>{a:.4f}</td>"]
        return "<tr>" + "".join(cells) + "</tr>"

    verdicts = "".join(f"<li class='{t}'>{html.escape(msg)}</li>" for t, msg in _verdicts(r))
    has_eval = "eval_before" in r
    head = "<tr><th>Metric</th><th>All cases</th>" + (
        "<th>Held-out before</th><th>Held-out after scaling</th>" if has_eval else "") + "</tr>"
    classes = ", ".join(f"{html.escape(n)} ({c})" for n, c in zip(r["class_names"], r["class_counts"]))
    conformal = ""
    if "conformal" in r:
        c = r["conformal"]
        per = "".join(f"<tr><td>{html.escape(n)}</td><td class='num'>{v:.1%}</td></tr>"
                      for n, v in zip(r["class_names"], c["per_class_coverage"]))
        sizes = ", ".join(f"{i + 1} label{'s' if i else ''}: {v}" for i, v in enumerate(c["set_size_counts"]) if v)
        conformal = f"""
<section><h2>Prediction sets with a coverage guarantee</h2>
<p>Split conformal prediction ({c['method'].upper()}) returns a set of labels that contains the true label at least
{c['target_coverage']:.0%} of the time. Set sizes on held-out cases: {html.escape(sizes)}.</p>
<table class='small'><tr><th>Class</th><th>Coverage</th></tr>{per}</table></section>"""
    ts_fig = f"<figure><img src='data:image/png;base64,{figs['ts']}' alt='Reliability before and after temperature scaling'></figure>" if "ts" in figs else ""
    when = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>
<style>
body{{font:15px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:#1f2933;max-width:1000px;margin:0 auto;padding:28px 18px;background:#fff}}
h1{{font-size:28px;margin:0 0 4px}} h2{{font-size:19px;margin:28px 0 10px;border-bottom:1px solid #e4e7eb;padding-bottom:6px}}
.meta{{color:#616e7c;font-size:13px}} ul.v{{list-style:none;padding:0}} ul.v li{{padding:9px 12px;border-radius:8px;margin:6px 0;border-left:4px solid}}
li.ok{{background:#eef7f0;border-color:#2f9e5b}} li.warn{{background:#fff6e5;border-color:#d99a00}} li.bad{{background:#fdecee;border-color:#d1495b}}
table{{border-collapse:collapse;width:100%}} th,td{{text-align:left;padding:8px;border-bottom:1px solid #e4e7eb;vertical-align:top}}
th{{background:#f5f7fa;font-size:13px}} td.num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}} td.good{{color:#2f7d4f;font-weight:600}}
.info{{color:#7b8794;font-size:12px}} table.small{{width:auto}} .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}}
img{{max-width:100%;height:auto}} figure{{margin:0}} .scroll{{overflow-x:auto}} footer{{margin-top:32px;color:#7b8794;font-size:12px}}
</style></head><body>
<h1>{html.escape(title)}</h1>
<div class="meta">{r['n_samples']} cases · {r['n_classes']} classes: {classes} · generated {when} by ReliaMed {__version__}{(' · source: ' + html.escape(source)) if source else ''}</div>
<section><h2>Key findings</h2><ul class="v">{verdicts}</ul></section>
<section><h2>Calibration</h2><div class="grid">
<figure><img src="data:image/png;base64,{figs['rel']}" alt="Reliability diagram"></figure>
<figure><img src="data:image/png;base64,{figs['hist']}" alt="Confidence histogram"></figure></div></section>
<section><h2>Metrics</h2><p class="meta">Held-out columns: temperature scaling is fitted on a stratified random half and evaluated on the other half.</p>
<div class="scroll"><table>{head}{''.join(row(k) for k in METRIC_INFO)}</table></div>{ts_fig}</section>
<section><h2>Selective prediction</h2><figure><img src="data:image/png;base64,{figs['rc']}" alt="Risk coverage curve"></figure></section>
{conformal}
<footer>Generated with ReliaMed, an open-source reliability toolkit for medical AI. Metrics follow Guo et al. (2017),
Nixon et al. (2019), Geifman &amp; El-Yaniv (2017) and Angelopoulos &amp; Bates (2021).</footer>
</body></html>"""
    metrics = {k: v for k, v in r.items() if k not in ("y", "probs", "probs_eval", "probs_eval_scaled", "y_eval")}
    return doc, json.loads(json.dumps(metrics, default=float))
