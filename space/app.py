"""ReliaMed interactive demo (Hugging Face Space).

Audit any classifier's predictions for calibration and uncertainty, and stress-test
medical images with realistic scanner corruptions, all without uploading a model.
"""
from __future__ import annotations

import tempfile

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reliamed import __version__, corrupt, map_stability, segmentation_metrics
from reliamed.attribution import normalize_map
from reliamed.audit import METRIC_INFO
from reliamed.corruptions import CORRUPTIONS, DESCRIPTIONS
from reliamed.datasets import phantom, phantom_lesion_mask, synthetic_overconfident_predictions
from reliamed.io import load_predictions_csv
from reliamed.plots import confidence_histogram, corruption_grid, reliability_diagram, risk_coverage_plot
from reliamed.report import _verdicts, build_report

DEMO_IMAGE = phantom(256)
NAMES = list(CORRUPTIONS)


def _gray(img) -> np.ndarray:
    """Gradio image (uint8, maybe RGB/RGBA) -> float grayscale in [0, 1]."""
    if img is None:
        return DEMO_IMAGE
    x = np.asarray(img, dtype=float)
    if x.max() > 1.0:
        x = x / 255.0
    if x.ndim == 3:
        x = x[..., :3].mean(axis=-1)
    return np.clip(x, 0, 1)


# ------------------------------------------------------------------ audit tab
def run_audit(file, use_demo, alpha):
    if use_demo or file is None:
        y, p, names = synthetic_overconfident_predictions()
        title, source = "Demo: over-confident brain-MRI classifier (synthetic)", "built-in demo data"
    else:
        y, p, names = load_predictions_csv(file)
        title, source = "Model reliability report", "uploaded CSV"
    doc, m = build_report(y, p, names, title=title, alpha=alpha, source=source)

    from reliamed.audit import audit_predictions
    r = audit_predictions(y, p, alpha=alpha, class_names=names)
    findings = "\n".join(f"- {'✅' if t == 'ok' else '⚠️' if t == 'warn' else '❌'} {msg}" for t, msg in _verdicts(r))

    rows = []
    for key, (label, better, info) in METRIC_INFO.items():
        row = {"Metric": label, "All cases": round(m["overall"][key], 4)}
        if "eval_before" in m:
            row["Held-out before"] = round(m["eval_before"][key], 4)
            row["After temperature scaling"] = round(m["eval_after"][key], 4)
        row["Better"] = better
        rows.append(row)
    table = pd.DataFrame(rows)

    rel = reliability_diagram(y, p, title="All cases")
    hist = confidence_histogram(y, p)
    rc = risk_coverage_plot(y, p)
    path = tempfile.NamedTemporaryFile(delete=False, suffix=".html", prefix="reliamed_report_").name
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)
    header = f"**{m['n_samples']} cases · {m['n_classes']} classes ({', '.join(names)})**"
    return header + "\n\n" + findings, rel, hist, rc, table, path


# ------------------------------------------------------------------ corruption tab
def run_corruption(img, name, severity, seed):
    x = _gray(img)
    out = corrupt(x, name, int(severity), int(seed))
    mse = float(np.mean((out - x) ** 2))
    psnr = 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")
    info = f"**{name.replace('_', ' ')}**: {DESCRIPTIONS[name]}  \nSeverity {int(severity)} · PSNR vs clean {psnr:.1f} dB"
    return (out * 255).astype(np.uint8), info


def run_grid(img, names, seed):
    x = _gray(img)
    names = names or ["rician_noise", "bias_field", "ghosting", "low_resolution"]
    fig = corruption_grid(x, names, severities=(1, 3, 5), seed=int(seed))
    return fig


# ------------------------------------------------------------------ segmentation tab
from scipy import ndimage  # noqa: E402

BRAIN_ROI = ndimage.binary_erosion(ndimage.binary_fill_holes(DEMO_IMAGE > 0.5), iterations=10)
LESION = phantom_lesion_mask(256)
LESION_IMAGE = DEMO_IMAGE.copy()
LESION_IMAGE[LESION] = 0.55  # a moderately bright synthetic lesion


def _threshold_segmenter(x):
    """A deliberately simple 'model': fixed intensity threshold inside a brain mask."""
    return (ndimage.gaussian_filter(x, 0.6) > 0.42) & BRAIN_ROI


def run_segmentation_demo(name, seed):
    rows, overlays = [], {}
    for s in (0, 1, 2, 3, 4, 5):
        xc = LESION_IMAGE if s == 0 else corrupt(LESION_IMAGE, name, s, int(seed))
        pred = _threshold_segmenter(xc)
        r = segmentation_metrics(pred.astype(int), LESION.astype(int), labels=[1])[1]
        rows.append({"Severity": s, "Dice": round(r["dice"], 3),
                     "HD95 (px)": "no lesion found" if np.isinf(r["hd95"]) else round(r["hd95"], 1),
                     "_hd": r["hd95"]})
        if s in (0, 5):
            overlays[s] = (xc, pred)
    df = pd.DataFrame(rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.1), dpi=120)
    a1.plot(df["Severity"], df["Dice"], marker="o", color="#2f6fb0")
    a1.set_ylim(0, 1.02)
    a1.set_ylabel("Dice (higher is better)")
    hd = df["_hd"].replace(np.inf, np.nan)
    a2.plot(df["Severity"], hd, marker="o", color="#d1495b")
    a2.set_ylabel("HD95 in px (lower is better)")
    for a in (a1, a2):
        a.set_xlabel("Severity (0 = clean)")
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Lesion segmentation under {name.replace('_', ' ')}", fontsize=10)
    fig.tight_layout()
    ov_fig, axes = plt.subplots(1, 2, figsize=(6, 3.1), dpi=110)
    for a, s in zip(axes, (0, 5)):
        xc, pred = overlays[s]
        a.imshow(xc, cmap="gray", vmin=0, vmax=1)
        a.contour(LESION, levels=[0.5], colors="#2f9e5b", linewidths=1.4)
        if pred.any():
            a.contour(pred, levels=[0.5], colors="#d1495b", linewidths=0.8)
        a.set_title("clean" if s == 0 else "severity 5", fontsize=9)
        a.axis("off")
    ov_fig.suptitle("green = true lesion, red = prediction", fontsize=8)
    ov_fig.tight_layout()
    return fig, ov_fig, df.drop(columns="_hd")


def run_mask_metrics(gt_img, pred_img, spacing):
    if gt_img is None or pred_img is None:
        return "Upload both masks (white = lesion, black = background)."
    gt = _gray(gt_img) > 0.5
    pred = _gray(pred_img) > 0.5
    if gt.shape != pred.shape:
        return f"Masks must be the same size (got {gt.shape} and {pred.shape})."
    m = segmentation_metrics(pred.astype(int), gt.astype(int), labels=[1], spacing=(spacing, spacing))[1]
    return f"**Dice** {m['dice']:.4f} · **IoU** {m['iou']:.4f} · **HD95** {m['hd95']:.2f} (pixel spacing {spacing})"


# ------------------------------------------------------------------ saliency tab
def _grad_saliency(x):
    gy, gx = np.gradient(x)
    return np.hypot(gx, gy)


def run_saliency(map_a, map_b, use_demo, name, severity):
    if use_demo or map_a is None or map_b is None:
        a = _grad_saliency(DEMO_IMAGE)
        b = _grad_saliency(corrupt(DEMO_IMAGE, name, int(severity), 0))
        note = (f"Demo: edge-based saliency of the clean phantom vs the phantom with "
                f"{name.replace('_', ' ')} at severity {int(severity)}.")
    else:
        a, b = _gray(map_a), _gray(map_b)
        if a.shape != b.shape:
            return None, f"Maps must be the same size (got {a.shape} and {b.shape})."
        note = "Uploaded maps."
    m = map_stability(a, b, k=0.1)
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9), dpi=110)
    for ax, im, t in zip(axes, (normalize_map(a), normalize_map(b), np.abs(normalize_map(a) - normalize_map(b))),
                         ("Reference map", "Perturbed map", "Absolute difference")):
        ax.imshow(im, cmap="magma", vmin=0, vmax=1)
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    text = (f"{note}\n\n| Score | Value | Meaning |\n|---|---|---|\n"
            f"| Spearman rank correlation | {m['spearman']:.3f} | 1 = identical importance ranking |\n"
            f"| Top-10% IoU | {m['top10_iou']:.3f} | overlap of the most important pixels |\n"
            f"| SSIM | {m['ssim']:.3f} | structural similarity of the two maps |")
    return fig, text


# ------------------------------------------------------------------ layout
INTRO = f"""
# 🩺 ReliaMed: reliability audit for medical AI
Accuracy is not enough for clinical AI. A model must also **know when it might be wrong**, stay stable on
**noisy or unusual scans**, and give **explanations that do not change for irrelevant reasons**.
ReliaMed checks all three, and works with any model: you only upload its predictions.
<small>v{__version__} · [GitHub](https://github.com/Ariful21m/ReliaMed) · `pip install reliamed`</small>
"""

with gr.Blocks(title="ReliaMed") as demo:
    gr.Markdown(INTRO)
    with gr.Tab("1 · Calibration & uncertainty audit"):
        gr.Markdown("Upload a CSV with a `label` column and one `prob_<class>` column per class "
                    "(e.g. `prob_glioma`), or run the built-in demo of an over-confident classifier.")
        with gr.Row():
            f_csv = gr.File(label="Predictions CSV", file_types=[".csv"])
            with gr.Column():
                use_demo = gr.Checkbox(value=True, label="Use demo data (synthetic 4-class brain-MRI classifier)")
                alpha = gr.Slider(0.01, 0.3, value=0.1, step=0.01, label="Conformal miscoverage α (0.10 → 90% coverage)")
                go = gr.Button("Run audit", variant="primary")
        findings = gr.Markdown()
        with gr.Row():
            p_rel = gr.Plot(label="Reliability diagram")
            p_hist = gr.Plot(label="Confidence histogram")
        with gr.Row():
            p_rc = gr.Plot(label="Risk-coverage")
            table = gr.Dataframe(label="Metrics", wrap=True)
        report = gr.File(label="Download full HTML report")
        f_csv.upload(lambda: False, None, use_demo)
        go.click(run_audit, [f_csv, use_demo, alpha], [findings, p_rel, p_hist, p_rc, table, report])

    with gr.Tab("2 · Scanner corruption lab"):
        gr.Markdown("Simulate realistic acquisition problems (MRI ghosting, bias field, Rician noise, "
                    "ultrasound speckle, compression, low resolution) to test how your model behaves. "
                    "The default image is the Shepp–Logan head phantom.")
        with gr.Row():
            img_in = gr.Image(value=(DEMO_IMAGE * 255).astype(np.uint8), label="Input image", type="numpy",
                              image_mode="L", height=300)
            img_out = gr.Image(label="Corrupted", height=300)
        with gr.Row():
            c_name = gr.Dropdown(NAMES, value="ghosting", label="Corruption")
            c_sev = gr.Slider(1, 5, value=3, step=1, label="Severity")
            c_seed = gr.Number(value=0, precision=0, label="Seed")
        c_info = gr.Markdown()
        for comp in (c_name, c_sev, c_seed):
            comp.change(run_corruption, [img_in, c_name, c_sev, c_seed], [img_out, c_info])
        gr.Markdown("### Compare several corruptions")
        g_names = gr.CheckboxGroup(NAMES, value=["rician_noise", "bias_field", "ghosting", "low_resolution"],
                                   label="Corruptions in the grid")
        g_btn = gr.Button("Draw grid")
        g_plot = gr.Plot()
        g_btn.click(run_grid, [img_in, g_names, c_seed], g_plot)

    with gr.Tab("3 · Segmentation robustness"):
        gr.Markdown("How quickly does segmentation quality fall as images get worse? This demo uses a simple "
                    "fixed-threshold segmenter on a phantom with a synthetic lesion. Try **rician noise**: Dice barely "
                    "moves while HD95 explodes, because scattered false positives appear far from the lesion. "
                    "Then try **contrast**, where the lesion is missed entirely. Swap in your own model with the Python API.")
        with gr.Row():
            s_name = gr.Dropdown(NAMES, value="rician_noise", label="Corruption")
            s_seed = gr.Number(value=0, precision=0, label="Seed")
            s_btn = gr.Button("Run robustness sweep", variant="primary")
        with gr.Row():
            s_curve = gr.Plot(label="Dice vs severity")
            s_overlay = gr.Plot(label="Truth vs prediction")
        s_table = gr.Dataframe(label="Dice and HD95 per severity")
        s_btn.click(run_segmentation_demo, [s_name, s_seed], [s_curve, s_overlay, s_table])
        gr.Markdown("### Score your own masks")
        with gr.Row():
            m_gt = gr.Image(label="Ground-truth mask", type="numpy", height=220)
            m_pred = gr.Image(label="Predicted mask", type="numpy", height=220)
            with gr.Column():
                m_sp = gr.Number(value=1.0, label="Pixel spacing (e.g. mm)")
                m_btn = gr.Button("Compute Dice / IoU / HD95")
                m_out = gr.Markdown()
        m_btn.click(run_mask_metrics, [m_gt, m_pred, m_sp], m_out)

    with gr.Tab("4 · Explanation stability"):
        gr.Markdown("Do saliency maps (Grad-CAM, Integrated Gradients…) stay the same when the image changes in "
                    "clinically irrelevant ways? Upload two maps, or run the demo.")
        with gr.Row():
            sa = gr.Image(label="Saliency map on clean image", type="numpy", height=220)
            sb = gr.Image(label="Saliency map on perturbed image", type="numpy", height=220)
            with gr.Column():
                s_demo = gr.Checkbox(value=True, label="Use demo")
                sd_name = gr.Dropdown(NAMES, value="gaussian_noise", label="Demo perturbation")
                sd_sev = gr.Slider(1, 5, value=3, step=1, label="Demo severity")
                sal_btn = gr.Button("Compare maps", variant="primary")
        sal_plot = gr.Plot()
        sal_text = gr.Markdown()
        sal_btn.click(run_saliency, [sa, sb, s_demo, sd_name, sd_sev], [sal_plot, sal_text])

    with gr.Tab("About"):
        gr.Markdown("""
**Why this matters.** Deep networks for medical imaging are often over-confident and can fail silently when scans come
from a different scanner, protocol or hospital. Reliability checks like these are recommended by reporting guidelines
for clinical AI, yet are rarely run because the tooling is scattered.

**What ReliaMed measures**
- *Calibration*: ECE, adaptive ECE, MCE, class-wise ECE, Brier score, NLL, plus temperature scaling (Guo et al., 2017).
- *Selective prediction*: risk-coverage curve, AURC and E-AURC (Geifman & El-Yaniv, 2017).
- *Conformal prediction*: label sets with a coverage guarantee, LAC and APS (Angelopoulos & Bates, 2021).
- *Robustness*: 12 corruptions including MRI-specific artefacts, with 5 severities each.
- *Segmentation*: Dice, IoU, HD95 with physical spacing.
- *Explanation stability*: rank correlation, top-k overlap and SSIM between saliency maps.

Built by **Ariful Islam** (IUBAT) · [Portfolio](https://ariful21m.github.io) · MIT License.
Demo data are synthetic; nothing you upload is stored.
""")

    demo.load(run_corruption, [img_in, c_name, c_sev, c_seed], [img_out, c_info])

if __name__ == "__main__":
    demo.launch()
