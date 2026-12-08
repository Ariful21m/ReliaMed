"""Template: audit a PyTorch image classifier with ReliaMed.

Fill in `model`, `cal_loader` and `test_loader`, then run. Requires torch.
"""
import numpy as np
import torch

import reliamed as rm


@torch.no_grad()
def collect_logits(model, loader, device="cpu", corruption=None, severity=3):
    """Return (logits, labels); optionally corrupt each image first (images as float in [0, 1])."""
    model.eval()
    all_logits, all_labels = [], []
    for images, labels in loader:
        if corruption is not None:
            arr = images.permute(0, 2, 3, 1).cpu().numpy()          # (B, H, W, C)
            arr = np.stack([rm.corrupt(a.squeeze(-1) if a.shape[-1] == 1 else a, corruption, severity) for a in arr])
            if arr.ndim == 3:
                arr = arr[..., None]
            images = torch.from_numpy(arr).permute(0, 3, 1, 2).float()
        all_logits.append(model(images.to(device)).cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def audit(model, cal_loader, test_loader, class_names):
    cal_logits, cal_y = collect_logits(model, cal_loader)
    test_logits, test_y = collect_logits(model, test_loader)
    ts = rm.TemperatureScaler().fit(cal_logits, cal_y)
    probs = ts.transform(test_logits)
    print(f"temperature {ts.temperature:.2f}, test ECE {rm.expected_calibration_error(test_y, probs):.4f}")

    # robustness sweep: accuracy and ECE under each corruption
    for name in ["gaussian_noise", "bias_field", "ghosting", "low_resolution"]:
        for s in (1, 3, 5):
            logits, y = collect_logits(model, test_loader, corruption=name, severity=s)
            p = ts.transform(logits)
            acc = (p.argmax(1) == y).mean()
            print(f"{name:15s} s{s}: acc {acc:.3f}  ECE {rm.expected_calibration_error(y, p):.3f}")

    # full HTML report for the clean test set
    from reliamed.report import build_report
    html, _ = build_report(test_y, rm._utils.softmax(test_logits, 1), class_names)
    open("reliability_report.html", "w", encoding="utf-8").write(html)
