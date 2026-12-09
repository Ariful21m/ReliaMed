# ReliaMed: reliability auditing for medical AI

[![Tests](https://github.com/Ariful21m/ReliaMed/actions/workflows/tests.yml/badge.svg)](https://github.com/Ariful21m/ReliaMed/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](#install)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20live%20demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/Islamarif/ReliaMed)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25012338.svg)](https://doi.org/10.5281/zenodo.25012338)

**Accuracy is not enough for clinical AI.** A medical imaging model must also *know when it might be wrong*,
stay stable on *noisy or unusual scans*, and give *explanations that don't change for irrelevant reasons*.
ReliaMed is a lightweight Python toolkit and web app that checks all three, for any model, from its predictions alone.

**Try it in your browser:** https://huggingface.co/spaces/Islamarif/ReliaMed

![Reliability diagram before and after temperature scaling](docs/figures/reliability_before_after.png)

## Why this matters

Deep networks for medical imaging are frequently **over-confident**: they report 95% confidence on cases they get
wrong, and their accuracy can fall sharply on scans from another scanner, protocol or hospital. Clinical AI reporting
guidelines ask for calibration and robustness evidence, but the tooling is scattered across papers and frameworks.
ReliaMed puts the standard checks behind one function call, one command, or one web page.

## What it checks

| Question | ReliaMed answers it with |
|---|---|
| *Do the probabilities mean what they say?* | ECE, adaptive ECE, MCE, class-wise ECE, Brier score, NLL, reliability diagrams, **temperature scaling** |
| *Can the model hand hard cases to a clinician?* | Risk-coverage curve, AURC, E-AURC, accuracy at a chosen coverage |
| *Can it give a guaranteed shortlist instead of one label?* | **Split conformal prediction** (LAC and APS) with coverage and set-size reporting, per class |
| *Does it survive real scanner problems?* | 12 corruptions × 5 severities, including **MRI ghosting, spike, bias field, Rician noise** and ultrasound speckle |
| *Do segmentations stay accurate at the boundary?* | Dice, IoU, **HD95** with physical spacing, relative degradation |
| *Are its explanations stable?* | Spearman rank correlation, top-k overlap and SSIM between saliency maps under perturbation |

All metrics are tested against hand-computed values and statistical properties (57 tests). The only dependencies are NumPy, SciPy, Matplotlib and Pillow.

## Install

```bash
pip install git+https://github.com/Ariful21m/ReliaMed.git
```

or, for development:

```bash
git clone https://github.com/Ariful21m/ReliaMed.git
cd ReliaMed
pip install -e ".[dev]"
pytest
```

## Quick start

### 1. Audit a model from a CSV of predictions

Export one row per test case: the true label and one probability column per class.

```csv
label,prob_glioma,prob_meningioma,prob_pituitary,prob_no_tumor
0,0.91,0.05,0.03,0.01
2,0.10,0.15,0.70,0.05
```

```bash
reliamed audit predictions.csv --out report.html --json metrics.json
```

```
2000 cases | accuracy 0.671 | ECE 0.1852 | Brier 0.5032 | AURC 0.1503
temperature scaling T=2.488: held-out ECE 0.2036 -> 0.0353
report written to report.html
```

The HTML report opens with **plain-language findings** ("Over-confident: mean confidence 85.6% vs accuracy 67.2%"),
then shows the evidence: reliability diagrams, metrics before and after temperature scaling on a held-out half,
the risk-coverage curve, and conformal coverage per class. Run `reliamed demo` to generate an example.

### 2. Python API

```python
import reliamed as rm

# probs: (n, k) softmax outputs, y: (n,) integer labels
print(rm.expected_calibration_error(y, probs))       # 0.185
ts = rm.TemperatureScaler().fit(cal_logits, cal_y)   # fit on a calibration split
probs_test = ts.transform(test_logits)

cp = rm.SplitConformalClassifier(alpha=0.1).fit(ts.transform(cal_logits), cal_y)
sets = cp.predict_sets(probs_test)                   # boolean (n, k)
print(rm.empirical_coverage(sets, test_y), rm.average_set_size(sets))

print(rm.aurc(test_y, probs_test), rm.accuracy_at_coverage(test_y, probs_test, 0.8))
```

### 3. Stress-test with scanner corruptions

```python
x_bad = rm.corrupt(image, "ghosting", severity=4, seed=0)   # image as float in [0, 1]
for name, severity, x_c in rm.corrupt_all(image, severities=(1, 3, 5)):
    ...  # run your model, collect Dice / accuracy per (name, severity)
```

```bash
reliamed list                                   # the 12 corruptions and what they simulate
reliamed corrupt scan.png --out corrupted/ --grid
```

![Corruption grid](docs/figures/corruption_grid.png)

### 4. Segmentation and explanation robustness

```python
rm.segmentation_metrics(pred_labels, true_labels, spacing=(0.9, 0.9))  # per-label Dice, IoU, HD95 (mm)

def explain(x):          # any saliency method: Grad-CAM, Integrated Gradients, ...
    return my_gradcam(model, x)

rows = rm.stability_under_corruption(explain, image,
                                     corruptions=["gaussian_noise", "bias_field"], severities=(1, 3, 5))
# one row per (corruption, severity) with keys: spearman, top10_iou, ssim (1.0 = identical map)
```

## Web app

The [Hugging Face Space](https://huggingface.co/spaces/Islamarif/ReliaMed) has four tools: a calibration and uncertainty
audit (upload a CSV), a scanner corruption lab, a segmentation robustness sweep, and an explanation-stability comparison.

![Web app: calibration audit](docs/figures/app_audit.png)

The segmentation tab shows why HD95 should be reported next to Dice. Under Rician noise, a threshold segmenter keeps
Dice above 0.9, but scattered false positives far from the lesion push HD95 from 1 px to over 70 px:

![Web app: segmentation robustness](docs/figures/app_segmentation.png)

## Concepts in two minutes

- **Calibration.** Among all cases predicted with 80% confidence, about 80% should be correct. *ECE* averages the
  gap between confidence and accuracy over confidence bins; the reliability diagram draws it.
- **Temperature scaling.** Divide the logits by a single learned number *T* before softmax. *T > 1* softens an
  over-confident model. Accuracy does not change, because the top class does not change.
- **Selective prediction.** Let the model abstain on its least-confident cases. A good confidence score makes the
  error on the kept cases fall fast; *AURC* is the area under that curve.
- **Conformal prediction.** Return a set of labels guaranteed to contain the truth with probability ≥ 1 − α,
  using only a held-out calibration set. Bigger sets flag harder cases.
- **HD95.** The 95th-percentile distance between predicted and true boundaries. Dice can look fine while HD95
  reveals false positives far from the lesion.
- **Explanation stability.** If noise that doesn't change the diagnosis changes the saliency map, the explanation is
  not trustworthy. ReliaMed compares maps by rank correlation, top-k overlap and SSIM.

## Project structure

```
src/reliamed/
  calibration.py   ECE, MCE, class-wise ECE, Brier, NLL, TemperatureScaler
  selective.py     risk-coverage curve, AURC, E-AURC
  conformal.py     split conformal prediction (LAC, APS)
  corruptions.py   12 medical-imaging corruptions with 5 severities
  segmentation.py  Dice, IoU, HD95, relative degradation
  attribution.py   saliency-map stability
  audit.py, report.py, plots.py   one-call audit and HTML report
  cli.py           `reliamed audit | corrupt | list | demo`
space/             Hugging Face Space (Gradio app)
tests/             57 pytest tests
```

## Roadmap

- 3-D volume support (NIfTI) for corruptions and HD95
- Class-conditional (Mondrian) conformal prediction
- Calibration of segmentation probabilities (pixel-wise ECE)
- A PyTorch hook to run corruption sweeps directly on a `DataLoader`

## Related work by the author

ReliaMed grew out of research on the reliability of medical imaging models, including a study of how brain
tumour segmentation networks lose accuracy, calibration and attribution stability under image corruption
(manuscript under review), and work on the stability of saliency explanations in medical image classification.

## References

- Guo, C. et al. *On Calibration of Modern Neural Networks.* ICML 2017.
- Nixon, J. et al. *Measuring Calibration in Deep Learning.* CVPR Workshops 2019.
- Geifman, Y. & El-Yaniv, R. *Selective Classification for Deep Neural Networks.* NeurIPS 2017.
- Angelopoulos, A. & Bates, S. *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification.* 2021.
- Romano, Y., Sesia, M. & Candès, E. *Classification with Valid and Adaptive Coverage.* NeurIPS 2020.
- Hendrycks, D. & Dietterich, T. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* ICLR 2019.
- Pérez-García, F. et al. *TorchIO: a Python library for efficient loading, preprocessing, augmentation and patch-based sampling of medical images.* Computer Methods and Programs in Biomedicine, 2021.

## Citation

If ReliaMed helps your research, please cite it (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{islam_reliamed_2026,
  author  = {Islam, Ariful},
  title   = {ReliaMed: Reliability Auditing for Medical AI},
  year    = {2026},
  url       = {https://github.com/Ariful21m/ReliaMed},
  version   = {0.1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25012338}
}
```

The DOI always resolves to the latest version; each release also has its own DOI on Zenodo.

## Author

**Ariful Islam**, BSc CSE, IUBAT · [Portfolio](https://ariful21m.github.io) · [Google Scholar](https://scholar.google.com/citations?user=C03B80IAAAAJ&hl=en) · [ORCID](https://orcid.org/0009-0003-0981-9522)

## License

MIT. Not a medical device; for research and education.
