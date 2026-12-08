"""ReliaMed quick start: run with `python examples/quickstart.py` after installing the package."""
import numpy as np

import reliamed as rm
from reliamed.datasets import phantom, synthetic_overconfident_predictions

# 1. Calibration audit of an over-confident classifier (synthetic)
y, probs, names = synthetic_overconfident_predictions(n=2000)
cal, test = slice(0, 1000), slice(1000, None)
print(f"ECE before: {rm.expected_calibration_error(y[test], probs[test]):.3f}")
ts = rm.TemperatureScaler().fit(probs[cal], y[cal], from_probs=True)
scaled = ts.transform(probs[test], from_probs=True)
print(f"T = {ts.temperature:.2f}, ECE after: {rm.expected_calibration_error(y[test], scaled):.3f}")

# 2. Conformal prediction sets with 90% coverage
cp = rm.SplitConformalClassifier(alpha=0.1).fit(ts.transform(probs[cal], from_probs=True), y[cal])
sets = cp.predict_sets(scaled)
print(f"coverage {rm.empirical_coverage(sets, y[test]):.1%}, avg set size {rm.average_set_size(sets):.2f}")
first = [names[k] for k in np.flatnonzero(sets[0])]
print(f"case 0: true = {names[y[test][0]]}, prediction set = {first}")

# 3. Explanation stability under noise, with a toy edge-based saliency map
def explain(x):
    gy, gx = np.gradient(x)
    return np.hypot(gx, gy)

for row in rm.stability_under_corruption(explain, phantom(128), corruptions=["gaussian_noise"], severities=(1, 5)):
    print(row)
