"""ReliaMed: reliability auditing for medical AI.

Calibration, selective prediction, conformal prediction sets, realistic
medical-imaging corruptions, segmentation robustness and saliency-map
stability, in one dependency-light package.
"""

__version__ = "0.1.0"

from .attribution import map_stability, rank_correlation, ssim, stability_under_corruption, topk_overlap  # noqa: E402
from .audit import audit_predictions  # noqa: E402
from .calibration import (TemperatureScaler, brier_score, classwise_ece, expected_calibration_error,  # noqa: E402
                          maximum_calibration_error, negative_log_likelihood, reliability_curve)
from .conformal import SplitConformalClassifier, average_set_size, empirical_coverage  # noqa: E402
from .corruptions import CORRUPTIONS, corrupt, corrupt_all, list_corruptions  # noqa: E402
from .segmentation import dice, hd95, iou, relative_degradation, segmentation_metrics  # noqa: E402
from .selective import accuracy_at_coverage, aurc, excess_aurc, risk_coverage_curve  # noqa: E402

__all__ = [
    "__version__",
    "audit_predictions",
    "reliability_curve", "expected_calibration_error", "maximum_calibration_error", "classwise_ece",
    "brier_score", "negative_log_likelihood", "TemperatureScaler",
    "risk_coverage_curve", "aurc", "excess_aurc", "accuracy_at_coverage",
    "SplitConformalClassifier", "empirical_coverage", "average_set_size",
    "CORRUPTIONS", "corrupt", "corrupt_all", "list_corruptions",
    "dice", "iou", "hd95", "segmentation_metrics", "relative_degradation",
    "rank_correlation", "topk_overlap", "ssim", "map_stability", "stability_under_corruption",
]
