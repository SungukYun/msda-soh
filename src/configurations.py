"""Loss weights for the reported models and C1 ablations."""

from data import CELLS


# Alignment weight, domain-classification weight, second-source alignment scale.
CONFIGS = {
    "align_0.005": (0.005, 0.05, 0.0),
    "align_0.01": (0.01, 0.05, 0.0),
    "lambda_0.01": (0.01, 0.01, 0.0),
    # C1 ablations retain the configuration names in the archived runs.
    "align_0": (0.0, 0.05, 0.0),
    "lambda_0.005_domain_0": (0.005, 0.0, 0.0),
}
FINAL = {"C1": "align_0.005", "C2": "align_0.01", "C3": "lambda_0.01"}
ABLATIONS = {"no_alignment": "align_0", "no_domain": "lambda_0.005_domain_0"}
SOURCE_BASELINES = ("single_s1", "single_s2", "combined")
ADAPTATION_BASELINES = ("msdan", "mdan", "multimmd")
COMPARE = {target: (*SOURCE_BASELINES, *ADAPTATION_BASELINES) if target != "C3" else ("msdan",)
           for target in CELLS}
