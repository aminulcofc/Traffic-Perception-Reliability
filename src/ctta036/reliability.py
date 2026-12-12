"""
EXP-036D Causal Reliability Gate

Determines whether the current target frame
is reliable enough for online adaptation.
"""

from typing import Dict, List


DEFAULT_RELIABILITY_THRESHOLD = 0.75


def compute_reliability(
    confidences: List[float],
    threshold: float = DEFAULT_RELIABILITY_THRESHOLD,
) -> Dict[str, float | bool]:
    """
    Compute frame reliability score.

    Parameters
    ----------
    confidences:
        Detection confidence values from the detector.

    threshold:
        Minimum reliability score required
        for adaptation.

    Returns
    -------
    dict:
        reliability score and adaptation decision.
    """

    if len(confidences) == 0:
        return {
            "score": 0.0,
            "accepted": False,
        }

    score = sum(confidences) / len(confidences)

    return {
        "score": float(score),
        "accepted": bool(score >= threshold),
    }
