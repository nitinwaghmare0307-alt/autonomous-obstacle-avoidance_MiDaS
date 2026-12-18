"""Regional obstacle classification and navigation decision logic."""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict

import numpy as np


@dataclass(frozen=True)
class RegionScores:
    """Representative relative-depth scores for the three image regions."""

    left: float
    center: float
    right: float


def calculate_region_scores(
    normalized_depth: np.ndarray,
    percentile: float = 75.0,
) -> RegionScores:
    """Split a normalized depth map into thirds and calculate percentile scores."""
    if normalized_depth.ndim != 2:
        raise ValueError("Expected a two-dimensional depth map.")
    if normalized_depth.shape[1] < 3:
        raise ValueError("Depth map must be at least three pixels wide.")
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be between 0 and 100.")

    width = normalized_depth.shape[1]
    left = normalized_depth[:, : width // 3]
    center = normalized_depth[:, width // 3 : 2 * width // 3]
    right = normalized_depth[:, 2 * width // 3 :]

    return RegionScores(
        left=float(np.percentile(left, percentile)),
        center=float(np.percentile(center, percentile)),
        right=float(np.percentile(right, percentile)),
    )


def classify_regions(
    scores: RegionScores,
    threshold: float,
) -> Dict[str, bool]:
    """Return True for regions whose relative-depth score exceeds threshold."""
    return {
        "left": scores.left > threshold,
        "center": scores.center > threshold,
        "right": scores.right > threshold,
    }


def choose_decision(scores: RegionScores, blocked: Dict[str, bool]) -> str:
    """Apply the project's rule-based navigation decision policy."""
    if not blocked["center"]:
        return "FORWARD"
    if blocked["left"] and blocked["right"]:
        return "STOP"
    if blocked["left"]:
        return "TURN RIGHT"
    if blocked["right"]:
        return "TURN LEFT"
    if scores.left < scores.right:
        return "TURN LEFT"
    return "TURN RIGHT"


class DecisionStabilizer:
    """Accept a non-stop decision after N consecutive matching observations."""

    def __init__(self, history_size: int = 3) -> None:
        if history_size < 1:
            raise ValueError("history_size must be at least 1.")
        self.history_size = history_size
        self.history: Deque[str] = deque(maxlen=history_size)
        self.stable_decision = "STOP"

    def update(self, decision: str) -> str:
        if decision == "STOP":
            self.history.clear()
            self.stable_decision = "STOP"
            return self.stable_decision

        self.history.append(decision)
        if (
            len(self.history) == self.history_size
            and len(set(self.history)) == 1
        ):
            self.stable_decision = decision
        else:
            self.stable_decision = "STOP"

        return self.stable_decision
