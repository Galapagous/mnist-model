from dataclasses import dataclass
from typing import List


@dataclass
class PredictionResult:
    """
    Pure domain object — no dependency on FastAPI, numpy, or PIL.
    Represents the outcome of a single digit prediction.
    """
    predicted_digit: int
    confidence: float          # 0.0 – 1.0
    all_scores: List[float]    # raw output for all 10 digits, index = digit
