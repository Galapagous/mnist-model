import numpy as np

from app.domain.prediction import PredictionResult
from app.infrastructure.image_processor import ImageProcessor
from app.infrastructure.model import DigitClassifier


class PredictDigit:
    """
    Use case: given raw image bytes, return a PredictionResult.

    Depends only on the DigitClassifier interface — knows nothing about
    whether the backend is NumPy or PyTorch.
    """

    def __init__(self, model: DigitClassifier, image_processor: ImageProcessor) -> None:
        self.model = model
        self.image_processor = image_processor

    def execute(self, image_bytes: bytes) -> PredictionResult:
        # 1. Preprocess image → 784-element input vector
        inputs = self.image_processor.process(image_bytes)

        # 2. Run forward pass — returns plain list of 10 floats
        scores = self.model.predict(inputs)

        # 3. Pick the winning digit
        predicted_digit = int(np.argmax(scores))
        confidence = scores[predicted_digit]

        return PredictionResult(
            predicted_digit=predicted_digit,
            confidence=round(confidence, 4),
            all_scores=[round(s, 4) for s in scores],
        )
