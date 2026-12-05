import numpy as np

from app.domain.prediction import PredictionResult
from app.infrastructure.image_processor import ImageProcessor
from app.infrastructure.model import NeuralNet


class PredictDigit:
    """
    Use case: given raw image bytes, return a PredictionResult.

    This layer owns the business logic. It knows nothing about:
    - HTTP (no FastAPI imports)
    - How the image is decoded (delegates to ImageProcessor)
    - How the model works internally (delegates to NeuralNet)
    """

    def __init__(self, model: NeuralNet, image_processor: ImageProcessor) -> None:
        self.model = model
        self.image_processor = image_processor

    def execute(self, image_bytes: bytes) -> PredictionResult:
        # 1. Preprocess image → 784-element input vector
        inputs = self.image_processor.process(image_bytes)

        # 2. Run forward pass
        outputs = self.model.query(inputs)

        # 3. Flatten from (10, 1) column vector to plain list
        scores = outputs.flatten().tolist()

        # 4. Pick the winning digit
        predicted_digit = int(np.argmax(scores))
        confidence = scores[predicted_digit]

        return PredictionResult(
            predicted_digit=predicted_digit,
            confidence=round(confidence, 4),
            all_scores=[round(s, 4) for s in scores],
        )
