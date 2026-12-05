from fastapi import FastAPI

from app.infrastructure.model import ModelLoader
from app.infrastructure.image_processor import ImageProcessor
from app.use_cases.predict_digit import PredictDigit
from app.api.routes import router

# ---------------------------------------------------------------------------
# Boot: load model once at startup, wire dependencies
# ---------------------------------------------------------------------------
_model = ModelLoader(weights_path="weights/trained_weights.npz").load()
_image_processor = ImageProcessor()

# This module-level instance is what routes.py imports via get_use_case()
predict_digit_use_case = PredictDigit(model=_model, image_processor=_image_processor)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="MNIST Digit Predictor",
    description="Upload a handwritten digit image and get a prediction from a from-scratch neural network.",
    version="1.0.0",
)

app.include_router(router, prefix="/api/v1")
