from fastapi import FastAPI

from app.infrastructure.model import PyTorchModelLoader
from app.infrastructure.image_processor import ImageProcessor
from app.use_cases.predict_digit import PredictDigit
from app.api.routes import router

# ---------------------------------------------------------------------------
# Boot: load model once at startup, wire dependencies
# ---------------------------------------------------------------------------
_model = PyTorchModelLoader(weights_path="weights/model.pth").load()
_image_processor = ImageProcessor()

# Module-level instance used by routes.py via get_use_case()
predict_digit_use_case = PredictDigit(model=_model, image_processor=_image_processor)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="MNIST Digit Predictor",
    description="Upload a handwritten digit image and get a prediction from a PyTorch neural network.",
    version="2.0.0",
)

app.include_router(router, prefix="/api/v1")
