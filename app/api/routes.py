from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.use_cases.predict_digit import PredictDigit

router = APIRouter()


def get_use_case() -> PredictDigit:
    """
    Imported lazily so the app state (model loaded at startup) is always used.
    Avoids circular imports and keeps routes free of infrastructure concerns.
    """
    from app.main import predict_digit_use_case
    return predict_digit_use_case


@router.post("/predict", summary="Predict handwritten digit from an image")
async def predict(file: UploadFile = File(...)):
    """
    Upload a PNG/JPEG image of a handwritten digit.
    Returns the predicted digit (0–9), confidence score, and all 10 raw scores.
    """
    if file.content_type not in ("image/png", "image/jpeg", "image/jpg"):
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{file.content_type}'. Upload a PNG or JPEG."
        )

    image_bytes = await file.read()

    try:
        result = get_use_case().execute(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    return JSONResponse({
        "predicted_digit": result.predicted_digit,
        "confidence": result.confidence,
        "all_scores": result.all_scores,
    })


@router.get("/health", summary="Health check")
def health():
    return {"status": "ok"}
