from pydantic import BaseModel


class CategoryScore(BaseModel):
    category: str
    confidence: float


class PredictionResponse(BaseModel):
    predicted_category: str
    confidence: float
    needs_manual_review: bool
    top_3_predictions: list[CategoryScore]
    inference_time_ms: float