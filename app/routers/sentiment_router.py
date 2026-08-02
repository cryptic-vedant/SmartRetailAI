from fastapi import APIRouter
from pydantic import BaseModel

from services.sentiment_service import predict_sentiment

router = APIRouter()


class Review(BaseModel):
    text: str


@router.post("/predict")
def analyze(review: Review):

    return predict_sentiment(review.text)