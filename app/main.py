from fastapi import FastAPI

from routers.product_router import router as product_router
from routers.face_router import router as face_router
from routers.sentiment_router import router as sentiment_router
from routers.chat_router import router as chat_router

app = FastAPI(
    title="Smart Retail AI Assistant",
    description="AI-powered Retail Assistant using Computer Vision and NLP",
    version="1.0.0"
)

@app.get("/")
def home():
    return {
        "message": "Welcome to Smart Retail AI Assistant",
        "status": "Running"
    }

app.include_router(
    product_router,
    prefix="/product",
    tags=["Product Classification"]
)

app.include_router(
    face_router,
    prefix="/face",
    tags=["Face Recognition"]
)

app.include_router(
    sentiment_router,
    prefix="/sentiment",
    tags=["Sentiment Analysis"]
)

app.include_router(
    chat_router,
    prefix="/chat",
    tags=["FAQ Chatbot"]
)