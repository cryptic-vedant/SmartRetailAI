from fastapi import APIRouter
from pydantic import BaseModel

from services.chat_service import get_response

router = APIRouter()


class ChatRequest(BaseModel):
    message: str


@router.post("/ask")
def ask(request: ChatRequest):

    return get_response(request.message)