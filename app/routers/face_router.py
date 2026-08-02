import os
import uuid

from fastapi import APIRouter, UploadFile, File

from services.face_service import recognize_face

router = APIRouter()

UPLOAD_FOLDER = "temp"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@router.post("/recognize")
async def recognize(file: UploadFile = File(...)):

    filename = f"{uuid.uuid4()}.jpg"

    filepath = os.path.join(
        UPLOAD_FOLDER,
        filename
    )

    with open(filepath, "wb") as buffer:
        buffer.write(await file.read())

    result = recognize_face(filepath)

    os.remove(filepath)

    return result