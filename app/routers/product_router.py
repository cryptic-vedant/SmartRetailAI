from fastapi import APIRouter, UploadFile, File

from services.product_service import predict_product

router = APIRouter()


@router.post("/predict")
async def predict(file: UploadFile = File(...)):

    result = predict_product(file.file)

    return result