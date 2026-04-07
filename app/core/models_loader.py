from typing import Any

from app.core.config import settings
from app.utils.MyBatchOnnxYolo import MyBatchOnnxYolo
from app.utils.MyBatchModel_DINOV2 import MyDinoHFExtractor


class GlobalModels:
    yolo: MyBatchOnnxYolo = None
    vit: MyDinoHFExtractor = None
    ocr: Any = None

    @classmethod
    def load_models(cls):
        print("Loading YOLO model...")
        cls.yolo = MyBatchOnnxYolo(settings.YOLO_MODEL_PATH, task="segment")

        print("Loading ViT model...")
        cls.vit = MyDinoHFExtractor(settings.VIT_MODEL_PATH)

        print("Loading OCR model...")
        try:
            from rapidocr import RapidOCR

            cls.ocr = RapidOCR()
        except Exception as exc:
            cls.ocr = None
            print(f"Warning: OCR model is unavailable: {exc}")

        print("Models loaded.")


global_models = GlobalModels()
