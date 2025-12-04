import os


class Settings:
    PROJECT_NAME = "Pokemon Card Search"

    # 路径配置
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    STATIC_DIR = os.path.join(BASE_DIR, "app", "static")
    IMAGE_STORAGE_DIR = os.path.join(STATIC_DIR, "images")
    TEMP_UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

    # 模型路径 (请修改为你实际的绝对路径)
    YOLO_MODEL_PATH = "/path/to/your/yolo.pt"
    VIT_MODEL_PATH = "/path/to/your/vit/model/folder"

    # Milvus 配置
    MILVUS_HOST = "127.0.0.1"
    MILVUS_PORT = "19530"
    COLLECTION_NAME = "pokemon_cards"
    VECTOR_DIM = 768  # ViT Base 通常是 768

    # 批处理大小
    BATCH_SIZE = 32

    def __init__(self):
        os.makedirs(self.IMAGE_STORAGE_DIR, exist_ok=True)
        os.makedirs(self.TEMP_UPLOAD_DIR, exist_ok=True)


settings = Settings()
