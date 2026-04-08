from PIL import Image, ImageOps
import numpy as np


def load_image_safely(img_source) -> np.ndarray:
    """防弹级图像加载：处理透明背景、处理EXIF旋转、强制标准RGB"""
    # 兼容传入路径或BytesIO
    img = Image.open(img_source)

    # 1. 修复手机拍照的 EXIF 旋转问题
    img = ImageOps.exif_transpose(img)

    # 3. 最终转换为干净的 RGB
    img = img.convert("RGB")
    return np.array(img)