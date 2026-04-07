from typing import Optional
import io

import numpy as np
from fastapi import APIRouter, File, UploadFile
from PIL import Image, ImageOps

from app.core.models_loader import global_models
from app.db.milvus_client import milvus_collection
from app.utils.ocr_reranker import rerank_results_with_ocr
import cv2

router = APIRouter()


@router.post("/image", summary="Search similar card images")
async def search_image(
    file: UploadFile = File(...),
    top_k: int = 5,
    ocr_rerank: bool = False,
    ocr_weight: float = 0.5,
):
    content = await file.read()
    image = Image.open(io.BytesIO(content)).convert("RGB")
    image = ImageOps.exif_transpose(image)

    image_np = np.array(image)

    global_models.yolo.predict_batch([image_np])
    cropped_img = global_models.yolo.get_max_img(0, cls_id=0)

    if cropped_img is None:
        cropped_img = image_np

    Image.fromarray(cropped_img).save("temp_yolo.jpg")

    vectors = global_models.vit.run([cropped_img], normalize=True)
    query_vector = vectors[0].tolist()

    search_params = {
        "metric_type": "COSINE",
        "params": {"ef": 64},
    }
    # OCR 重排需要先多取一些候选，否则同名卡可能还没进入可重排范围。
    search_limit = max(top_k, 6) if ocr_rerank else top_k
    results = milvus_collection.search(
        data=[query_vector],
        anns_field="vector",
        param=search_params,
        limit=search_limit,
        output_fields=["id", "img_path", "card_name", "card_num", "card_type", "source_id"],
    )

    formatted_results = []
    for hits in results:
        for hit in hits:
            full_path = hit.entity.get("img_path")
            web_path = f"/static/images/{full_path.split('/')[-1]}" if full_path else ""
            formatted_results.append({
                "id": hit.id,
                "score": hit.score,
                "card_name": hit.entity.get("card_name"),
                "card_num": hit.entity.get("card_num"),
                "card_type": hit.entity.get("card_type"),
                "img_url": web_path,
            })

    ocr_info = None
    if ocr_rerank:
        # 仅在用户显式开启时，对前几名里连续同名的结果做 OCR 加分重排。
        formatted_results, ocr_info = rerank_results_with_ocr(
            card_image=cropped_img,
            results=formatted_results,
            ocr_engine=global_models.ocr,
            ocr_weight=ocr_weight,
        )

    # 重排只用于调整顺序，最终仍按用户请求的 top_k 返回。
    response = {"results": formatted_results[:top_k]}
    if ocr_info is not None:
        response["ocr"] = ocr_info
    return response


@router.post("/state", summary="统计")
async def filter_database(
    card_name: Optional[str] = None,
    card_type: Optional[str] = None,
    limit: int = 20,
):
    expr_list = []
    if card_name:
        expr_list.append(f'card_name like "{card_name}%"')

    if card_type:
        expr_list.append(f'card_type like "{card_type}%"')

    expr = " && ".join(expr_list) if expr_list else ""
    if not expr:
        expr = "id > 0"

    try:
        count_res = milvus_collection.query(
            expr=expr,
            output_fields=["count(*)"],
        )
        total_count = count_res[0]["count(*)"]

        res = milvus_collection.query(
            expr=expr,
            output_fields=["id", "img_path", "card_name", "card_num", "card_type"],
            limit=limit,
        )

        for item in res:
            full_path = item.pop("img_path", "")
            item["img_url"] = f"/static/images/{full_path.split('/')[-1]}" if full_path else ""

        return {
            "total": total_count,
            "limit": limit,
            "returned_count": len(res),
            "data": res,
        }

    except Exception as e:
        print(f"Query Error: {e}")
        return {"error": str(e)}
