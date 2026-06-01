from fastapi import APIRouter, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.schemas.scan_schema import (
    BaselineActionResponse,
    BaselineStatusResponse,
    ScanResponse,
)
from app.services.image_compare_service import (
    calculate_ssim,
    find_difference_areas,
    load_image_as_rgb,
    resize_to_same_shape,
    save_diff_image,
)
from app.services.neural_feature_service import neural_feature_service
from app.services.storage_service import (
    create_or_update_baseline_record,
    delete_baseline_record_by_id,
    delete_page_files_by_id,
    ensure_storage_dirs,
    get_baseline_path_by_id,
    get_baseline_record_by_page_url,
    get_current_path_by_id,
    get_diff_path_by_id,
)

router = APIRouter(prefix="/scan", tags=["scan"])


def validate_image_file(file: UploadFile) -> None:
    # проверяем, что backend получил изображение поддерживаемого формата
    allowed_types = {"image/png", "image/jpeg", "image/jpg"}

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only PNG and JPEG images are supported.",
        )


@router.get("/baseline/status", response_model=BaselineStatusResponse)
def get_baseline_status(pageUrl: str | None = None):
    # проверяем, есть ли эталон для указанной страницы
    ensure_storage_dirs()

    record = get_baseline_record_by_page_url(pageUrl)

    if not record:
        return {
            "status": "success",
            "exists": False,
            "baselineId": None,
            "pageUrl": pageUrl,
        }

    baseline_path = get_baseline_path_by_id(record["baselineId"])

    return {
        "status": "success",
        "exists": baseline_path.exists(),
        "baselineId": record["baselineId"] if baseline_path.exists() else None,
        "pageUrl": pageUrl,
    }


@router.post("/baseline", response_model=BaselineActionResponse)
async def save_baseline(
    screenshot: UploadFile,
    pageUrl: str | None = Form(default=None),
):
    # сохраняем или обновляем эталонное изображение для страницы
    ensure_storage_dirs()
    validate_image_file(screenshot)

    record = create_or_update_baseline_record(pageUrl)
    baseline_id = record["baselineId"]
    baseline_path = get_baseline_path_by_id(baseline_id)

    image_bytes = await screenshot.read()
    baseline_path.write_bytes(image_bytes)

    return {
        "status": "success",
        "message": "Baseline was saved",
        "baselineId": baseline_id,
        "pageUrl": record["pageUrl"],
    }


@router.delete("/baseline/{baseline_id}", response_model=BaselineActionResponse)
def delete_baseline(baseline_id: str):
    # удаляем запись эталона и связанные с ним изображения
    ensure_storage_dirs()

    deleted_record = delete_baseline_record_by_id(baseline_id)
    delete_page_files_by_id(baseline_id)

    return {
        "status": "success",
        "message": "Baseline was deleted",
        "baselineId": baseline_id,
        "pageUrl": deleted_record["pageUrl"] if deleted_record else None,
    }


@router.post("", response_model=ScanResponse)
async def scan_page(
    screenshot: UploadFile,
    pageUrl: str | None = Form(default=None),
):
    # выполняем проверку текущего скриншота по сохранённому эталону
    ensure_storage_dirs()
    validate_image_file(screenshot)

    # находим эталон, связанный с текущей страницей
    baseline_record = get_baseline_record_by_page_url(pageUrl)

    if not baseline_record:
        raise HTTPException(
            status_code=404,
            detail="Baseline record was not found. Save or upload baseline first.",
        )

    baseline_id = baseline_record["baselineId"]

    baseline_path = get_baseline_path_by_id(baseline_id)
    current_path = get_current_path_by_id(baseline_id)
    diff_path = get_diff_path_by_id(baseline_id)

    if not baseline_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Baseline image was not found. Save or upload baseline first.",
        )

    # сохраняем текущий скриншот для дальнейшего сравнения
    image_bytes = await screenshot.read()
    current_path.write_bytes(image_bytes)

    # загружаем изображения и приводим их к единому размеру
    baseline_image = load_image_as_rgb(baseline_path)
    current_image = load_image_as_rgb(current_path)

    baseline_image, current_image = resize_to_same_shape(
        baseline_image,
        current_image,
    )

    # считаем структурное сходство изображений
    ssim_score = calculate_ssim(baseline_image, current_image)

    # считаем нейросетевое расстояние между признаками изображений
    embedding_distance = neural_feature_service.calculate_distance(
        baseline_path,
        current_path,
    )

    # объединяем структурную и нейросетевую оценку в общий показатель сходства
    similarity = round((ssim_score + (1 - embedding_distance)) / 2, 4)

    # если изображения почти одинаковые, не формируем лишние области отличий
    if ssim_score >= 0.99 and embedding_distance <= 0.015:
        return {
            "status": "success",
            "isBaselineCreated": False,
            "baselineId": baseline_id,
            "similarity": similarity,
            "ssimScore": round(ssim_score, 4),
            "embeddingDistance": round(embedding_distance, 4),
            "issuesCount": 0,
            "issues": [],
            "diffImageUrl": None,
        }

    # ищем области отличий и сохраняем изображение с выделением найденных зон
    issues, diff_image = find_difference_areas(baseline_image, current_image)
    save_diff_image(diff_image, diff_path)

    return {
        "status": "success",
        "isBaselineCreated": False,
        "baselineId": baseline_id,
        "similarity": similarity,
        "ssimScore": round(ssim_score, 4),
        "embeddingDistance": round(embedding_distance, 4),
        "issuesCount": len(issues),
        "issues": issues,
        "diffImageUrl": f"/api/v1/scan/diff/{baseline_id}",
    }


@router.get("/diff/{baseline_id}")
def get_diff_image(baseline_id: str):
    # возвращаем изображение с выделенными областями отличий
    diff_path = get_diff_path_by_id(baseline_id)

    if not diff_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Diff image was not found.",
        )

    return FileResponse(diff_path)