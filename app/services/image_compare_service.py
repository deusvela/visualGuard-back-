from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim


def load_image_as_rgb(path: Path) -> np.ndarray:
    # загружаем изображение и приводим его к rgb формату
    image = Image.open(path).convert("RGB")
    return np.array(image)


def resize_to_same_shape(
    baseline_image: np.ndarray,
    current_image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # приводим изображения к одному размеру, чтобы их можно было корректно сравнить
    height = min(baseline_image.shape[0], current_image.shape[0])
    width = min(baseline_image.shape[1], current_image.shape[1])

    baseline_resized = cv2.resize(baseline_image, (width, height))
    current_resized = cv2.resize(current_image, (width, height))

    return baseline_resized, current_resized


def calculate_ssim(
    baseline_image: np.ndarray,
    current_image: np.ndarray,
) -> float:
    # считаем структурное сходство изображений в оттенках серого
    baseline_gray = cv2.cvtColor(baseline_image, cv2.COLOR_RGB2GRAY)
    current_gray = cv2.cvtColor(current_image, cv2.COLOR_RGB2GRAY)

    score = ssim(baseline_gray, current_gray)
    return float(score)


def find_difference_areas(
    baseline_image: np.ndarray,
    current_image: np.ndarray,
) -> tuple[list[dict], np.ndarray]:
    # получаем абсолютную разницу между эталонным и текущим изображением
    diff = cv2.absdiff(baseline_image, current_image)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)

    # немного сглаживаем шум, чтобы не реагировать на мелкие артефакты текста и рендера
    gray_diff = cv2.GaussianBlur(gray_diff, (5, 5), 0)

    # переводим разницу в бинарную маску
    _, threshold = cv2.threshold(gray_diff, 55, 255, cv2.THRESH_BINARY)

    # очищаем маску от мелкого шума и слегка объединяем близкие отличия
    kernel = np.ones((3, 3), np.uint8)
    threshold = cv2.morphologyEx(threshold, cv2.MORPH_OPEN, kernel, iterations=1)
    threshold = cv2.dilate(threshold, kernel, iterations=1)

    # ищем контуры областей, где были найдены визуальные отличия
    contours, _ = cv2.findContours(
        threshold,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    result_image = current_image.copy()
    issues: list[dict] = []

    image_height, image_width = current_image.shape[:2]
    image_area = image_width * image_height

    min_area = 1800
    max_area_ratio = 0.75
    min_fill_ratio = 0.015

    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        area = width * height
        area_ratio = area / image_area

        # отсекаем слишком маленькие области
        if area < min_area:
            continue

        # проверяем, сколько реальных изменённых пикселей находится внутри рамки
        roi = threshold[y : y + height, x : x + width]
        changed_pixels = cv2.countNonZero(roi)
        fill_ratio = changed_pixels / area

        # если рамка почти пустая, считаем её шумом и не добавляем в результат
        if fill_ratio < min_fill_ratio:
            continue

        severity = "low"
        title = "Обнаружено визуальное отличие"
        description = (
            "Найдена область, отличающаяся от эталонного состояния интерфейса."
        )

        if area_ratio > max_area_ratio:
            title = "Обнаружено крупное изменение страницы"
            description = (
                "Значительная часть страницы отличается от эталонного состояния. "
                "Рекомендуется проверить, не изменился ли общий макет интерфейса."
            )
            severity = "critical"
        elif area > 50000:
            title = "Обнаружено крупное визуальное изменение"
            description = "Крупная область интерфейса отличается от эталонного состояния."
            severity = "critical"
        elif area > 8000:
            title = "Обнаружено заметное визуальное отличие"
            description = (
                "Найдена заметная область отличия между текущим и эталонным состоянием."
            )
            severity = "medium"

        confidence = min(95, max(60, int(60 + area_ratio * 1000)))

        # рисуем рамку на копии текущего изображения
        cv2.rectangle(
            result_image,
            (x, y),
            (x + width, y + height),
            (255, 0, 0),
            3,
        )

        issues.append(
            {
                "id": len(issues) + 1,
                "title": title,
                "description": description,
                "severity": severity,
                "confidence": confidence,
                "bbox": {
                    "x": int(x),
                    "y": int(y),
                    "width": int(width),
                    "height": int(height),
                },
            }
        )

    return issues, result_image


def save_diff_image(image: np.ndarray, path: Path) -> None:
    # сохраняем изображение с выделенными областями отличий
    rgb_image = Image.fromarray(image)
    rgb_image.save(path)