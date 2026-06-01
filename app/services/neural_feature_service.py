from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms


class NeuralFeatureService:
    def __init__(self) -> None:
        # загружаем предобученные веса mobilenetv3 small
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)

        # используем модель не как классификатор, а как извлекатель признаков
        self.feature_extractor = torch.nn.Sequential(
            model.features,
            torch.nn.AdaptiveAvgPool2d((1, 1)),
        )

        # переводим модель в режим применения без обучения
        self.feature_extractor.eval()

        # подготавливаем изображение в формате, который ожидает предобученная модель
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=weights.transforms().mean,
                    std=weights.transforms().std,
                ),
            ]
        )

    def get_embedding(self, image_path: Path) -> torch.Tensor:
        # открываем изображение и приводим его к rgb формату
        image = Image.open(image_path).convert("RGB")

        # преобразуем изображение в тензор и добавляем размерность batch
        tensor = self.transform(image).unsqueeze(0)

        # получаем признаки изображения без расчёта градиентов
        with torch.no_grad():
            features = self.feature_extractor(tensor)
            embedding = torch.flatten(features, start_dim=1)

        return embedding

    def calculate_distance(self, baseline_path: Path, current_path: Path) -> float:
        # получаем векторы признаков для эталонного и текущего изображения
        baseline_embedding = self.get_embedding(baseline_path)
        current_embedding = self.get_embedding(current_path)

        # считаем косинусное сходство между двумя векторами признаков
        similarity = torch.nn.functional.cosine_similarity(
            baseline_embedding,
            current_embedding,
        )

        # преобразуем сходство в расстояние, где меньшее значение означает большее сходство
        return float(1 - similarity.item())


# создаём общий экземпляр сервиса, чтобы не загружать модель при каждом запросе
neural_feature_service = NeuralFeatureService()