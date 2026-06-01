from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x: int = Field(description="координата области отличия по оси x")
    y: int = Field(description="координата области отличия по оси y")
    width: int = Field(description="ширина найденной области отличия")
    height: int = Field(description="высота найденной области отличия")


class VisualIssue(BaseModel):
    id: int = Field(description="уникальный номер найденного отличия в рамках проверки")
    title: str = Field(description="краткое название найденной визуальной проблемы")
    description: str = Field(description="описание найденного отличия")
    severity: str = Field(description="уровень значимости найденного отличия")
    confidence: int = Field(description="условная уверенность системы в найденном отличии")
    bbox: BoundingBox | None = Field(
        default=None,
        description="координаты области, в которой найдено визуальное отличие",
    )


class ScanResponse(BaseModel):
    status: str = Field(description="статус выполнения проверки")
    isBaselineCreated: bool = Field(
        description="признак создания эталона, оставлен для совместимости ответа"
    )
    baselineId: str | None = Field(
        default=None,
        description="идентификатор эталонного изображения, связанного со страницей",
    )
    similarity: float | None = Field(
        default=None,
        description="итоговая оценка визуального сходства текущего изображения с эталоном",
    )
    ssimScore: float | None = Field(
        default=None,
        description="значение структурного сходства изображений по метрике ssim",
    )
    embeddingDistance: float | None = Field(
        default=None,
        description="расстояние между признаками изображений, полученными нейросетью",
    )
    issuesCount: int = Field(description="количество найденных визуальных отличий")
    issues: list[VisualIssue] = Field(description="список найденных визуальных отличий")
    diffImageUrl: str | None = Field(
        default=None,
        description="ссылка на изображение с выделенными областями отличий",
    )


class BaselineStatusResponse(BaseModel):
    status: str = Field(description="статус выполнения запроса")
    exists: bool = Field(description="признак наличия эталона для указанной страницы")
    baselineId: str | None = Field(
        default=None,
        description="идентификатор найденного эталона",
    )
    pageUrl: str | None = Field(
        default=None,
        description="адрес страницы, для которой проверялся эталон",
    )


class BaselineActionResponse(BaseModel):
    status: str = Field(description="статус выполнения действия")
    message: str = Field(description="текстовое сообщение о результате действия")
    baselineId: str | None = Field(
        default=None,
        description="идентификатор сохранённого или удалённого эталона",
    )
    pageUrl: str | None = Field(
        default=None,
        description="адрес страницы, связанной с эталоном",
    )