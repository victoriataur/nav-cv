"""таблицы базы данных: версии модели, применение модели, эксперименты"""
import json

from django.db import models


class ModelVersion(models.Model):
    """версия обученного детектора: файл весов и показатели качества"""

    # название и файл весов
    name = models.CharField("Название", max_length=100)
    weights = models.FileField("Файл весов (.pt)", upload_to="models/")
    description = models.CharField("Описание", max_length=300, blank=True)
    # показатели качества из обучения в Colab
    epochs = models.IntegerField("Эпох обучения", null=True, blank=True)
    precision = models.FloatField("Precision", null=True, blank=True)
    recall = models.FloatField("Recall", null=True, blank=True)
    map50 = models.FloatField("mAP50", null=True, blank=True)
    map50_95 = models.FloatField("mAP50-95", null=True, blank=True)
    # оценка собственным расчётом метрик в приложении
    app_map50 = models.FloatField("mAP50 (расчёт в приложении)", null=True, blank=True)
    eval_images = models.IntegerField("Кадров в оценке", null=True, blank=True)
    created = models.DateTimeField("Добавлена", auto_now_add=True)

    def __str__(self):
        return self.name

    class Meta:
        verbose_name = "версия модели"
        verbose_name_plural = "Версии модели"


class Detection(models.Model):
    """применение модели к новому изображению"""

    # исходное изображение и выбранная версия модели
    image = models.FileField("Изображение", upload_to="uploads/")
    model_version = models.ForeignKey(ModelVersion, on_delete=models.CASCADE, verbose_name="Версия модели")
    result_image = models.CharField(max_length=300, blank=True)   # путь к картинке с рамками
    objects_json = models.TextField(default="[]")                 # найденные объекты
    created = models.DateTimeField(auto_now_add=True)

    def objects_list(self):
        return json.loads(self.objects_json)

    class Meta:
        verbose_name = "детекция"
        verbose_name_plural = "Детекции"


class Experiment(models.Model):
    """запуск этапа обработки: параметры, состояние и результат"""

    KINDS = [
        ("gps", "Навигация при сбоях GPS"),
        ("pipeline", "Единый конвейер"),
        ("train", "Обучение детектора"),
        ("evaluate", "Оценка качества детектора"),
        ("video", "Обработка видео"),
    ]
    STATUSES = [("queued", "в очереди"), ("running", "выполняется"), ("done", "готово"), ("failed", "ошибка")]

    # вид запуска и его параметры
    kind = models.CharField("Вид", max_length=20, choices=KINDS)
    title = models.CharField("Название", max_length=200)
    params_json = models.TextField(default="{}")     # параметры запуска
    result_json = models.TextField(default="{}")     # результат: таблицы и пути к картинкам
    # состояние: в очереди, выполняется, готово, ошибка
    status = models.CharField("Состояние", max_length=20, choices=STATUSES, default="queued")
    log = models.TextField(blank=True)               # сообщение об ошибке, если она была
    created = models.DateTimeField(auto_now_add=True)
    finished = models.DateTimeField(null=True, blank=True)

    # параметры и результат хранятся как текст JSON и превращаются обратно в словари
    def params(self):
        return json.loads(self.params_json)

    def result(self):
        return json.loads(self.result_json)

    class Meta:
        verbose_name = "эксперимент"
        verbose_name_plural = "Эксперименты"
