"""формы страниц"""
from django import forms

from .models import Detection, ModelVersion

# сценарии сбоя GPS на выбор
SCENARIOS = [
    ("nominal", "GPS исправен"),
    ("outage", "Отключение GPS"),
    ("jump", "Скачок координат"),
    ("noise", "Повышенный шум"),
]


class ModelVersionForm(forms.ModelForm):
    """загрузка версии модели. Показатели можно ввести вручную или взять из JSON-файла"""

    # показатели можно не вводить вручную, а загрузить файлом из Colab
    metrics_file = forms.FileField(
        label="Файл показателей из Colab (model1.json, model2.json)", required=False
    )

    class Meta:
        model = ModelVersion
        # поля формы берутся из таблицы ModelVersion
        fields = ["name", "weights", "description", "epochs", "precision", "recall", "map50", "map50_95"]


class DetectionForm(forms.ModelForm):
    class Meta:
        model = Detection
        fields = ["image", "model_version"]


class DataForm(forms.Form):
    """подключение файла датасета: загрузка через браузер или путь на этом компьютере"""

    # архив можно загрузить через браузер или указать путь на диске
    archive = forms.FileField(label="Архив датасета (zip)", required=False)
    path = forms.CharField(label="или путь к архиву на этом компьютере", required=False)


class GpsForm(forms.Form):
    drive = forms.ChoiceField(label="Заезд")
    max_frames = forms.IntegerField(label="Сколько кадров обработать", initial=300, min_value=50)
    sigma = forms.FloatField(label="Шум GPS, м", initial=1.0, min_value=0.1)


class PipelineForm(forms.Form):
    drive = forms.ChoiceField(label="Заезд")
    model_version = forms.ModelChoiceField(label="Версия модели", queryset=ModelVersion.objects.all())
    scenario = forms.ChoiceField(label="Сценарий GPS", choices=SCENARIOS)
    max_frames = forms.IntegerField(label="Сколько кадров обработать", initial=150, min_value=30)


class TrainForm(forms.Form):
    name = forms.CharField(label="Название новой версии", initial="yolo11n-web")
    base_weights = forms.ChoiceField(
        label="Исходная модель", choices=[("yolo11n.pt", "YOLO11n"), ("yolo11s.pt", "YOLO11s")]
    )
    epochs = forms.IntegerField(label="Эпох", initial=1, min_value=1)
    imgsz = forms.IntegerField(label="Размер кадра", initial=320, min_value=160)
    # на компьютере без видеокарты обучать можно только на малой части данных
    fraction = forms.FloatField(label="Доля обучающих данных (0–1)", initial=0.05, min_value=0.01, max_value=1.0)


class VideoForm(forms.Form):
    video = forms.FileField(label="Видео (mp4, avi, mov)")
    model_version = forms.ModelChoiceField(label="Версия модели", queryset=ModelVersion.objects.all())
    # на компьютере без видеокарты длинное видео обрабатывается долго
    max_frames = forms.IntegerField(label="Сколько кадров обработать", initial=300, min_value=10)


class EvaluateForm(forms.Form):
    model_version = forms.ModelChoiceField(label="Версия модели", queryset=ModelVersion.objects.all())
    images = forms.IntegerField(label="Сколько кадров проверочной выборки взять", initial=100, min_value=10)
