"""страницы веб-приложения"""
import json
from pathlib import Path

from django.conf import settings
from django.http import Http404, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render

from . import services
from .forms import DataForm, DetectionForm, EvaluateForm, GpsForm, ModelVersionForm, PipelineForm, TrainForm, VideoForm
from .models import Detection, Experiment, ModelVersion
from .roles import check_role, is_admin, is_researcher

# какие запуски доступны исследователю, обучение доступно только администратору
RESEARCHER_KINDS = ("gps", "pipeline", "evaluate", "video")


def home(request):
    """главная: что есть в системе"""
    context = {
        "drives": services.available_drives(),
        "models_count": ModelVersion.objects.count(),
        "detections_count": Detection.objects.count(),
        "experiments": Experiment.objects.order_by("-created")[:5],
    }
    return render(request, "nav/home.html", context)


def data(request):
    """данные: какие заезды доступны и подключение файла датасета"""
    message = ""
    # подключать данные может только администратор
    if request.method == "POST" and (denied := check_role(request, is_admin)):
        return denied
    # форма отправлена — подключаем архив
    form = DataForm(request.POST or None, request.FILES or None)
    if request.method == "POST" and form.is_valid():
        archive = form.cleaned_data["archive"]
        path = form.cleaned_data["path"]
        if archive:
            # загруженный файл сохраняется на диск и распаковывается
            target = Path(settings.MEDIA_ROOT) / "uploads" / archive.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "wb") as file:
                for chunk in archive.chunks():
                    file.write(chunk)
            path = str(target)
        # распаковка архива в папку данных
        if path and Path(path).exists():
            drives = services.connect_dataset(path)
            message = "Подключены заезды: " + ", ".join(drives)
        else:
            message = "Укажите архив или существующий путь к нему."
    detector_data = (Path(settings.DETECTOR_DATA_ROOT) / "dataset.yaml").exists()
    context = {"form": form, "message": message, "drives": services.available_drives(),
               "data_root": settings.NAV_DATA_ROOT, "detector_data": detector_data,
               "detector_root": settings.DETECTOR_DATA_ROOT}
    return render(request, "nav/data.html", context)


def models_page(request):
    """версии модели: загрузка новой и таблица сравнения"""
    # добавлять версии может только администратор
    if request.method == "POST" and (denied := check_role(request, is_admin)):
        return denied
    # сохранение новой версии модели
    form = ModelVersionForm(request.POST or None, request.FILES or None)
    if request.method == "POST" and form.is_valid():
        # запись ещё не сохраняется: сначала дополняем показатели из файла
        version = form.save(commit=False)
        metrics_file = form.cleaned_data["metrics_file"]
        if metrics_file:
            # показатели из файла, который создаёт ноутбук обучения
            info = json.load(metrics_file)
            official = info.get("ultralytics", {})
            version.epochs = version.epochs or info.get("epochs_done")
            version.precision = version.precision or official.get("precision")
            version.recall = version.recall or official.get("recall")
            version.map50 = version.map50 or official.get("mAP50")
            version.map50_95 = version.map50_95 or official.get("mAP50_95")
        version.save()
        return redirect("models")
    # таблица всех версий
    versions = list(ModelVersion.objects.order_by("created"))
    # лучшая версия по mAP50-95 выделяется в таблице
    scored = [v for v in versions if v.map50_95 is not None]
    best = max(scored, key=lambda v: v.map50_95).id if scored else None
    return render(request, "nav/models.html", {"form": form, "versions": versions, "best": best})


def detect(request):
    """применение модели к новому изображению"""
    error = ""
    # применять модель может исследователь или администратор
    if request.method == "POST" and (denied := check_role(request, is_researcher)):
        return denied
    # изображение загружено, запускаем модель
    form = DetectionForm(request.POST or None, request.FILES or None)
    if request.method == "POST" and form.is_valid():
        detection = form.save()
        try:
            services.run_detection(detection)
            return redirect("detection", detection_id=detection.id)
        except Exception as problem:
            # файл не является изображением - запись удаляется, показывается ошибка
            detection.delete()
            error = str(problem)
    recent = Detection.objects.exclude(result_image="").order_by("-created")[:6]
    return render(request, "nav/detect.html", {"form": form, "recent": recent, "error": error})


def detection(request, detection_id):
    """результат детекции: картинка с рамками и таблица объектов"""
    item = get_object_or_404(Detection, id=detection_id)
    return render(request, "nav/detection.html", {"item": item, "objects": item.objects_list()})


def experiments(request):
    """список всех запусков"""
    items = Experiment.objects.order_by("-created")
    return render(request, "nav/experiments.html", {"items": items})


def experiment(request, experiment_id):
    """страница запуска: состояние, параметры и результат"""
    item = get_object_or_404(Experiment, id=experiment_id)
    context = {"item": item, "params": item.params(), "result": item.result(),
               "running": item.status in ("queued", "running")}
    return render(request, "nav/experiment.html", context)


def navigator(request, experiment_id=None):
    """просмотр поездки как в навигаторе: карта, кадр камеры, состояние GPS"""
    if experiment_id is None:
        # без номера открывается последний готовый эксперимент «Единый конвейер»
        for item in Experiment.objects.filter(kind="pipeline", status="done").order_by("-created"):
            if services.has_navigator(item):
                return redirect("navigator_experiment", experiment_id=item.id)
        return render(request, "nav/navigator.html", {"item": None})
    item = get_object_or_404(Experiment, id=experiment_id)
    if not services.has_navigator(item):
        raise Http404("Для этого запуска нет данных поездки")
    return render(request, "nav/navigator.html", {"item": item, "data": services.navigator_data(item)})


def navigator_frame(request, experiment_id, index):
    """кадр камеры для страницы «Навигатор»"""
    item = get_object_or_404(Experiment, id=experiment_id)
    if not services.has_navigator(item) or index >= len(services.get_drive(item.params()["drive"])):
        raise Http404("Кадр не найден")
    response = HttpResponse(services.navigator_frame(item, index), content_type="image/jpeg")
    response["Cache-Control"] = "max-age=86400"
    return response


def new_experiment(request, kind):
    """форма запуска этапа обработки. kind: gps, pipeline, train или evaluate"""
    # у каждого вида запуска своя форма
    forms = {"gps": GpsForm, "pipeline": PipelineForm, "train": TrainForm, "evaluate": EvaluateForm,
             "video": VideoForm}
    titles = dict(Experiment.KINDS)
    if kind not in forms:
        return redirect("experiments")
    # права: исследователь - эксперименты и видео, администратор - ещё и обучение
    check = is_researcher if kind in RESEARCHER_KINDS else is_admin
    if denied := check_role(request, check):
        return denied

    form = forms[kind](request.POST or None, request.FILES or None)
    # список заездов тот, что есть на компьютере
    if "drive" in form.fields:
        form.fields["drive"].choices = [(d, d) for d in services.available_drives()]

    if request.method == "POST" and form.is_valid():
        # проверенные значения формы становятся параметрами запуска
        params = dict(form.cleaned_data)
        # в параметрах хранится номер версии модели, а не сам объект
        if "model_version" in params:
            params["model_version"] = params["model_version"].id
        # загруженное видео сохраняется на диск, в параметрах остаётся путь к нему
        if "video" in params:
            upload = params.pop("video")
            target = Path(settings.MEDIA_ROOT) / "uploads" / upload.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "wb") as file:
                for chunk in upload.chunks():
                    file.write(chunk)
            params["video_path"] = str(target)
        # запуск в фоне и переход на страницу запуска
        item = services.start_experiment(kind, titles[kind], params)
        return redirect("experiment", experiment_id=item.id)
    return render(request, "nav/new_experiment.html", {"form": form, "title": titles[kind], "kind": kind})
