"""функциональные тесты веб-приложения: страницы открываются, формы работают. Нейросеть в тестах не запускается, детектор заменяется простой заглушкой, поэтому тесты идут быстро и не требуют файла весов"""
import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from django.conf import settings
from django.contrib.auth.models import Group, User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings

sys.path.insert(0, str(settings.PROJECT_ROOT))
from tests.conftest import DRIVE, N_FRAMES, build_fake_kitti  # noqa: E402

from . import services  # noqa: E402
from .models import Detection, Experiment, ModelVersion  # noqa: E402
from .roles import RESEARCHER_GROUP  # noqa: E402


class FakeDetector:
    """заглушка детектора: на каждом кадре «находит» один автомобиль"""

    def detect(self, images, conf=None):
        return [{"boxes": [[10.0, 10.0, 60.0, 30.0]], "scores": [0.9], "labels": ["Car"]} for _ in images]

    def detect_many(self, images, batch=16, conf=None, progress=None):
        return self.detect(images)


def png_bytes():
    """небольшое изображение в формате PNG"""
    ok, data = cv2.imencode(".png", np.full((60, 120, 3), 128, np.uint8))
    return data.tobytes()


class WebAppTests(TestCase):
    def setUp(self):
        # временные папки для файлов и синтетический заезд KITTI
        self.folder = Path(tempfile.mkdtemp())
        data_root = build_fake_kitti(self.folder / "data")
        self.settings_override = override_settings(MEDIA_ROOT=self.folder / "media", NAV_DATA_ROOT=data_root)
        self.settings_override.enable()
        services._detectors.clear()
        # проверяет работу сайта от имени администратора
        self.client = Client()
        self.client.force_login(User.objects.create_superuser("admin", password="test-password"))

    def tearDown(self):
        self.settings_override.disable()
        shutil.rmtree(self.folder, ignore_errors=True)

    def add_model(self, name="версия 1", map50_95=0.7):
        return self.client.post("/models/", {
            "name": name, "weights": SimpleUploadedFile("model.pt", b"weights"), "map50_95": map50_95})

    # страницы

    def test_pages_open(self):
        for address in ("/", "/data/", "/models/", "/detect/", "/experiments/",
                        "/experiments/new/gps/", "/experiments/new/pipeline/",
                        "/experiments/new/train/", "/experiments/new/evaluate/", "/experiments/new/video/"):
            self.assertEqual(self.client.get(address).status_code, 200, address)

    # версии модели

    def test_model_upload_with_metrics_file(self):
        metrics = {"epochs_done": 30, "ultralytics": {"precision": 0.93, "recall": 0.89, "mAP50": 0.95, "mAP50_95": 0.74}}
        response = self.client.post("/models/", {
            "name": "из Colab", "weights": SimpleUploadedFile("model.pt", b"weights"),
            "metrics_file": SimpleUploadedFile("metrics.json", json.dumps(metrics).encode())})
        self.assertEqual(response.status_code, 302)
        version = ModelVersion.objects.get()
        self.assertEqual((version.epochs, version.map50, version.map50_95), (30, 0.95, 0.74))
        self.assertTrue(Path(version.weights.path).exists())

    # применение модели

    def test_detection_on_uploaded_image(self):
        self.add_model()
        version = ModelVersion.objects.get()
        with mock.patch.object(services, "get_detector", return_value=FakeDetector()):
            response = self.client.post("/detect/", {
                "model_version": version.id, "image": SimpleUploadedFile("frame.png", png_bytes())})
        item = Detection.objects.get()
        self.assertRedirects(response, f"/detect/{item.id}/")
        self.assertEqual(item.objects_list()[0]["label"], "Car")
        self.assertTrue((Path(settings.MEDIA_ROOT) / item.result_image).exists())
        self.assertContains(self.client.get(f"/detect/{item.id}/"), "Car")

    # эксперименты

    def test_gps_experiment_runs_on_drive(self):
        """настоящий расчёт на синтетическом заезде: одометрия, сбои GPS, фильтр"""
        item = services.start_experiment("gps", "GPS", {"drive": DRIVE, "max_frames": N_FRAMES, "sigma": 1.0},
                                         background=False)
        item.refresh_from_db()
        self.assertEqual(item.status, "done", item.log)
        result = item.result()
        self.assertEqual(len(result["rows"]), 4 * 3)                 # 4 сценария, 3 способа
        for image in result["images"]:
            self.assertTrue((Path(settings.MEDIA_ROOT) / image).exists())
        self.assertContains(self.client.get(f"/experiments/{item.id}/"), "фьюжн")

    def test_pipeline_experiment_runs_on_drive(self):
        self.add_model()
        version = ModelVersion.objects.get()
        params = {"drive": DRIVE, "model_version": version.id, "scenario": "outage", "max_frames": N_FRAMES}
        with mock.patch.object(services, "get_detector", return_value=FakeDetector()):
            item = services.start_experiment("pipeline", "Конвейер", params, background=False)
        item.refresh_from_db()
        self.assertEqual(item.status, "done", item.log)
        self.assertEqual(item.result()["summary"]["frames"], N_FRAMES)
        self.assertContains(self.client.get(f"/experiments/{item.id}/"), "Скачать видео")
      def test_navigator_shows_trip(self):
        """навигатор: страница поездки с траекториями на карте и кадры камеры"""
        self.assertContains(self.client.get("/navigator/"), "Пока нет готового эксперимента")
        self.add_model()
        params = {"drive": DRIVE, "model_version": ModelVersion.objects.get().id, "scenario": "outage",
                  "max_frames": N_FRAMES}
        with mock.patch.object(services, "get_detector", return_value=FakeDetector()):
            item = services.start_experiment("pipeline", "Конвейер", params, background=False)
        # без номера открывается последний эксперимент
        self.assertRedirects(self.client.get("/navigator/"), f"/navigator/{item.id}/")
        response = self.client.get(f"/navigator/{item.id}/")
        self.assertContains(response, "nav-data")
        data = response.context["data"]
        self.assertEqual(len(data["estimate"]), N_FRAMES)
        self.assertEqual(len(data["status"]), N_FRAMES)
        # GPS приходит раз в секунду, а на 2-й секунде он отключён сценарием
        self.assertEqual(data["gps_frames"], [0, 10, 30])
        frame = self.client.get(f"/navigator/{item.id}/frame/0/")
        self.assertEqual(frame["Content-Type"], "image/jpeg")
        self.assertEqual(self.client.get(f"/navigator/{item.id}/frame/{N_FRAMES}/").status_code, 404)   

    def make_video(self, frames=12):
        """короткое видео: серый фон с движущимся прямоугольником"""
        path = self.folder / "clip.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
        for i in range(frames):
            frame = np.full((120, 160, 3), 128, np.uint8)
            cv2.rectangle(frame, (10 + i, 10), (60 + i, 30), (0, 0, 255), -1)
            writer.write(frame)
        writer.release()
        return path

    def test_video_upload_and_processing(self):
        self.add_model()
        version = ModelVersion.objects.get()
        clip = self.make_video()
        with mock.patch.object(services, "get_detector", return_value=FakeDetector()), \
                mock.patch.object(services.threading, "Thread") as thread:
            response = self.client.post("/experiments/new/video/", {
                "model_version": version.id, "max_frames": 100,
                "video": SimpleUploadedFile("clip.mp4", clip.read_bytes())})
            item = Experiment.objects.get()
            self.assertRedirects(response, f"/experiments/{item.id}/")
            self.assertTrue(Path(item.params()["video_path"]).exists())
            thread.assert_called_once()
            # расчёт запускается в этом же потоке, чтобы дождаться результата
            services.run_experiment(item.id)
        item.refresh_from_db()
        self.assertEqual(item.status, "done", item.log)
        summary = item.result()["summary"]
        self.assertEqual(summary["frames"], 12)
        self.assertEqual(summary["tracks_total"], 1)
        self.assertTrue((Path(settings.MEDIA_ROOT) / item.result()["video"]).stat().st_size > 0)
        self.assertContains(self.client.get(f"/experiments/{item.id}/"), "Скачать видео с рамками")

    def test_form_rejects_bad_values(self):
        self.client.post("/experiments/new/gps/", {"drive": DRIVE, "max_frames": 5, "sigma": 1.0})
        self.assertEqual(Experiment.objects.count(), 0)


class RoleTests(TestCase):
    """разграничение прав: гость, исследователь, администратор"""

    def setUp(self):
        # исследователь — участник группы «Исследователь»
        researcher = User.objects.create_user("researcher", password="test-password")
        researcher.groups.add(Group.objects.create(name=RESEARCHER_GROUP))
        self.guest = Client()
        self.researcher = Client()
        self.researcher.force_login(researcher)

    def test_guest_is_sent_to_login(self):
        response = self.guest.get("/experiments/new/gps/")
        self.assertRedirects(response, "/login/?next=/experiments/new/gps/", fetch_redirect_response=False)
        # отправка формы без входа тоже ведёт на вход
        self.assertEqual(self.guest.post("/detect/", {}).status_code, 302)

    def test_researcher_runs_experiments_but_not_training(self):
        self.assertEqual(self.researcher.get("/experiments/new/gps/").status_code, 200)
        self.assertEqual(self.researcher.get("/experiments/new/video/").status_code, 200)
        self.assertEqual(self.researcher.get("/experiments/new/train/").status_code, 403)

    def test_researcher_cannot_add_model(self):
        response = self.researcher.post("/models/", {"name": "чужая версия"})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(ModelVersion.objects.count(), 0)

    def test_login_with_password(self):
        response = self.guest.post("/login/", {"username": "researcher", "password": "test-password"})
        self.assertRedirects(response, "/", fetch_redirect_response=False)
        self.assertContains(self.guest.get("/"), "Исследователь")
