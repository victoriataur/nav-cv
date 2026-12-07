"""подготовка сайта к показу: пользователи с ролями и обученные модели из папки weights/. На хостинге выполняется при каждом старте, потому что база данных там создаётся заново после перезапуска"""
import json
import os
import shutil
from pathlib import Path

from django.conf import settings
from django.contrib.auth.models import Group, User
from django.core.management.base import BaseCommand

from nav.models import ModelVersion
from nav.roles import RESEARCHER_GROUP

# пользователи для показа: имя, переменная окружения с паролем, пароль на своём компьютере
DEMO_USERS = [
    ("admin", "NAV_ADMIN_PASSWORD", "admin-nav-2026"),
    ("researcher", "NAV_RESEARCHER_PASSWORD", "research-nav-2026"),
]


def read_info(weights):
    """описание модели из файла model1.json, model2.json... (создаёт ноутбук)"""
    info_path = weights.with_suffix(".json")
    return json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}


class Command(BaseCommand):
    help = "Создаёт пользователей с ролями и регистрирует веса weights/model1.pt, model2.pt..."

    def handle(self, *args, **options):
        self.create_users()
        # все файлы моделей по порядку версий
        files = sorted((Path(settings.PROJECT_ROOT) / "weights").glob("model*.pt"))
        if not files:
            self.stdout.write("В папке weights нет файлов model*.pt — модели не зарегистрированы.")
        for weights in files:
            self.register(weights)

    def create_users(self):
        """группа «Исследователь» и два пользователя: администратор и исследователь"""
        group, _ = Group.objects.get_or_create(name=RESEARCHER_GROUP)
        for username, env_name, local_password in DEMO_USERS:
            if User.objects.filter(username=username).exists():
                continue
            # на хостинге пароль берётся только из настроек, на своём компьютере — пароль для показа
            password = os.environ.get(env_name) or (None if settings.PRODUCTION else local_password)
            if not password:
                self.stdout.write(f"{username}: не создан — задайте пароль в переменной {env_name}.")
                continue
            if username == "admin":
                User.objects.create_superuser(username, password=password)
            else:
                User.objects.create_user(username, password=password).groups.add(group)
            self.stdout.write(f"{username}: пользователь создан.")

    def register(self, weights):
        info = read_info(weights)
        name = info.get("title", f"Детектор {weights.stem}")
        # уже зарегистрированная модель не добавляется второй раз
        if ModelVersion.objects.filter(name=name).exists():
            self.stdout.write(f"{name}: уже зарегистрирована.")
            return

        # файл весов копируется в папку загруженных моделей
        target = Path(settings.MEDIA_ROOT) / "models" / weights.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(weights, target)

        # показатели — из описания модели
        metrics = info.get("ultralytics", {})
        ModelVersion.objects.create(
            name=name,
            weights=f"models/{weights.name}",
            description=info.get("description", "Обучена в Google Colab"),
            epochs=info.get("epochs_done"),
            precision=metrics.get("precision"),
            recall=metrics.get("recall"),
            map50=metrics.get("mAP50"),
            map50_95=metrics.get("mAP50_95"),
        )
        self.stdout.write(f"{name}: зарегистрирована.")
