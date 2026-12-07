"""настройки веб-приложения"""
import os
import sys
from pathlib import Path

# папка webapp/ и корень проекта (там лежит пакет navcore)
BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent

# чтобы приложение могло импортировать navcore
sys.path.insert(0, str(PROJECT_ROOT))

# режим работы: на своём компьютере — отладка, на хостинге — рабочий режим
# (на хостинге задаётся переменная окружения NAV_PRODUCTION=1)
PRODUCTION = os.environ.get("NAV_PRODUCTION") == "1"
DEBUG = not PRODUCTION

# секретный ключ: на хостинге берётся из переменной окружения, на своём компьютере — учебный
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "local-demo-key-change-for-production")
ALLOWED_HOSTS = ["*"]

# хостинг Hugging Face Spaces работает по HTTPS и показывает сайт внутри своей страницы
if PRODUCTION:
    CSRF_TRUSTED_ORIGINS = ["https://*.hf.space", "https://huggingface.co"]
    CSRF_COOKIE_SECURE = True
    CSRF_COOKIE_SAMESITE = "None"
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")

INSTALLED_APPS = [
    "django.contrib.admin",          # панель администратора /admin/
    "django.contrib.auth",           # пользователи и группы (роли)
    "django.contrib.contenttypes",
    "django.contrib.sessions",       # вход на сайт запоминается в сессии
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "nav",
]

MIDDLEWARE = [
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
]

# страница входа и куда попадает пользователь после входа и выхода
LOGIN_URL = "login"
LOGIN_REDIRECT_URL = "home"
LOGOUT_REDIRECT_URL = "home"

ROOT_URLCONF = "webapp.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {"context_processors": ["django.template.context_processors.request",
                                           "django.contrib.auth.context_processors.auth",
                                           "django.contrib.messages.context_processors.messages",
                                           "nav.context.system_status"]},
    }
]

# база данных — PostgreSQL; параметры подключения можно задать переменными окружения
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": os.environ.get("NAV_DB_NAME", "gpsnav"),
        "USER": os.environ.get("NAV_DB_USER", "postgres"),
        "PASSWORD": os.environ.get("NAV_DB_PASSWORD", "postgres"),
        "HOST": os.environ.get("NAV_DB_HOST", "127.0.0.1"),
        "PORT": os.environ.get("NAV_DB_PORT", "5432"),
    }
}
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

LANGUAGE_CODE = "ru"
TIME_ZONE = "Europe/Moscow"
USE_TZ = True

# оформление панели администратора: собирается командой collectstatic
STATIC_URL = "/static/"
STATIC_ROOT = BASE_DIR / "static_files"

# загруженные файлы и результаты
MEDIA_URL = "/media/"
MEDIA_ROOT = BASE_DIR / "media"

# где лежат данные KITTI (заезды) и набор данных детектора
# (папки можно переопределить переменными окружения)
NAV_DATA_ROOT = Path(os.environ.get("NAV_DATA_ROOT", PROJECT_ROOT / "data"))
DETECTOR_DATA_ROOT = Path(os.environ.get("NAV_DETECTOR_DATA", PROJECT_ROOT / "data" / "det_data"))

# размер загружаемого файла не ограничиваем (веса модели — десятки мегабайт)
DATA_UPLOAD_MAX_MEMORY_SIZE = None
