# Контейнер для размещения веб-приложения на Hugging Face Spaces (бесплатный хостинг).
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

# Hugging Face запускает приложение от пользователя с номером 1000
RUN useradd -m -u 1000 user

# сервер базы данных PostgreSQL работает в том же контейнере
RUN apt-get update && apt-get install -y --no-install-recommends postgresql \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /home/user/app

# PyTorch в версии для процессора: на бесплатном хостинге нет видеокарты, а эта версия в разы меньше
COPY requirements.txt .
# OpenCV — в серверной версии без графического интерфейса: ей не нужны системные библиотеки экрана
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt gunicorn \
    && pip uninstall -y opencv-python \
    && pip install --no-cache-dir opencv-python-headless

# код проекта
COPY --chown=user . .

# демо-данные: заезды KITTI скачиваются при сборке (только левая камера и GPS/IMU)
ARG DEMO_DRIVES="0016 0027"
RUN for d in $DEMO_DRIVES; do \
      python -c "from navcore.kitti import ensure_drive; ensure_drive('data', '2011_09_30', '$d', parts=('image_02', 'oxts'))"; \
    done && chown -R user data

USER user
ENV NAV_PRODUCTION=1 PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["sh", "start.sh"]
