# Структура файлов

```
main.py                              точка входа: веб-приложение и команды reference, vo, vo-compare, gps, vo-mask, run, optimize, speed, timing, dataset
requirements.txt                     зависимости
README.md
.gitignore
configs/default.yaml                 пути, заезды, параметры одометрии
navcore/config.py                    загрузка конфигурации, значения по умолчанию
navcore/kitti.py                     данные KITTI: скачивание, чтение GPS/IMU, перевод в метры, заезд, файл датасета
navcore/odometry.py                  одометрия: своё сопоставление ORB, optical flow, свой 8-точечный RANSAC, оценка поворота (Кабш), шаг и траектория
navcore/gps.py                       имитатор измерений GPS со сбоями, монитор качества (порог хи-квадрат, состояние сигнала)
navcore/fusion.py                    свой расширенный фильтр Калмана, начальная выставка, три способа оценки положения, эксперимент
navcore/detection.py                 детектор: подготовка KITTI Object, применение YOLO, дообучение с продолжением, оценка
navcore/tracker.py                   трекер: фильтр Калмана для рамки, сопоставление по IoU в два этапа
navcore/metrics.py                   длина пути, выравнивание Умеямы, ATE, RPE, свои IoU, Precision, Recall, AP, mAP
navcore/plots.py                     графики траектории, скорости, ошибки, сценариев GPS, рамки на кадре, кадр итогового видео
navcore/pipeline.py                  единый конвейер: одометрия, фильтр Калмана, детектор, трекер, видео
notebooks/nav_cv.ipynb               ноутбук Colab: данные, одометрия, сбои GPS, детектор, конвейер, оптимизация
tests/conftest.py                    синтетический заезд в формате KITTI
tests/test_unit.py                   модульные тесты: данные, одометрия, фильтр, монитор, метрики, трекер
tests/test_integration.py            интеграционные: одометрия на синтетическом заезде, фильтр при сбоях GPS, конвейер
tests/test_performance.py            тесты производительности: RANSAC, шаг фильтра, трекер
webapp/manage.py                     запуск команд Django
webapp/webapp/settings.py, urls.py   настройки и адреса
webapp/webapp/wsgi.py                запуск на хостинге (gunicorn)
webapp/nav/models.py                 таблицы: версии модели, детекции, эксперименты
webapp/nav/migrations/               создание и изменение таблиц базы данных
webapp/nav/forms.py                  формы страниц
webapp/nav/services.py               связь с navcore: детекция и запуск экспериментов в фоне
webapp/nav/views.py, urls.py         страницы
webapp/nav/roles.py                  роли пользователей и проверка прав
webapp/nav/admin.py                  таблицы в панели администратора /admin/
webapp/nav/context.py                состояние системы и роль пользователя в меню
webapp/nav/management/commands/create_db.py     создание базы данных PostgreSQL
webapp/nav/management/commands/prepare_demo.py  пользователи с ролями и модели из weights/
webapp/nav/templates/nav/            шаблоны страниц (в том числе вход и «нет доступа»)
webapp/nav/tests.py                  функциональные тесты веб-приложения и тесты ролей
Dockerfile, start.sh, .dockerignore  размещение на хостинге Hugging Face Spaces
start_site.bat                       запуск сайта двойным щелчком (Windows)
weights/                             веса моделей: model1.pt, model2.pt и описания model1.json, model2.json
docs/                                архитектура, структура файлов, журнал экспериментов
```

