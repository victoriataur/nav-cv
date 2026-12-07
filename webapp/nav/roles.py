"""роли пользователей и проверка прав. Гость          — без входа: смотрит главную, модели, результаты экспериментов и детекций. Исследователь  — группа «Исследователь»: применяет модель к изображениям и видео, запускает эксперименты с навигацией, конвейер и оценку детектора. Администратор  — сотрудник (is_staff): всё, что может исследователь, а также подключает данные, добавляет версии модели, обучает детектор и управляет пользователями в панели администратора"""
from django.shortcuts import redirect, render

RESEARCHER_GROUP = "Исследователь"


def is_admin(user):
    return user.is_authenticated and user.is_staff


def is_researcher(user):
    # администратор тоже может всё, что может исследователь
    return is_admin(user) or (user.is_authenticated and user.groups.filter(name=RESEARCHER_GROUP).exists())


def role_name(user):
    if is_admin(user):
        return "Администратор"
    if is_researcher(user):
        return "Исследователь"
    return "Гость"


def check_role(request, check):
    """если прав не хватает — ответ: вход на сайт или страница «нет доступа». Иначе None"""
    if check(request.user):
        return None
    # гость отправляется на страницу входа и потом возвращается обратно
    if not request.user.is_authenticated:
        return redirect(f"/login/?next={request.path}")
    return render(request, "nav/forbidden.html", status=403)
