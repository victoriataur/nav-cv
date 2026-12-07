"""адреса страниц приложения"""
from django.conf import settings
from django.contrib import admin
from django.contrib.auth import views as auth_views
from django.urls import include, path, re_path
from django.views.static import serve

urlpatterns = [
    path("", include("nav.urls")),
    # вход и выход пользователя
    path("login/", auth_views.LoginView.as_view(template_name="nav/login.html"), name="login"),
    path("logout/", auth_views.LogoutView.as_view(), name="logout"),
    # панель администратора: пользователи, роли, записи базы данных
    path("admin/", admin.site.urls),
    # загруженные файлы и результаты (картинки, видео) отдаёт само приложение —
    # и на своём компьютере, и на хостинге
    re_path(r"^media/(?P<path>.*)$", serve, {"document_root": settings.MEDIA_ROOT}),
]

# на хостинге оформление панели администратора тоже отдаёт приложение
if not settings.DEBUG:
    urlpatterns.append(re_path(r"^static/(?P<path>.*)$", serve, {"document_root": settings.STATIC_ROOT}))
