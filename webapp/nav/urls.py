"""адреса страниц"""
from django.urls import path

from . import views

urlpatterns = [
    # адрес страницы -> функция, которая её показывает
    path("", views.home, name="home"),
    path("data/", views.data, name="data"),
    path("models/", views.models_page, name="models"),
    path("detect/", views.detect, name="detect"),
    path("detect/<int:detection_id>/", views.detection, name="detection"),
    path("experiments/", views.experiments, name="experiments"),
    path("experiments/<int:experiment_id>/", views.experiment, name="experiment"),
    path("experiments/new/<str:kind>/", views.new_experiment, name="new_experiment"),
    path("navigator/", views.navigator, name="navigator"),
    path("navigator/<int:experiment_id>/", views.navigator, name="navigator_experiment"),
    path("navigator/<int:experiment_id>/frame/<int:index>/", views.navigator_frame, name="navigator_frame"),
]
