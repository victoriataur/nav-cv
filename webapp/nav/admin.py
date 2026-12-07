"""таблицы базы данных в панели администратора /admin/"""
from django.contrib import admin

from .models import Detection, Experiment, ModelVersion

# заголовок панели
admin.site.site_header = "GPS-NAV — администрирование"
admin.site.site_title = "GPS-NAV"


@admin.register(ModelVersion)
class ModelVersionAdmin(admin.ModelAdmin):
    list_display = ("name", "epochs", "map50", "map50_95", "app_map50", "created")


@admin.register(Experiment)
class ExperimentAdmin(admin.ModelAdmin):
    list_display = ("title", "kind", "status", "created")
    list_filter = ("kind", "status")


@admin.register(Detection)
class DetectionAdmin(admin.ModelAdmin):
    list_display = ("id", "model_version", "created")
