"""данные для блока состояния в меню: показываются на каждой странице"""
from .models import Experiment, ModelVersion
from .roles import is_admin, is_researcher, role_name
from .services import available_drives


def system_status(request):
    """реальное состояние системы: заезды, версии модели, запущенные расчёты"""
    return {
        "status_drives": len(available_drives()),
        "status_models": ModelVersion.objects.count(),
        "status_running": Experiment.objects.filter(status__in=("queued", "running")).count(),
        # роль пользователя: от неё зависит, какие формы показываются
        "role": role_name(request.user),
        "can_run": is_researcher(request.user),
        "can_admin": is_admin(request.user),
    }
