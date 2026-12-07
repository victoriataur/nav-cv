"""создаёт базу данных PostgreSQL, если её ещё нет. Сервер PostgreSQL должен быть установлен и запущен"""
import psycopg
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError


class Command(BaseCommand):
    help = "Создаёт базу данных PostgreSQL из настроек, если её нет"

    def handle(self, *args, **options):
        db = settings.DATABASES["default"]
        # подключаемся к служебной базе postgres, которая есть всегда
        try:
            connection = psycopg.connect(dbname="postgres", user=db["USER"], password=db["PASSWORD"],
                                         host=db["HOST"], port=db["PORT"], autocommit=True)
        except psycopg.OperationalError as problem:
            raise CommandError(f"Нет подключения к PostgreSQL ({db['HOST']}:{db['PORT']}). "
                               f"Проверьте, что сервер запущен и пароль верный. {problem}")
        # есть ли уже такая база
        with connection:
            exists = connection.execute("SELECT 1 FROM pg_database WHERE datname = %s", [db["NAME"]]).fetchone()
            if exists:
                self.stdout.write(f"База данных {db['NAME']} уже есть.")
            else:
                connection.execute(f'CREATE DATABASE "{db["NAME"]}" ENCODING \'UTF8\'')
                self.stdout.write(f"База данных {db['NAME']} создана.")
