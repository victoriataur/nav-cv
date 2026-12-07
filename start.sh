#!/bin/sh
# Запуск сайта на хостинге.
cd webapp
# секретный ключ: из настроек пространства, а если его нет — случайный при каждом запуске
export DJANGO_SECRET_KEY="${DJANGO_SECRET_KEY:-$(python -c 'import secrets; print(secrets.token_urlsafe(50))')}"
# база данных: если внешний сервер не задан (NAV_DB_HOST), запускается PostgreSQL в контейнере
if [ -z "$NAV_DB_HOST" ]; then
    export NAV_DB_PASSWORD="${NAV_DB_PASSWORD:-$(python -c 'import secrets; print(secrets.token_urlsafe(16))')}"
    PGBIN=$(ls -d /usr/lib/postgresql/*/bin | head -1)
    PGDATA=/tmp/pgdata
    echo "$NAV_DB_PASSWORD" > /tmp/pgpass
    "$PGBIN/initdb" -D "$PGDATA" -U postgres --auth=md5 --pwfile=/tmp/pgpass -E UTF8 > /dev/null
    rm /tmp/pgpass
    "$PGBIN/pg_ctl" -D "$PGDATA" -l /tmp/pg.log -o "-p 5432 -k /tmp -c listen_addresses=127.0.0.1" -w start
fi
python manage.py create_db
# таблицы создаются заново и в них добавляется обученная модель
python manage.py migrate --noinput
# оформление панели администратора
python manage.py collectstatic --noinput
# пользователи с ролями и обученные модели
python manage.py prepare_demo
# веб-сервер: один процесс, несколько потоков (расчёты идут в фоне внутри процесса)
exec gunicorn webapp.wsgi --bind 0.0.0.0:7860 --workers 1 --threads 4 --timeout 600
