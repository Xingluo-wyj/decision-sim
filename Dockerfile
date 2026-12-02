FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md conftest.py requirements-lock.txt ./
COPY simcore ./simcore
COPY apps ./apps
COPY tests ./tests

RUN pip install --no-cache-dir -r requirements-lock.txt \
 && pip install --no-cache-dir -e .

CMD ["python", "-m", "apps.delivery.run"]
