# One image, three roles (see docker-compose.yml):
#   api      -> python -m uvicorn app.main:app      (default CMD; also used by render.yaml)
#   trainer  -> python -m mlops.train
#   mlflow   -> mlflow server ...
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    GIT_PYTHON_REFRESH=quiet

WORKDIR /app

# Dependencies first -> cached layer unless requirements.txt changes
COPY requirements.txt .
RUN python -m pip install -r requirements.txt

# Application code
COPY app/ app/
COPY llmops/ llmops/
COPY mlops/ mlops/
COPY prompts/ prompts/
COPY docs/ docs/

# Non-root user; writable dirs for logs, models and the MLflow store
RUN useradd --create-home --uid 1000 appuser \
 && mkdir -p mlops/logs mlops/model llmops/logs /mlflow \
 && chown -R appuser:appuser /app /mlflow
USER appuser

EXPOSE 8000
# Shell form so $PORT is expanded: cloud hosts (Render) inject PORT; locally it falls back to 8000.
CMD ["sh", "-c", "exec python -m uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
