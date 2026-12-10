FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e '.[api,pdf]'
COPY configs ./configs
COPY data ./data
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]

