FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY services/mod4_finetune/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY shared ./shared
COPY services/mod4_finetune ./services/mod4_finetune

EXPOSE 8005
CMD ["uvicorn", "services.mod4_finetune.main:app", "--host", "0.0.0.0", "--port", "8005"]
