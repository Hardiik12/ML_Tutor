FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY services/mod1_multimodal/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY shared ./shared
COPY services/mod1_multimodal ./services/mod1_multimodal
COPY services/mod2_transformers/datasets/classifier_dataset.jsonl ./services/mod2_transformers/datasets/classifier_dataset.jsonl

EXPOSE 8002
CMD ["uvicorn", "services.mod1_multimodal.main:app", "--host", "0.0.0.0", "--port", "8002"]
