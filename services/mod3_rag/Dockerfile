FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY services/mod3_rag/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY shared ./shared
COPY services/mod3_rag ./services/mod3_rag

EXPOSE 8004
CMD ["uvicorn", "services.mod3_rag.main:app", "--host", "0.0.0.0", "--port", "8004"]
