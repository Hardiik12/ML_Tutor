FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY services/mod2_transformers/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY shared ./shared
COPY services/mod2_transformers ./services/mod2_transformers

EXPOSE 8003
CMD ["uvicorn", "services.mod2_transformers.main:app", "--host", "0.0.0.0", "--port", "8003"]
