# Food-101 classifier API (FA23-BCS-101) - CPU inference with FastAPI
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MODEL_DIR=/app/model
WORKDIR /app
# heavy dependencies first so Jenkins rebuilds only the model layer
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0
COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ /app/
# model.pt + metrics.json written by the Kaggle training run (downloaded by Jenkins)
COPY model/model.pt model/metrics.json /app/model/
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=4)"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
