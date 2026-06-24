FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements.txt
COPY fleetsentinel ./fleetsentinel
COPY configs ./configs
EXPOSE 8002
ENV FLEETSENTINEL_CONFIG=configs/default.yaml
CMD ["uvicorn", "fleetsentinel.serve:app", "--host", "0.0.0.0", "--port", "8002"]
