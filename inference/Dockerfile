FROM docker.io/library/python:3.12.16-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY inference/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY train/resnet.py ./train/resnet.py
COPY inference/app.py ./inference/app.py
