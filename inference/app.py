import json
import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from PIL import Image

from train.resnet import build_resnet, make_transform, sha256_file

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("SOLAR_FINAL_MODEL", ROOT / "models/final_model"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    with (MODEL_DIR / "model.json").open() as stream:
        metadata = json.load(stream)
    checkpoint_path = MODEL_DIR / "best.pt"
    if sha256_file(checkpoint_path) != metadata["checkpoint_sha256"]:
        raise ValueError("Весам best.pt не соответствует SHA-256 в model.json")

    classes = metadata["classes"]
    preprocessing = metadata["preprocessing"]
    model = build_resnet(metadata["variant"], len(classes))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    app.state.model = model
    app.state.classes = classes
    app.state.transform = make_transform(preprocessing)
    app.state.image_size = tuple(preprocessing["size_width_height"])
    app.state.run_id = metadata["run_id"]
    yield


app = FastAPI(title="Диагностика солнечных модулей", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "run_id": app.state.run_id}


@app.post("/predict")
async def predict(request: Request):
    if not request.headers.get("content-type", "").lower().startswith("image/"):
        raise HTTPException(415, "Ожидается изображение с Content-Type image/*")

    content = await request.body()
    if not content:
        raise HTTPException(400, "Изображение пустое")

    width, height = app.state.image_size
    try:
        with Image.open(BytesIO(content)) as image:
            if image.size != (width, height):
                raise HTTPException(422, f"Размер изображения должен быть {width}×{height}")
            tensor = app.state.transform(image).unsqueeze(0)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise HTTPException(400, "Не удалось прочитать изображение") from error

    with torch.inference_mode():
        scores = app.state.model(tensor).softmax(dim=1)[0].tolist()
    probabilities = dict(zip(app.state.classes, scores))
    predicted = max(probabilities, key=probabilities.__getitem__)
    return {"class": predicted, "confidence": probabilities[predicted], "probabilities": probabilities}
