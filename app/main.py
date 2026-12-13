"""Food-101 classifier service (FA23-BCS-101).

GET  /accuracy -> metrics of the model that is packaged in this image (from metrics.json)
POST /predict  -> multipart field "image" -> {"label": ..., "confidence": ...}
Preprocessing is identical to the test evaluation in kaggle/train.py
(resize shorter side 256, center crop 224, ImageNet normalisation).
"""
import io, json, os

import torch, torchvision
import torchvision.transforms as T
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

MODEL_DIR = os.environ.get("MODEL_DIR", "/app/model")
FIELDS = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))

ckpt = torch.load(os.path.join(MODEL_DIR, "model.pt"), map_location="cpu", weights_only=True)
CLASSES = ckpt["classes"]
model = torchvision.models.resnet50()
model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model.eval()
with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
    METRICS = json.load(f)

PREP = T.Compose([T.Resize(ckpt["eval_resize"]), T.CenterCrop(ckpt["eval_crop"]), T.PILToTensor()])
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255

app = FastAPI(title="Food-101 classifier - FA23-BCS-101", version=str(METRICS.get("model_version")))


@app.get("/")
def root():
    return {"service": "food-101 classifier", "student_id": METRICS["student_id"],
            "model_version": METRICS["model_version"], "endpoints": ["GET /accuracy", "POST /predict (field 'image')"]}


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in FIELDS}


@app.post("/predict")
def predict(image: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(image.file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="field 'image' must be an image file")
    x = (PREP(img).unsqueeze(0).float() - MEAN) / STD
    with torch.inference_mode():
        p = torch.softmax(model(x), dim=1)[0]
    conf, idx = p.max(0)
    return {"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)}


@app.get("/health")
def health():
    return {"status": "ok"}
