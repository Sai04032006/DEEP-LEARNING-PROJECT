# backend/app.py
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import torch
import torch.nn.functional as F
from model import ConvolutionalNN, load_model, load_classes
from transforms import preprocess_pil_image, device

app = FastAPI(title="Sea Animal Classifier")

# allow CORS from frontend dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],  # adjust if needed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# load model & classes at startup
# backend/app.py — replace the model loading section with the following

MODEL_PATH = "cnn_model.pth"   # ensure this file is in backend/
INPUT_SIZE = 128
CLASSES_FILE = "classes.txt"   # ensure this file exists in backend/

# load class names first (so we can pass num_classes to load_model)
classes = load_classes(CLASSES_FILE)
if classes is None:
    # fail fast with a clear message so you know what to fix
    raise RuntimeError(f"classes.txt not found or empty. Please create {CLASSES_FILE} with one class per line.")

num_classes = len(classes)
print("Loaded classes:", classes)
print("Inferred num_classes:", num_classes)

# now load the model with the correct number of classes
model = load_model(MODEL_PATH, num_classes=num_classes, input_size=INPUT_SIZE)
model.eval()


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type.split("/")[0] != "image":
        raise HTTPException(status_code=400, detail="Upload an image file.")

    data = await file.read()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail="Could not open image.") from e

    # Preprocess
    tensor = preprocess_pil_image(img, img_size=INPUT_SIZE)  # returns tensor shape (1,3,H,W)
    tensor = tensor.to(device)

    # Predict
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        idx = int(probs.argmax())
        conf = float(probs[idx])

    return {"class": classes[idx], "confidence": conf}
