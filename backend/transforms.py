# backend/transforms.py
import albumentations as A
import numpy as np
import torch
from PIL import Image
from model import device

def preprocess_pil_image(pil_img: Image.Image, img_size=128):
    # albumentations expects numpy HWC uint8
    transform = A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    image = np.array(pil_img)  # H W C
    augmented = transform(image=image)
    out = augmented["image"].astype("float32")
    # HWC -> CHW
    out = np.transpose(out, (2,0,1))
    tensor = torch.from_numpy(out).unsqueeze(0)  # 1,C,H,W
    return tensor
