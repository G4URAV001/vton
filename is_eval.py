import os
import numpy as np
import torch
from torchvision import models, transforms
from PIL import Image
from torch.nn import functional as F

output_dir = "resource/demo/output/vitonhd-512/unpaired"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Preprocessing for InceptionV3
preprocess = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load InceptionV3
inception = models.inception_v3(pretrained=True, transform_input=False).to(device)
inception.eval()

def get_pred(imgs):
    preds = []
    with torch.no_grad():
        for img in imgs:
            img = preprocess(img).unsqueeze(0).to(device)
            pred = inception(img)
            preds.append(F.softmax(pred, dim=1).cpu().numpy())
    return np.vstack(preds)

# Load images
images = []
for fname in os.listdir(output_dir):
    if fname.endswith(".png") or fname.endswith(".jpg"):
        img = Image.open(os.path.join(output_dir, fname)).convert("RGB")
        images.append(img)

# Get predictions
preds = get_pred(images)

# Compute IS
split = 10
N = preds.shape[0]
scores = []
for k in range(split):
    part = preds[k * N // split: (k + 1) * N // split, :]
    py = np.mean(part, axis=0)
    scores.append(np.exp(np.mean([F.kl_div(torch.log(torch.tensor(p)), torch.tensor(py), reduction='sum').item() for p in part])))
print(f"Inception Score: {np.mean(scores):.4f} ± {np.std(scores):.4f}")