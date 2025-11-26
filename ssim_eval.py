import os
from skimage.metrics import structural_similarity as ssim
from PIL import Image
import numpy as np

output_dir = "resource/demo/output/vitonhd-512/unpaired"
gt_dir = "resource/demo/gt/vitonhd-512/unpaired"

ssim_scores = []
for fname in os.listdir(output_dir):
    if not fname.endswith(".png") and not fname.endswith(".jpg"):
        continue
    out_img = np.array(Image.open(os.path.join(output_dir, fname)).convert("RGB"))
    gt_img = np.array(Image.open(os.path.join(gt_dir, fname)).convert("RGB"))
    score = ssim(out_img, gt_img, channel_axis=2, data_range=255)
    ssim_scores.append(score)
    print(f"{fname}: SSIM={score:.4f}")

print(f"Average SSIM: {np.mean(ssim_scores):.4f}")