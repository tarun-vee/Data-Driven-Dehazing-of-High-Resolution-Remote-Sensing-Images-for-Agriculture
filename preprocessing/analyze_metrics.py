import os
import cv2  # pyrefly: ignore [missing-import]
import pandas as pd
import numpy as np
from dcp import apply_dcp
from clahe import apply_clahe
from skimage.metrics import peak_signal_noise_ratio as compute_psnr  # pyrefly: ignore [missing-import]
from skimage.metrics import structural_similarity as compute_ssim  # pyrefly: ignore [missing-import]

def analyze_5_samples():
    print("--- 5 Sample Metrics Analysis ---")
    df = pd.read_csv('metadata.csv')
    train_df = df[df['split'] == 'train']
    samples = train_df.sample(5, random_state=12) # different random state for variety
    
    kwargs = {'data_range': 1.0, 'channel_axis': 2}
    
    for i, (idx, row) in enumerate(samples.iterrows()):
        img_rel_path = row['image_name']
        img_full_path = os.path.join('dataset', img_rel_path)
        base_name = os.path.basename(img_rel_path)
        name_only, ext = os.path.splitext(base_name)
        hazy_path = os.path.join('outputs/hazy_images', f"{name_only}_hazy{ext}")
        
        orig_img = cv2.imread(img_full_path)
        orig_img = cv2.resize(orig_img, (128, 128))
        orig_img_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
        J = orig_img_rgb.astype(np.float32) / 255.0
        
        hazy_img = cv2.imread(hazy_path)
        hazy_img_rgb = cv2.cvtColor(hazy_img, cv2.COLOR_BGR2RGB)
        I = hazy_img_rgb.astype(np.float32) / 255.0
        
        D = apply_dcp(I)
        C = apply_clahe(D)
        
        p_hazy = compute_psnr(J, I, data_range=1.0)
        p_dcp = compute_psnr(J, D, data_range=1.0)
        p_clahe = compute_psnr(J, C, data_range=1.0)
        
        s_hazy = compute_ssim(J, I, **kwargs)
        s_dcp = compute_ssim(J, D, **kwargs)
        s_clahe = compute_ssim(J, C, **kwargs)
        
        print(f"\nSample {i+1}: {base_name}")
        print(f"Hazy  -> PSNR: {p_hazy:6.2f} dB, SSIM: {s_hazy:.4f}")
        print(f"DCP   -> PSNR: {p_dcp:6.2f} dB, SSIM: {s_dcp:.4f}")
        print(f"CLAHE -> PSNR: {p_clahe:6.2f} dB, SSIM: {s_clahe:.4f}")

if __name__ == '__main__':
    analyze_5_samples()
