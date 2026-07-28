import os
import cv2  # pyrefly: ignore [missing-import]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import random
from dcp import apply_dcp
from clahe import apply_clahe
from skimage.metrics import peak_signal_noise_ratio as compute_psnr  # pyrefly: ignore [missing-import]
from skimage.metrics import structural_similarity as compute_ssim  # pyrefly: ignore [missing-import]

def run_phase3_and_4(metadata_path='metadata.csv', dataset_dir='dataset', hazy_dir='outputs/hazy_images', dcp_dir='outputs/dcp', clahe_dir='outputs/clahe', num_samples=20):
    print("Phase 3 & 4: DCP and CLAHE Enhancement")
    
    os.makedirs(dcp_dir, exist_ok=True)
    os.makedirs(clahe_dir, exist_ok=True)
    comparisons_dir = os.path.join('outputs', 'graphs', 'pipeline_comparisons')
    os.makedirs(comparisons_dir, exist_ok=True)
    
    df = pd.read_csv(metadata_path)
    train_df = df[df['split'] == 'train']
    
    # We will pick num_samples for processing, metrics, and saving
    samples = train_df.sample(num_samples, random_state=42)
    
    psnr_hazy, psnr_dcp, psnr_clahe = [], [], []
    ssim_hazy, ssim_dcp, ssim_clahe = [], [], []
    
    dcp_times = []
    clahe_times = []
    
    # For visuals: 10 comparisons, 5 random samples
    # We'll use the first 10 for comparisons, and next 5 for random samples
    
    for i, (idx, row) in enumerate(samples.iterrows()):
        img_rel_path = row['image_name']
        img_full_path = os.path.join(dataset_dir, img_rel_path)
        
        base_name = os.path.basename(img_rel_path)
        name_only, ext = os.path.splitext(base_name)
        hazy_name = f"{name_only}_hazy{ext}"
        hazy_path = os.path.join(hazy_dir, hazy_name)
        
        # Load Original
        orig_img = cv2.imread(img_full_path)
        orig_img = cv2.resize(orig_img, (128, 128))
        orig_img_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
        J = orig_img_rgb.astype(np.float32) / 255.0
        
        # Load Hazy
        hazy_img = cv2.imread(hazy_path)
        hazy_img_rgb = cv2.cvtColor(hazy_img, cv2.COLOR_BGR2RGB)
        I = hazy_img_rgb.astype(np.float32) / 255.0
        
        # Phase 3: DCP
        start_dcp = time.time()
        D = apply_dcp(I)
        dcp_times.append(time.time() - start_dcp)
        
        # Phase 4: CLAHE
        start_clahe = time.time()
        C = apply_clahe(D)
        clahe_times.append(time.time() - start_clahe)
        
        # Save DCP
        D_bgr = cv2.cvtColor((D * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(dcp_dir, f"{name_only}_dcp{ext}"), D_bgr)
        
        # Save CLAHE
        C_bgr = cv2.cvtColor((C * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(clahe_dir, f"{name_only}_clahe{ext}"), C_bgr)
        
        # Metrics
        # Because `compute_ssim` requires window_size <= image size and channel_axis
        kwargs = {'data_range': 1.0, 'channel_axis': 2}
        psnr_hazy.append(compute_psnr(J, I, data_range=1.0))
        psnr_dcp.append(compute_psnr(J, D, data_range=1.0))
        psnr_clahe.append(compute_psnr(J, C, data_range=1.0))
        
        ssim_hazy.append(compute_ssim(J, I, **kwargs))
        ssim_dcp.append(compute_ssim(J, D, **kwargs))
        ssim_clahe.append(compute_ssim(J, C, **kwargs))
        
        # Plotting
        if i < 10:  # 10 comparison figures
            plt.figure(figsize=(20, 5))
            titles = ["Original", "Hazy", "DCP", "CLAHE"]
            imgs = [J, I, D, C]
            for j, (title, im) in enumerate(zip(titles, imgs)):
                plt.subplot(1, 4, j+1)
                plt.imshow(im)
                plt.title(title)
                plt.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(comparisons_dir, f"pipeline_comp_{name_only}.png"))
            plt.close()
            
        elif i < 15:  # 5 random samples (showing just the pipeline)
            plt.figure(figsize=(15, 5))
            titles = ["Hazy", "DCP", "CLAHE"]
            imgs = [I, D, C]
            for j, (title, im) in enumerate(zip(titles, imgs)):
                plt.subplot(1, 3, j+1)
                plt.imshow(im)
                plt.title(title)
                plt.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(comparisons_dir, f"random_pipeline_{name_only}.png"))
            plt.close()
            
    # Reporting
    print("\n--- Pipeline Report ---")
    print(f"Average DCP processing time: {np.mean(dcp_times):.4f} sec")
    print(f"Average CLAHE processing time: {np.mean(clahe_times):.4f} sec")
    
    print("\n--- Metric Improvements ---")
    print(f"Hazy PSNR: {np.mean(psnr_hazy):.2f} dB")
    print(f"DCP PSNR:  {np.mean(psnr_dcp):.2f} dB (Improvement: {np.mean(psnr_dcp) - np.mean(psnr_hazy):.2f} dB)")
    print(f"CLAHE PSNR:{np.mean(psnr_clahe):.2f} dB (Improvement over Hazy: {np.mean(psnr_clahe) - np.mean(psnr_hazy):.2f} dB)")
    
    print(f"\nHazy SSIM: {np.mean(ssim_hazy):.4f}")
    print(f"DCP SSIM:  {np.mean(ssim_dcp):.4f} (Improvement: {np.mean(ssim_dcp) - np.mean(ssim_hazy):.4f})")
    print(f"CLAHE SSIM:{np.mean(ssim_clahe):.4f} (Improvement over Hazy: {np.mean(ssim_clahe) - np.mean(ssim_hazy):.4f})")

    # Image Dimension Check
    print(f"\nVerification: Saved CLAHE image shape: {C_bgr.shape} == (128, 128, 3)")

if __name__ == '__main__':
    run_phase3_and_4()
