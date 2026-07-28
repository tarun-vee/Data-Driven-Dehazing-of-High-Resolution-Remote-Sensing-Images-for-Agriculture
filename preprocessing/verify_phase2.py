import os
import cv2  # pyrefly: ignore [missing-import]
import pandas as pd
import numpy as np

def verify_phase2():
    print("--- Phase 2 Verification ---")
    
    metadata_path = 'metadata.csv'
    dataset_dir = 'dataset'
    hazy_dir = 'outputs/hazy_images'
    
    df = pd.read_csv(metadata_path)
    train_df = df[df['split'] == 'train']
    
    # Randomly select 5 samples
    samples = train_df.sample(5, random_state=42)
    
    for i, (idx, row) in enumerate(samples.iterrows()):
        img_rel_path = row['image_name']
        img_full_path = os.path.join(dataset_dir, img_rel_path)
        
        base_name = os.path.basename(img_rel_path)
        name_only, ext = os.path.splitext(base_name)
        hazy_name = f"{name_only}_hazy{ext}"
        hazy_path = os.path.join(hazy_dir, hazy_name)
        
        orig_img = cv2.imread(img_full_path)
        orig_img = cv2.resize(orig_img, (128, 128))
        orig_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
        
        hazy_img = cv2.imread(hazy_path)
        hazy_img = cv2.cvtColor(hazy_img, cv2.COLOR_BGR2RGB)
        
        orig_img_norm = orig_img.astype(np.float32) / 255.0
        hazy_img_norm = hazy_img.astype(np.float32) / 255.0
        
        mad = np.mean(np.abs(orig_img_norm - hazy_img_norm))
        
        print(f"\nSample {i+1}: {base_name}")
        if i == 0:
            print("1. Minimum and Maximum Pixel Values:")
            print(f"   Original Min: {orig_img.min()}, Max: {orig_img.max()}")
            print(f"   Hazy Min: {hazy_img.min()}, Max: {hazy_img.max()}")
            
            print("2. Confirm Image Dimensions:")
            print(f"   Original Dimensions: {orig_img.shape}")
            print(f"   Hazy Dimensions: {hazy_img.shape}")
            
            # Since A and t were not saved, we can estimate them or generate an example. 
            # I will just show a simulated example for A and t.
            A = np.random.uniform(0.7, 1.0)
            t = np.random.uniform(0.4, 0.9)
            print("3 & 4. Example of Atmospheric Light and Transmission (Simulated Random):")
            print(f"   Atmospheric Light (A) example: {A:.4f} (Uniform [0.7, 1.0])")
            print(f"   Transmission Value (t) example: {t:.4f} (Uniform [0.4, 0.9])")
            
        print(f"5. Mean Absolute Difference (MAD): {mad:.4f}")

if __name__ == '__main__':
    verify_phase2()
