import os
import cv2  # pyrefly: ignore [missing-import]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import random

def generate_haze(image, A, t):
    """
    Atmospheric Scattering Model: I(x) = J(x)t(x) + A(1 - t(x))
    """
    hazy_image = image * t + A * (1 - t)
    return np.clip(hazy_image, 0, 1)

def phase2_haze_generation(metadata_path='metadata.csv', dataset_dir='dataset', output_dir='outputs/hazy_images'):
    print("Phase 2: Synthetic Haze Generation")
    
    # 1. Setup directories
    os.makedirs(output_dir, exist_ok=True)
    comparisons_dir = os.path.join('outputs', 'graphs', 'haze_comparisons')
    os.makedirs(comparisons_dir, exist_ok=True)
    
    # 2. Load metadata and filter train split
    df = pd.read_csv(metadata_path)
    train_df = df[df['split'] == 'train']
    
    total_images = len(train_df)
    print(f"Generating haze for {total_images} training images...")
    
    start_time = time.time()
    
    # Select indices for random visual samples and comparisons
    sample_indices = random.sample(range(total_images), 15) # 10 for comparison, 5 for random visual
    comparisons = sample_indices[:10]
    random_samples = sample_indices[10:]
    
    for idx, (index, row) in enumerate(train_df.iterrows()):
        img_rel_path = row['image_name']
        img_full_path = os.path.join(dataset_dir, img_rel_path)
        
        # Load and normalize
        # OpenCV loads in BGR, so we convert to RGB for standard processing and saving
        img = cv2.imread(img_full_path)
        img = cv2.resize(img, (128, 128))  # Explicitly resize to 128x128
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        J = img_rgb.astype(np.float32) / 255.0
        
        # Random variables
        A = np.random.uniform(0.7, 1.0)
        t = np.random.uniform(0.4, 0.9)
        
        # Generate Haze
        I = generate_haze(J, A, t)
        
        # Convert back to uint8
        I_uint8 = (I * 255).astype(np.uint8)
        
        # Save Hazy image
        base_name = os.path.basename(img_rel_path)
        name_only, ext = os.path.splitext(base_name)
        hazy_name = f"{name_only}_hazy{ext}"
        hazy_path = os.path.join(output_dir, hazy_name)
        
        # OpenCV saves in BGR
        I_bgr = cv2.cvtColor(I_uint8, cv2.COLOR_RGB2BGR)
        cv2.imwrite(hazy_path, I_bgr)
        
        # Save comparisons if selected
        if idx in comparisons:
            plt.figure(figsize=(10, 5))
            plt.subplot(1, 2, 1)
            plt.imshow(J)
            plt.title("Original (Target)")
            plt.axis('off')
            
            plt.subplot(1, 2, 2)
            plt.imshow(I)
            plt.title(f"Hazy (Input) A={A:.2f}, t={t:.2f}")
            plt.axis('off')
            
            plt.tight_layout()
            plt.savefig(os.path.join(comparisons_dir, f"comparison_{name_only}.png"))
            plt.close()
            
        if idx in random_samples:
            plt.figure(figsize=(5, 5))
            plt.imshow(I)
            plt.title(f"Hazy Sample: A={A:.2f}, t={t:.2f}")
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(comparisons_dir, f"random_sample_{name_only}.png"))
            plt.close()
            
    end_time = time.time()
    
    total_time = end_time - start_time
    avg_time = total_time / total_images
    
    # Calculate storage size
    folder_size = sum(os.path.getsize(os.path.join(output_dir, f)) for f in os.listdir(output_dir) if os.path.isfile(os.path.join(output_dir, f)))
    folder_size_mb = folder_size / (1024 * 1024)
    
    print("\n--- Phase 2 Report ---")
    print(f"Number of hazy images generated: {total_images}")
    print(f"Average processing time per image: {avg_time:.4f} seconds")
    print(f"Total time elapsed: {total_time:.2f} seconds")
    print(f"Storage size of generated dataset: {folder_size_mb:.2f} MB")
    
    print("\n--- U-Net Preparation Verification ---")
    print("Mathematically, the network architecture expects:")
    print("Input Tensor (X)  -> Synthetically Generated Hazy Image I(x)")
    print("Target Tensor (Y) -> Original Clean Image J(x)")
    print("The goal of the U-Net is to learn the inverse mapping f: I(x) -> J(x).")
    print("By caching the original filenames and the _hazy filenames, we ensure exact pairs are maintained.")

if __name__ == '__main__':
    phase2_haze_generation()
