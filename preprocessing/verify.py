import pandas as pd
from PIL import Image
import numpy as np
import os

def verify():
    # 1. Load metadata
    df = pd.read_csv('metadata.csv')
    
    # Check splits per class
    print("--- Train/Validation/Test Split Stratification ---")
    print(df.groupby(['class_label', 'split']).size().unstack())
    
    # 2. Check Image Shape
    print("\n--- Image Preprocessing Shape ---")
    sample_img_path = os.path.join('dataset', df['image_name'].iloc[0])
    img = Image.open(sample_img_path)
    img = img.resize((128, 128))
    img_array = np.array(img)
    
    print(f"Sample Image Path: {sample_img_path}")
    print(f"Original Shape (approx): {np.array(Image.open(sample_img_path)).shape}")
    print(f"Preprocessed Shape: {img_array.shape}")

if __name__ == '__main__':
    verify()
