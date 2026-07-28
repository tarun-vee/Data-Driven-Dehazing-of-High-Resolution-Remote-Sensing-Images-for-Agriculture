import cv2  # pyrefly: ignore [missing-import]
import numpy as np

def apply_clahe(img, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization).
    Expects img in RGB format and normalized [0, 1].
    """
    # Convert [0, 1] to [0, 255] uint8
    img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    
    # Convert to LAB color space
    lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE to L-channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l)
    
    # Merge and convert back to RGB
    limg = cv2.merge((cl, a, b))
    final = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
    
    # Return as [0, 1] float
    return final.astype(np.float32) / 255.0
