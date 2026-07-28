import cv2  # pyrefly: ignore [missing-import]
import numpy as np

def get_dark_channel(img, window_size):
    b, g, r = cv2.split(img)
    min_img = cv2.min(cv2.min(b, g), r)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (window_size, window_size))
    dark_channel = cv2.erode(min_img, kernel)
    return dark_channel

def get_atmospheric_light(img, dark_channel):
    h, w = img.shape[:2]
    image_size = h * w
    num_pixels = int(max(image_size * 0.001, 1))
    
    dark_channel_flat = dark_channel.flatten()
    image_flat = img.reshape(image_size, 3)
    
    indices = np.argsort(dark_channel_flat)[-num_pixels:]
    A = np.max(image_flat[indices], axis=0)
    # Ensure A doesn't divide by zero
    A = np.clip(A, 0.001, 1.0)
    return A

def get_transmission(img, A, window_size, w=0.95):
    norm_img = np.empty(img.shape, img.dtype)
    for ind in range(3):
        norm_img[:, :, ind] = img[:, :, ind] / A[ind]
        
    transmission = 1 - w * get_dark_channel(norm_img, window_size)
    return transmission

def guided_filter(I, p, r, eps):
    mean_I = cv2.boxFilter(I, cv2.CV_64F, (r, r))
    mean_p = cv2.boxFilter(p, cv2.CV_64F, (r, r))
    mean_Ip = cv2.boxFilter(I * p, cv2.CV_64F, (r, r))
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(I * I, cv2.CV_64F, (r, r))
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_64F, (r, r))
    mean_b = cv2.boxFilter(b, cv2.CV_64F, (r, r))

    q = mean_a * I + mean_b
    return q

def recover_radiance(img, A, t, t0=0.1):
    t = np.clip(t, t0, 1.0)
    res = np.empty(img.shape, img.dtype)
    for ind in range(3):
        res[:, :, ind] = (img[:, :, ind] - A[ind]) / t + A[ind]
    return np.clip(res, 0.0, 1.0)

def apply_dcp(img, window_size=15, w=0.95, t0=0.1, r=40, eps=1e-3):
    """
    Applies Dark Channel Prior to dehaze an image.
    Expects img in RGB format and normalized [0, 1].
    """
    img_gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    
    dark = get_dark_channel(img, window_size)
    A = get_atmospheric_light(img, dark)
    te = get_transmission(img, A, window_size, w)
    t = guided_filter(img_gray, te, r, eps)
    J = recover_radiance(img, A, t, t0)
    
    return J
