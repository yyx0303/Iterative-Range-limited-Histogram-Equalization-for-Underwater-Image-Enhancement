"""
UCIQE (Underwater Color Image Quality Evaluation) - PyTorch implementation
Based on: https://github.com/CXH-Research/Pytorch-UW-IQA
Edited from MetaUE
"""

import cv2
import math
import numpy as np
import os
from PIL import Image
from torchvision.transforms.functional import to_tensor
import torch

# Try importing kornia, fallback to OpenCV if not available
try:
    import kornia.color as color
    HAS_KORNIA = True
except ImportError:
    HAS_KORNIA = False
    print("Warning: kornia not installed, using OpenCV for color space conversion (may be slower)")


def uciqe(image_path):
    """
    Compute UCIQE metric (NumPy version, read from file path)
    
    Args:
        image_path: Image file path
    
    Returns:
        float: UCIQE score
    """
    image = cv2.imread(image_path)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)  # RGB to HSV
    H, S, V = cv2.split(hsv)
    delta = np.std(H) / 180
    # Chroma standard deviation
    mu = np.mean(S) / 255  # Saturation mean
    # Luminance contrast
    n, m = np.shape(V)
    number = math.floor(n * m / 100)
    v = V.flatten() / 255
    v.sort()
    bottom = np.sum(v[:number]) / number
    v = -v
    v.sort()
    v = -v
    top = np.sum(v[:number]) / number
    conl = top - bottom
    uciqe = 0.4680 * delta + 0.2745 * conl + 0.2576 * mu
    return uciqe


def torch_uciqe(image):
    """
    Compute UCIQE metric (PyTorch version, supports batch processing)
    
    Args:
        image: torch.Tensor, shape (B, C, H, W) or (C, H, W), value range [0, 1]
    
    Returns:
        torch.Tensor: UCIQE score, shape (B,) or scalar
    """
    # Handle input format
    if len(image.shape) == 3:
        image = image.unsqueeze(0)  # (C, H, W) -> (1, C, H, W)
        squeeze_output = True
    else:
        squeeze_output = False
    
    batch_size = image.shape[0]
    results = []
    
    for i in range(batch_size):
        img = image[i]  # (C, H, W)
        
        # RGB to HSV
        if HAS_KORNIA:
            hsv = color.rgb_to_hsv(img.unsqueeze(0))  # (1, C, H, W)
            H, S, V = torch.chunk(hsv, 3, dim=1)  # Each is (1, 1, H, W)
            H = H.squeeze()  # (H, W)
            S = S.squeeze()  # (H, W)
            V = V.squeeze()  # (H, W)
        else:
            # Use OpenCV as fallback
            img_np = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            hsv_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
            H = torch.from_numpy(hsv_np[:, :, 0].astype(np.float32)).to(img.device) / 180.0 * (2 * math.pi)
            S = torch.from_numpy(hsv_np[:, :, 1].astype(np.float32)).to(img.device) / 255.0
            V = torch.from_numpy(hsv_np[:, :, 2].astype(np.float32)).to(img.device) / 255.0
        
        # Chroma standard deviation
        delta = torch.std(H) / (2 * math.pi)
        
        # Saturation mean
        mu = torch.mean(S)
        
        # Luminance contrast
        n, m = V.shape[0], V.shape[1]
        number = math.floor(n * m / 100)
        v = V.flatten()
        v, _ = v.sort()
        bottom = torch.sum(v[:number]) / number
        v = -v
        v, _ = v.sort()
        v = -v
        top = torch.sum(v[:number]) / number
        conl = top - bottom
        
        uciqe_score = 0.4680 * delta + 0.2745 * conl + 0.2576 * mu
        results.append(uciqe_score)
    
    result = torch.stack(results) if len(results) > 1 else results[0]
    
    if squeeze_output:
        result = result.squeeze(0)
    
    return result


def getUCIQE(image):
    """
    Convenience function: auto-handle input format and compute UCIQE
    
    Args:
        image: One of:
            - torch.Tensor (B, C, H, W) or (C, H, W), value range [0, 1]
            - numpy.ndarray (H, W, C), value range [0, 255] or [0, 1]
            - PIL.Image
            - Image file path (str)
    
    Returns:
        float or torch.Tensor: UCIQE score
    """
    if isinstance(image, str):
        # File path
        return uciqe(image)
    elif isinstance(image, Image.Image):
        # PIL Image
        image = to_tensor(image.convert('RGB'))
        return torch_uciqe(image).item()
    elif isinstance(image, np.ndarray):
        # NumPy array
        if image.max() > 1.0:
            image = image.astype(np.float32) / 255.0
        if len(image.shape) == 3 and image.shape[2] == 3:
            # (H, W, C) -> (C, H, W)
            image = torch.from_numpy(image).permute(2, 0, 1).float()
        else:
            image = torch.from_numpy(image).float()
        return torch_uciqe(image).item()
    elif isinstance(image, torch.Tensor):
        # PyTorch Tensor
        if image.max() > 1.0:
            image = image / 255.0
        if len(image.shape) == 3:
            # (C, H, W)
            pass
        elif len(image.shape) == 4:
            # (B, C, H, W)
            pass
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")
        result = torch_uciqe(image)
        return result.item() if result.numel() == 1 else result
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")


if __name__ == '__main__':
    # Test code
    image_path = 'test.png'
    if os.path.exists(image_path):
        img = Image.open(image_path).convert('RGB')
        img = to_tensor(img).cuda().unsqueeze(0) if torch.cuda.is_available() else to_tensor(img).unsqueeze(0)
        img = torch.cat((img, img), 0)
        print(f"Image shape: {img.shape}")
        res = torch.stack([torch_uciqe(res) for res in img], dim=0)
        print(f"Result shape: {res.shape}")
        print(f"UCIQE score: {res}")

