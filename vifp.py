"""
VIFP (Visual Information Fidelity in Pixel domain) implementation
Based on: Sheikh, H.R. and Bovik, A.C., "Image information and visual quality", 
IEEE Transactions on Image Processing, vol. 15, no. 2, pp. 430-444, February 2006.

Reference: https://github.com/rolinh/VQMT
"""

import numpy as np
import cv2
from scipy import ndimage


def _gaussian_kernel_2d(size, sigma):
    """Generate 2D Gaussian kernel"""
    kernel_1d = cv2.getGaussianKernel(size, sigma)
    kernel_2d = np.outer(kernel_1d, kernel_1d)
    return kernel_2d / np.sum(kernel_2d)


def _compute_vifp_single_scale(ref, dist, sigma_nsq=2):
    """
    Compute single-scale VIFP (based on VQMT implementation)
    
    VIFP is based on information theory, measuring visual information fidelity between reference and distorted images.
    
    Args:
        ref: Reference image (single channel, float)
        dist: Distorted image (single channel, float)
        sigma_nsq: Noise variance parameter (default 2, corresponds to HVS noise level)
    
    Returns:
        float: VIFP value, typically in [0, 1]
    """
    # Local statistics via Gaussian filter (simulates HVS local processing)
    # sigma=1.0 corresponds to ~3x3 local window
    mu1 = ndimage.gaussian_filter(ref, sigma=1.0, mode='reflect')
    mu2 = ndimage.gaussian_filter(dist, sigma=1.0, mode='reflect')
    
    # Compute local variance and covariance
    sigma1_sq = ndimage.gaussian_filter(ref * ref, sigma=1.0, mode='reflect') - mu1 * mu1
    sigma2_sq = ndimage.gaussian_filter(dist * dist, sigma=1.0, mode='reflect') - mu2 * mu2
    sigma12 = ndimage.gaussian_filter(ref * dist, sigma=1.0, mode='reflect') - mu1 * mu2
    
    # Ensure non-negative variance
    sigma1_sq = np.maximum(sigma1_sq, 0)
    sigma2_sq = np.maximum(sigma2_sq, 0)
    
    # Compute gain factor g (distorted image gain relative to reference)
    g = sigma12 / (sigma1_sq + 1e-10)
    
    # Variance of distorted image (after removing gain)
    sv_sq = sigma2_sq - g * sigma12
    sv_sq = np.maximum(sv_sq, 0)  # Ensure non-negative
    
    # VIFP computation (information-theoretic)
    # Numerator: information in distorted image
    # Denominator: information in reference image
    num = np.log2(1 + g * g * sigma1_sq / (sv_sq + sigma_nsq + 1e-10))
    den = np.log2(1 + sigma1_sq / (sigma_nsq + 1e-10))
    
    # Avoid invalid values (negative, infinity, etc.)
    valid_mask = (den > 1e-10) & (num >= 0) & np.isfinite(num) & np.isfinite(den)
    
    if np.sum(valid_mask) == 0:
        return 0.0
    
    # Compute VIFP: information ratio
    vifp = np.sum(num[valid_mask]) / (np.sum(den[valid_mask]) + 1e-10)
    
    return float(np.clip(vifp, 0, 1))  # Clamp to [0, 1]


def metric_vifp(reference, test):
    """
    Compute VIFP (Visual Information Fidelity in Pixel domain)
    
    Pixel-domain simplified version of original VIF, faster to compute.
    
    Args:
        reference: Reference image, numpy array, BGR format, value range [0, 255]
        test: Test image, numpy array, BGR format, value range [0, 255]
    
    Returns:
        float: VIFP value, typically in [0, 1], higher is better quality
    """
    # Convert to float
    ref = reference.astype(np.float32)
    tst = test.astype(np.float32)
    
    # Ensure image dimensions match
    if ref.shape != tst.shape:
        tst = cv2.resize(tst, (ref.shape[1], ref.shape[0]))
    
    # Convert to grayscale if color (VIFP typically computed on grayscale)
    if len(ref.shape) == 3:
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        tst_gray = cv2.cvtColor(tst, cv2.COLOR_BGR2GRAY)
    else:
        ref_gray = ref
        tst_gray = tst
    
    # Compute VIFP
    vifp_value = _compute_vifp_single_scale(ref_gray, tst_gray)
    
    return vifp_value


def metric_vifp_multiscale(reference, test, scales=4):
    """
    Compute multiscale VIFP (more accurate version)
    
    Args:
        reference: Reference image, numpy array, BGR format, value range [0, 255]
        test: Test image, numpy array, BGR format, value range [0, 255]
        scales: Number of scales (default 4)
    
    Returns:
        float: Multiscale VIFP value
    """
    # Convert to float
    ref = reference.astype(np.float32)
    tst = test.astype(np.float32)
    
    # Ensure image dimensions match
    if ref.shape != tst.shape:
        tst = cv2.resize(tst, (ref.shape[1], ref.shape[0]))
    
    # Convert to grayscale if color
    if len(ref.shape) == 3:
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        tst_gray = cv2.cvtColor(tst, cv2.COLOR_BGR2GRAY)
    else:
        ref_gray = ref
        tst_gray = tst
    
    vifp_values = []
    
    for scale in range(scales):
        # Downsample
        if scale > 0:
            ref_scaled = cv2.resize(ref_gray, None, fx=0.5**scale, fy=0.5**scale, 
                                   interpolation=cv2.INTER_AREA)
            tst_scaled = cv2.resize(tst_gray, None, fx=0.5**scale, fy=0.5**scale, 
                                   interpolation=cv2.INTER_AREA)
        else:
            ref_scaled = ref_gray
            tst_scaled = tst_gray
        
        # Compute VIFP at current scale
        vifp_scale = _compute_vifp_single_scale(ref_scaled, tst_scaled)
        vifp_values.append(vifp_scale)
    
    # Weighted average (higher scales get more weight)
    weights = np.array([0.25, 0.25, 0.25, 0.25])[:len(vifp_values)]
    weights = weights / np.sum(weights)
    
    vifp_multiscale = np.sum(np.array(vifp_values) * weights)
    
    return float(vifp_multiscale)


if __name__ == "__main__":
    # Test code
    import numpy as np
    
    # Create test images
    ref_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    test_img = ref_img.copy() + np.random.randint(-10, 10, (100, 100, 3), dtype=np.int16)
    test_img = np.clip(test_img, 0, 255).astype(np.uint8)
    
    # Compute VIFP
    vifp = metric_vifp(ref_img, test_img)
    print(f"VIFP (single scale): {vifp:.6f}")
    
    vifp_ms = metric_vifp_multiscale(ref_img, test_img)
    print(f"VIFP (multiscale): {vifp_ms:.6f}")

