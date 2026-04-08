
from __future__ import annotations

import argparse
import os
import sys
import cv2
import numpy as np

import zft

# ---------------------------------------------------------------------------
# Fixed hyperparameters (no runtime options in the pipeline)
# ---------------------------------------------------------------------------
_FLOWCHART_ENTROPY_WEIGHT = 0.6
_CLAHE_CLIP_LIMIT = 2.3
_CLAHE_TILE_GRID = (16, 16)
_RED_GAIN_CAP = 1.10

_IRHE_ITERATIONS = 22
_IRHE_WEIGHT = 0.17
_IRHE_SPAN_TARGET_MIN = 198.0
_IRHE_SPAN_TARGET_MAX = 236.0

_FUSION_SIGMA_EXPOSED = 0.28
_FUSION_LOCAL_BLUR_K = 21
_FUSION_IRHE_BIAS = 0.0
_FUSION_LAB_BIAS = 0.45
_FUSION_PYRAMID_MAX_LEVELS = 6

_POST_LUMA_P_LOW = 2.5
_POST_LUMA_P_HIGH = 97.5
_POST_LUMA_BLEND_ORIGINAL = 0.42
_POST_CHROMA_KSIZE = 5
_POST_CHROMA_SIGMA = 0.95
_POST_BILATERAL_D = 7
_POST_BILATERAL_SIGMA_COLOR = 38.0
_POST_BILATERAL_SIGMA_SPACE = 38.0


# ---------------------------------------------------------------------------
# Flowchart-style color correction (adapted from step 2 in
# PythonProject/flowchart_image_enhance.py):
# reference-channel min/max stretch + entropy-constrained gray world;
# this project consistently uses RGB uint8.
# ---------------------------------------------------------------------------


def _compute_entropy_channel(channel_uint8: np.ndarray) -> float:
    """Single-channel grayscale entropy (same as flowchart_image_enhance.compute_entropy)."""
    hist, _ = np.histogram(channel_uint8.ravel(), bins=256, range=(0, 256))
    hist = hist.astype(np.float64) + 1e-10
    p = hist / hist.sum()
    return float(-np.sum(p * np.log2(p)))


def color_correct_ref_channel_stretch_rgb(
    image_rgb: np.ndarray, means: np.ndarray | None = None
) -> np.ndarray:
    """
    Use min/max of the channel with the largest mean as the dynamic range,
    and linearly map all channels to that range.
    Equivalent to flowchart_image_enhance.color_correct_ref_channel_stretch
    (BGR there, RGB here).
    """
    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)
    if means is None:
        means = np.array([image_rgb[:, :, c].mean() for c in range(3)])
    ref_idx = int(np.argmax(means))
    ref_ch = image_rgb[:, :, ref_idx].astype(np.float64)
    min_ref = float(ref_ch.min())
    max_ref = float(ref_ch.max())
    out = np.zeros_like(image_rgb, dtype=np.float64)
    for c in range(3):
        ch = image_rgb[:, :, c].astype(np.float64)
        min_c, max_c = float(ch.min()), float(ch.max())
        if max_c > min_c and max_ref > min_ref:
            out[:, :, c] = (ch - min_c) / (max_c - min_c) * (max_ref - min_ref) + min_ref
        else:
            out[:, :, c] = ch
    return np.clip(out, 0, 255).astype(np.uint8)


def color_correct_entropy_gray_world_rgb(image_rgb: np.ndarray) -> np.ndarray:

    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)
    img_f = image_rgb.astype(np.float64) + 1e-6
    mean_rgb = np.array([img_f[:, :, i].mean() for i in range(3)])
    gray_avg = float(mean_rgb.mean())
    gains = gray_avg / (mean_rgb + 1e-10)
    entropies = [_compute_entropy_channel(image_rgb[:, :, i]) for i in range(3)]
    max_ent = max(entropies) if entropies else 1.0
    ew = float(np.clip(_FLOWCHART_ENTROPY_WEIGHT, 0.0, 1.0))
    for c in range(3):
        e_ratio = entropies[c] / (max_ent + 1e-10)
        gains[c] = 1.0 + (gains[c] - 1.0) * (ew * e_ratio + (1.0 - ew))
    out = img_f * gains[np.newaxis, np.newaxis, :]
    return np.clip(out, 0, 255).astype(np.uint8)


def color_correction_flowchart_rgb(image_rgb: np.ndarray) -> np.ndarray:

    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)
    means = np.array([image_rgb[:, :, c].mean() for c in range(3)])
    step1 = color_correct_ref_channel_stretch_rgb(image_rgb, means)
    step2 = color_correct_entropy_gray_world_rgb(step1)
    return step2


# ---------------------------------------------------------------------------
# Lab branch: flowchart-style RGB color correction + L-CLAHE only
# ---------------------------------------------------------------------------

def boost_weak_red_channel(rgb: np.ndarray) -> np.ndarray:
    """
    Underwater red-channel attenuation: mild gain is enough.
    Excessive gain can amplify R noise in dark regions (red/magenta speckles).
    """
    img = rgb.astype(np.float64)
    mr = float(np.mean(img[:, :, 0]))
    mg = float(np.mean(img[:, :, 1]))
    mb = float(np.mean(img[:, :, 2]))
    mgb = max(mg, mb, 1e-6)
    if mr >= mgb * 0.92 or mr > 110:
        return rgb
    t = 1.0 - min(1.0, mr / mgb)
    gain = 1.0 + t * min(0.10, max(0.0, _RED_GAIN_CAP - 1.0))
    img[:, :, 0] = np.clip(img[:, :, 0] * gain, 0, 255)
    return img.astype(np.uint8)


def lab_color_correction(image_rgb: np.ndarray) -> np.ndarray:
    """
    Path B: flowchart RGB color correction + mild red compensation + Lab CLAHE(L) only.
    Parameters are defined by module-level constants.
    """
    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)

    rgb_cc = color_correction_flowchart_rgb(image_rgb)
    rgb_cc = boost_weak_red_channel(rgb_cc)

    lab = cv2.cvtColor(rgb_cc, cv2.COLOR_RGB2LAB)
    L, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=_CLAHE_CLIP_LIMIT, tileGridSize=_CLAHE_TILE_GRID
    )
    L_enh = clahe.apply(L)
    lab_out = cv2.merge([L_enh, a, b])
    rgb_out = cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB)
    return np.clip(rgb_out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Fusion weights (Laplacian contrast + local contrast + exposedness)
# ---------------------------------------------------------------------------

def _to_gray01(rgb: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
    return g / 255.0


def compute_dual_path_weights(
    I_rgb_path: np.ndarray,
    I_lab_path: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-branch weights with W_rgb + W_lab = 1; biases are in `_FUSION_*` constants."""
    sigma_exposed = _FUSION_SIGMA_EXPOSED
    local_blur_ksize = _FUSION_LOCAL_BLUR_K
    irhe_path_bias = _FUSION_IRHE_BIAS
    lab_path_bias = _FUSION_LAB_BIAS
    g1 = _to_gray01(I_rgb_path)
    g2 = _to_gray01(I_lab_path)

    # Laplacian contrast
    lap1 = np.abs(cv2.Laplacian(g1, cv2.CV_64F))
    lap2 = np.abs(cv2.Laplacian(g2, cv2.CV_64F))

    # Local contrast (difference from low-frequency component)
    k = local_blur_ksize if local_blur_ksize % 2 == 1 else local_blur_ksize + 1
    blur1 = cv2.GaussianBlur(g1, (k, k), 0)
    blur2 = cv2.GaussianBlur(g2, (k, k), 0)
    lc1 = np.abs(g1 - blur1)
    lc2 = np.abs(g2 - blur2)

    # Exposedness (slightly relaxed to avoid suppressing bright IRHE details)
    sig2 = 2.0 * sigma_exposed ** 2
    ex1 = np.exp(-((g1 - 0.5) ** 2) / sig2)
    ex2 = np.exp(-((g2 - 0.5) ** 2) / sig2)

    w1 = (lap1 + lc1 + ex1 + 1e-6) * (1.0 + max(0.0, irhe_path_bias))
    w2 = (lap2 + lc2 + ex2 + 1e-6) * (1.0 + max(0.0, lab_path_bias))
    s = w1 + w2
    w1n = (w1 / s).astype(np.float64)
    w2n = (w2 / s).astype(np.float64)
    return w1n, w2n


def stretch_luminance_percentile(rgb: np.ndarray) -> np.ndarray:
    """Lab L percentile stretch (parameters in `_POST_LUMA_*`)."""
    lab = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB)
    L, a, b = cv2.split(lab)
    Lf = L.astype(np.float64)
    lo, hi = np.percentile(Lf, (_POST_LUMA_P_LOW, _POST_LUMA_P_HIGH))
    if hi - lo < 8:
        return rgb
    L_st = np.clip((Lf - lo) / (hi - lo) * 255.0, 0, 255)
    bo = float(np.clip(_POST_LUMA_BLEND_ORIGINAL, 0.0, 0.85))
    L2 = np.clip((1.0 - bo) * L_st + bo * Lf, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([L2, a, b]), cv2.COLOR_LAB2RGB)


def smooth_lab_chroma_only(rgb: np.ndarray) -> np.ndarray:
    """Smooth only Lab a/b channels (kernel and sigma in `_POST_CHROMA_*`)."""
    lab = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB)
    L, a, b = cv2.split(lab)
    k = _POST_CHROMA_KSIZE
    k = k if k % 2 == 1 else k + 1
    a2 = cv2.GaussianBlur(a, (k, k), _POST_CHROMA_SIGMA)
    b2 = cv2.GaussianBlur(b, (k, k), _POST_CHROMA_SIGMA)
    return cv2.cvtColor(cv2.merge([L, a2, b2]), cv2.COLOR_LAB2RGB)


def light_bilateral_rgb(rgb: np.ndarray) -> np.ndarray:
    """Light bilateral filter (parameters in `_POST_BILATERAL_*`)."""
    return cv2.bilateralFilter(
        rgb.astype(np.uint8),
        _POST_BILATERAL_D,
        _POST_BILATERAL_SIGMA_COLOR,
        _POST_BILATERAL_SIGMA_SPACE,
    )


# ---------------------------------------------------------------------------
# Laplacian pyramid + Gaussian pyramid weight fusion
# ---------------------------------------------------------------------------

def _max_pyramid_levels(h: int, w: int) -> int:
    m = min(h, w)
    levels = 1
    while m >= 48 and levels < _FUSION_PYRAMID_MAX_LEVELS:
        m //= 2
        levels += 1
    return max(levels, 2)


def build_gaussian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]:
    """`img` float64 with shape (H,W,3) or (H,W)."""
    gp = [img.astype(np.float64)]
    for _ in range(levels - 1):
        gp.append(cv2.pyrDown(gp[-1]))
    return gp


def build_laplacian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]:
    """`img` float64 with shape (H,W,3)."""
    g = build_gaussian_pyramid(img, levels)
    lp = []
    for i in range(levels - 1):
        size = (g[i].shape[1], g[i].shape[0])
        up = cv2.pyrUp(g[i + 1])
        up = cv2.resize(up, size)
        lp.append(g[i] - up)
    lp.append(g[-1])
    return lp


def reconstruct_from_laplacian(lp: list[np.ndarray]) -> np.ndarray:
    img = lp[-1].copy()
    for i in range(len(lp) - 2, -1, -1):
        size = (lp[i].shape[1], lp[i].shape[0])
        img = cv2.pyrUp(img)
        img = cv2.resize(img, size)
        img = img + lp[i]
    return img


def laplacian_gaussian_fusion(
    I1: np.ndarray,
    I2: np.ndarray,
    W1: np.ndarray,
    W2: np.ndarray,
) -> np.ndarray:
    """
    I1, I2: uint8 RGB
    W1, W2: float64 single-channel maps, same size as I1, with W1+W2=1
    """
    f1 = I1.astype(np.float64)
    f2 = I2.astype(np.float64)
    h, w = f1.shape[:2]
    levels = _max_pyramid_levels(h, w)

    lp1 = build_laplacian_pyramid(f1, levels)
    lp2 = build_laplacian_pyramid(f2, levels)

    # Weights must match each Laplacian level size: use Gaussian pyramids
    gw1 = build_gaussian_pyramid(W1, levels)
    gw2 = build_gaussian_pyramid(W2, levels)

    fused_lp = []
    for lev in range(levels):
        # Broadcast to 3 channels
        w1 = gw1[lev]
        w2 = gw2[lev]
        if w1.ndim == 2:
            w1 = np.stack([w1, w1, w1], axis=2)
            w2 = np.stack([w2, w2, w2], axis=2)

        # Align sizes (pyramid boundaries can differ by 1 pixel)
        t1, t2 = lp1[lev], lp2[lev]
        th, tw = t1.shape[0], t1.shape[1]
        if w1.shape[0] != th or w1.shape[1] != tw:
            w1 = cv2.resize(w1, (tw, th))
            w2 = cv2.resize(w2, (tw, th))
        # Re-normalize at this level
        ws = w1 + w2 + 1e-8
        w1 = w1 / ws
        w2 = w2 / ws

        fused_lp.append(w1 * t1 + w2 * t2)

    out = reconstruct_from_laplacian(fused_lp)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def dual_space_irhe_enhance(image_rgb: np.ndarray) -> np.ndarray:
    """
    Dual-space enhancement:
    IRHE branch + flowchart/Lab branch + pyramid fusion + fixed post-processing.
    All hyperparameters are module-level constants; this function only takes `image_rgb`.
    """
    print("[zftnew] Path A (RGB / IRHE)...")
    I_rgb = zft.iterative_average_histogram_matching(
        image_rgb,
        iterations=_IRHE_ITERATIONS,
        weight=_IRHE_WEIGHT,
        apply_smoothing=False,
        apply_post_clahe=True,
        span_target_min=_IRHE_SPAN_TARGET_MIN,
        span_target_max=_IRHE_SPAN_TARGET_MAX,
    )

    print("[zftnew] Path B (flowchart color correction + Lab L-CLAHE)...")
    I_lab = lab_color_correction(image_rgb)

    print("[zftnew] Fusion...")
    W_rgb, W_lab = compute_dual_path_weights(I_rgb, I_lab)
    fused = laplacian_gaussian_fusion(I_rgb, I_lab, W_rgb, W_lab)

    out = stretch_luminance_percentile(fused)
    print("[zftnew] Post: luminance stretch (blended with original L)")
    out = smooth_lab_chroma_only(out)
    print("[zftnew] Post: Lab chroma smooth (anti color speckle)")
    out = light_bilateral_rgb(out)
    print("[zftnew] Post: light bilateral denoise")

    print("[zftnew] Done.")
    return np.clip(out, 0, 255).astype(np.uint8)


def get_zftnew_dataset_presets() -> dict[str, tuple[str, str]]:
    """
    Preset datasets: (input_dir, output_dir).
    Outputs are placed under this project's `OURS/` directory by default,
    consistent with `uieb_zftnew` management.
    """
    base = os.path.dirname(os.path.abspath(__file__))
    return {
        "uieb": (
            os.path.join(base, "UIEB_dataset", "OpenDataLab___UIEB", "raw"),
            os.path.join(base, "OURS", "uieb_zftnew"),
        ),
        "euvp_unpaired_validation": (
            r"D:\EUVP\EUVP Dataset\Unpaired\validation",
            os.path.join(base, "OURS", "euvp_unpaired_validation_zftnew"),
        ),
        "ruie_uccs": (
            r"D:\RUIE\Realworld-Underwater-Image-Enhancement-RUIE-Benchmark-master\UCCS\RUIE",
            os.path.join(base, "OURS", "ruie_uccs_zftnew"),
        ),
        "chal": (
            r"D:\challenging-60",
            os.path.join(base, "OURS", "chal_zftnew"),
        ),
        "sice": (
            r"D:\SICE\SICE\Dataset_Part1\sice",
            os.path.join(base, "OURS", "sice_zftnew"),
        ),
        "re": (
            r"D:\BaiduNetdiskDownload\UnannotatedHazyImages",
            os.path.join(base, "OURS", "re_zftnew"),
        ),
        "haza": (
            r"D:\ihaza\I-HAZY\hazy",
            os.path.join(base, "OURS", "haza_zftnew"),
        ),
        "train": (
            r"D:\RUIE\Realworld-Underwater-Image-Enhancement-RUIE-Benchmark-master\UTTS\split_dataset\train\JPEGImages",
            os.path.join(base, "OURS", "train_zftnew"),
        ),
        "test": (
            r"D:\RUIE\Realworld-Underwater-Image-Enhancement-RUIE-Benchmark-master\UTTS\split_dataset\test\JPEGImages",
            os.path.join(base, "OURS", "test_zftnew"),
        ),
    }


def _collect_images_recursive(input_root: str, exts: tuple[str, ...]) -> list[tuple[str, str]]:
    """
    Recursively scan all images under `input_root`.
    Return [(absolute_path, relative_path_to_input_root)] to preserve subfolder layout.
    """
    input_root = os.path.normpath(input_root)
    out: list[tuple[str, str]] = []
    for root, _, files in os.walk(input_root):
        for f in files:
            if f.lower().endswith(exts):
                full = os.path.join(root, f)
                rel = os.path.relpath(full, input_root)
                out.append((full, rel))
    out.sort(key=lambda x: x[1].lower())
    return out


def process_images(
    input_folder: str | None = None,
    output_folder: str | None = None,
    *,
    dataset: str | None = None,
) -> None:
    """
    Batch enhancement.

    `dataset`: key from `get_zftnew_dataset_presets()`:
      - uieb
      - euvp_unpaired_validation  → D:\\EUVP\\EUVP Dataset\\Unpaired\\validation
      - ruie_uccs                 → D:\\RUIE\\...\\UCCS\\RUIE

    Explicit `input_folder` / `output_folder` takes priority over preset values
    (can be mixed with `dataset` to override output only).
    """
    base = os.path.dirname(os.path.abspath(__file__))
    presets = get_zftnew_dataset_presets()

    if dataset is not None and dataset not in presets:
        raise ValueError(
            f"Unknown dataset '{dataset}'. Choose from: {list(presets.keys())}"
        )

    if dataset is not None:
        din, dout = presets[dataset]
        input_folder = input_folder or din
        output_folder = output_folder or dout
    else:
        if input_folder is None:
            input_folder = presets["uieb"][0]
        if output_folder is None:
            output_folder = presets["uieb"][1]

    if not os.path.isdir(input_folder):
        print(f"[zftnew] Skip: input folder does not exist: {input_folder}")
        return

    os.makedirs(output_folder, exist_ok=True)

    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
    jobs = _collect_images_recursive(input_folder, exts)

    if not jobs:
        print(f"No image files found under: {input_folder}")
        return

    print(f"[zftnew] Dataset/preset: {dataset or 'custom/default uieb'}")
    print(f"Found {len(jobs)} images → {output_folder}")

    for input_path, rel in jobs:
        rel_dir = os.path.dirname(rel)
        stem = os.path.splitext(os.path.basename(rel))[0]
        out_sub = os.path.join(output_folder, rel_dir) if rel_dir else output_folder
        os.makedirs(out_sub, exist_ok=True)
        output_path = os.path.join(out_sub, f"{stem}_enhanced_zftnew.png")
        print(f"\n{'=' * 70}\nzftnew: {rel}\n{'=' * 70}")

        image = cv2.imread(input_path)
        if image is None:
            print(f"Cannot read: {input_path}")
            continue

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        enhanced = dual_space_irhe_enhance(image_rgb)
        cv2.imwrite(output_path, cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR))
        print(f"Saved: {output_path}")

    print("\nAll images processed (zftnew).")


def _interactive_select_folder() -> None:
    """
    When running without CLI args, list preset folders in terminal and
    enhance based on selected index.
    """
    presets = get_zftnew_dataset_presets()
    keys = list(presets.keys())

    print("\n" + "=" * 72)
    print(" zftnew batch enhancement — select an image folder to process")
    print("=" * 72)
    for i, k in enumerate(keys, 1):
        din, dout = presets[k]
        tag = "(exists)" if os.path.isdir(din) else "(path not found, will be skipped)"
        print(f"\n  [{i}] Preset: {k}  {tag}")
        print(f"      Input: {din}")
        print(f"      Output: {dout}")

    all_idx = len(keys) + 1
    custom_idx = len(keys) + 2
    print(f"\n  [{all_idx}] Process all presets above in sequence (existing paths only)")
    print(f"  [{custom_idx}] Custom: enter your own input/output folder paths")
    print("\n  [0] Exit")
    print("=" * 72)

    while True:
        raw = input("\nEnter option index: ").strip()
        if raw == "0":
            print("Exited.")
            return
        try:
            choice = int(raw)
        except ValueError:
            print("Please enter a valid number.")
            continue
        if choice == all_idx:
            for key in keys:
                print(f"\n########## Preset: {key} ##########")
                process_images(dataset=key)
            return
        if choice == custom_idx:
            din = input("Input image folder (full path): ").strip().strip('"')
            dout = input("Output folder for enhanced results (full path, can be new): ").strip().strip('"')
            if not din:
                print("No path entered. Cancelled.")
                return
            if not dout:
                base = os.path.dirname(os.path.abspath(__file__))
                dout = os.path.join(base, "OURS", "custom_zftnew")
                print(f"No output path provided, using default: {dout}")
            process_images(input_folder=din, output_folder=dout, dataset=None)
            return
        if 1 <= choice <= len(keys):
            process_images(dataset=keys[choice - 1])
            return
        print(f"Please enter a number between 0 and {custom_idx}.")


def _main_cli() -> None:
    presets = get_zftnew_dataset_presets()
    p = argparse.ArgumentParser(
        description="zftnew dual-space enhancement with presets such as UIEB / EUVP Unpaired validation / RUIE UCCS."
    )
    p.add_argument(
        "--dataset",
        "-d",
        choices=list(presets.keys()),
        help="Preset dataset (inputs under D drive EUVP/RUIE or project-local UIEB).",
    )
    p.add_argument(
        "--all-datasets",
        action="store_true",
        help="Process all presets sequentially (non-existing paths are skipped automatically).",
    )
    p.add_argument("--input", "-i", type=str, default=None, help="Custom input directory")
    p.add_argument("--output", "-o", type=str, default=None, help="Custom output directory")

    # If only `python zftnew.py` is used (no extra args): choose folder in terminal
    # (same behavior when double-clicking the script).
    if len(sys.argv) == 1:
        _interactive_select_folder()
        return

    args = p.parse_args()

    if args.all_datasets:
        for key in presets.keys():
            print(f"\n########## Preset: {key} ##########")
            process_images(dataset=key)
        return

    process_images(
        input_folder=args.input,
        output_folder=args.output,
        dataset=args.dataset,
    )


if __name__ == "__main__":
    _main_cli()
