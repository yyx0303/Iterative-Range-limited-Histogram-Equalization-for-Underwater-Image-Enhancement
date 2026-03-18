import numpy as np
import cv2
import os
from clahe_replica import CLAHE_Replica
from image_quality_scorer import ImageQualityScorer

def calculate_channel_ratio(channel):
    """Calculate channel ratio (std/mean)"""
    ch_mean = np.mean(channel.astype(np.float32))
    return np.std(channel.astype(np.float32)) / ch_mean if ch_mean > 0 else 0


def _get_histogram_cdf(channel_flat):
    """Compute histogram and CDF"""
    hist, _ = np.histogram(channel_flat, bins=256, range=(0, 256))
    hist_norm = hist / np.sum(hist) if np.sum(hist) > 0 else hist
    hist_cdf = np.cumsum(hist_norm)
    return hist_cdf


def _get_percentile_value(hist_cdf, threshold):
    """Get percentile value from CDF"""
    indices = np.where(hist_cdf >= threshold)[0]
    return indices[0] if len(indices) > 0 else (0 if threshold < 0.5 else 255)


def calculate_channel_range(channel):
    """Calculate channel dynamic range"""
    channel_flat = channel.flatten()
    ch_mean, ch_std = np.mean(channel_flat), np.std(channel_flat)
    ch_median = np.median(channel_flat)
    mad = np.median(np.abs(channel_flat - ch_median))

    # Quantiles
    p1, p2_5, p5, p95, p97_5, p99 = np.percentile(channel_flat, [1.0, 2.5, 5, 95, 97.5, 99.0])
    Q1, Q3 = np.percentile(channel_flat, [25, 75])
    IQR = Q3 - Q1

    hist_cdf = _get_histogram_cdf(channel_flat)
    hist_min = _get_percentile_value(hist_cdf, 0.01)
    hist_max = _get_percentile_value(hist_cdf, 0.99)
    main_min = _get_percentile_value(hist_cdf, 0.03)
    main_max = _get_percentile_value(hist_cdf, 0.97)

    # Distribution shape analysis
    try:
        from scipy import stats
        skewness = stats.skew(channel_flat)
    except (ImportError, Exception):
        skewness = np.mean(((channel_flat - ch_mean) / ch_std) ** 3) if ch_std > 0 else 0

    # Adaptive range adjustment
    ch_ratio = calculate_channel_ratio(channel)
    # Increase range_expansion to widen range
    range_expansion = 1.6 if ch_ratio < 0.3 else (1.4 if ch_ratio < 0.4 else (1.1 if ch_ratio > 0.7 else 1.2))

    # Compute candidate range
    std_mult = 2.5 if abs(skewness) < 0.8 else 3.0  # Std multiplier
    candidates_min = [p1, p2_5, max(0, Q1 - 1.5 * IQR), max(0, ch_median - 3.0 * mad),  # IQR and MAD multipliers, p1
                      hist_min, main_min, max(0, ch_mean - ch_std * std_mult)]
    candidates_max = [p99, p97_5, min(255, Q3 + 1.5 * IQR), min(255, ch_median + 3.0 * mad),  # IQR and MAD multipliers, p99
                      hist_max, main_max, min(255, ch_mean + ch_std * std_mult)]

    weights = [0.20, 0.20, 0.20, 0.15, 0.10, 0.10, 0.05]  # Weights for candidates
    ch_min_candidate = np.average(candidates_min, weights=weights)
    ch_max_candidate = np.average(candidates_max, weights=weights)

    # Apply adaptive adjustment
    center = (ch_min_candidate + ch_max_candidate) / 2
    adjusted_range = (ch_max_candidate - ch_min_candidate) * range_expansion
    ch_min = max(0, center - adjusted_range / 2)
    ch_max = min(255, center + adjusted_range / 2)

    # Conservative check
    pixel_values_sorted = np.sort(channel_flat)
    n_pixels = len(pixel_values_sorted)
    actual_min = pixel_values_sorted[int(n_pixels * 0.005)]
    actual_max = pixel_values_sorted[int(n_pixels * 0.995)]

    if (ch_max - ch_min) < (actual_max - actual_min) * 0.8:
        center = (actual_min + actual_max) / 2
        expanded_range = (actual_max - actual_min) * 1.15  # Expansion factor
        ch_min = max(0, center - expanded_range / 2)
        ch_max = min(255, center + expanded_range / 2)

    # Final adjustment
    if ch_min > ch_median * 0.65:
        ch_min = max(0, ch_median * 0.55)
    if ch_max < ch_median * 1.35:
        ch_max = min(255, ch_median * 1.5)

    min_range = max(30, (p95 - p5) * 0.5)
    if (ch_max - ch_min) < min_range:
        center = (ch_min + ch_max) / 2
        ch_min = max(0, center - min_range / 2)
        ch_max = min(255, center + min_range / 2)

    ch_min, ch_max = max(0, int(ch_min)), min(255, int(ch_max))
    if ch_max <= ch_min:
        ch_min, ch_max = max(0, int(ch_median - 20)), min(255, int(ch_median + 20))

    return ch_min, ch_max


def apply_range_mapping(channel, ch_min, ch_max, clahe):
    """Apply range mapping and CLAHE enhancement"""
    channel_normalized = np.clip(channel, ch_min, ch_max).astype(np.float32)

    if ch_max > ch_min:
        channel_mapped = ((channel_normalized - ch_min) / (ch_max - ch_min) * 255.0).astype(np.uint8)
        enhanced_mapped = clahe.apply(channel_mapped)
        enhanced = (enhanced_mapped.astype(np.float32) / 255.0 * (ch_max - ch_min) + ch_min).astype(np.uint8)
    else:
        enhanced = channel_normalized.astype(np.uint8)

    mask = (channel < ch_min) | (channel > ch_max)
    enhanced[mask] = channel[mask]
    return enhanced


def _compute_cdf(channel):
    """Compute channel CDF"""
    hist, _ = np.histogram(channel.flatten(), bins=256, range=(0, 256))
    hist_norm = hist / float(channel.size)
    return np.cumsum(hist_norm) * 255


def histogram_matching(source_image):
    """Histogram matching"""
    matched_image = np.zeros_like(source_image, dtype=np.float32)
    channel_names = ['R', 'G', 'B']

    for ch_idx in range(3):
        source_channel = source_image[:, :, ch_idx].astype(np.float32)
        ch_name = channel_names[ch_idx]
        source_int = np.clip(source_channel, 0, 255).astype(np.uint8)

        # All channels use range-limited method
        print(f"Channel {ch_idx} ({ch_name}): using range calculation")
        ch_min, ch_max = calculate_channel_range(source_channel)
        print(f"  Computed range: [{ch_min}, {ch_max}]")
        cdf = _compute_cdf(source_channel) / 255.0
        matched_image[:, :, ch_idx] = cdf[source_int] * (ch_max - ch_min) + ch_min

    return np.clip(matched_image, 0, 255).astype(np.uint8)


def calculate_channel_ratios(image):
    """Calculate ratio values for three channels"""
    return [calculate_channel_ratio(image[:, :, ch]) for ch in range(3)]


def iterative_average_histogram_matching(source_image, iterations=50, weight=0.12, apply_smoothing=True):
    scorer = ImageQualityScorer()
    current_image = source_image.astype(np.float32)
    prev_score = prev_prev_score = None
    prev_image = None  # Save previous iteration result

    print("Starting iterative enhancement with score-based stopping...")
    print("Using OCM (channel-limited histogram matching) to reduce NIQE")

    for i in range(iterations):
        # OCM (histogram_matching) for channel-limited histogram matching
        enhanced = histogram_matching(current_image.astype(np.uint8)).astype(np.float32)
        # Save current image before update as previous result
        prev_image = current_image.copy()
        current_image = np.clip(weight * enhanced + (1 - weight) * current_image, 0, 255)

        current_score_result = scorer.score(current_image.astype(np.uint8))
        if current_score_result is None:
            print(f"Warning: Cannot compute score after iteration {i + 1}, continuing...")
            continue

        current_score = current_score_result['final_score']
        print(f"Iteration {i + 1}: score={current_score:.4f} "
              f"(mean:{current_score_result['mean_score']:.3f}, "
              f"prop:{current_score_result['prop_score']:.3f}, "
              f"ratio:{current_score_result['ratio_value_score']:.3f})")

        if prev_score is not None and prev_prev_score is not None:
            if current_score < prev_score and prev_score < prev_prev_score:
                print(f"After iteration {i + 1}, detected two consecutive score drops:")
                print(f"  {i - 1}: {prev_prev_score:.4f} -> {i}: {prev_score:.4f} -> {i + 1}: {current_score:.4f}")
                print(f"Stopping iteration, using result before drop (iteration {i})")
                # Use result before drop (image corresponding to prev_score)
                current_image = prev_image
                break

        prev_prev_score, prev_score = prev_score, current_score

    he_result = current_image.astype(np.uint8)
    final_score_result = scorer.score(he_result)
    if final_score_result:
        print(f"\nFinal score after histogram matching: {final_score_result['final_score']:.4f}")

    clahe_result = apply_clahe_enhancement(he_result)
    final_clahe_score_result = scorer.score(clahe_result)

    if final_clahe_score_result:
        print(f"Final score after CLAHE enhancement: {final_clahe_score_result['final_score']:.4f}")

    # Post-processing: slight smoothing to reduce artifacts and lower NIQE
    if apply_smoothing:
        smoothed_result = np.zeros_like(clahe_result, dtype=np.float32)
        for ch_idx in range(3):
            channel = clahe_result[:, :, ch_idx].astype(np.float32)
            # Slight Gaussian blur (sigma=0.5) to reduce artifacts while preserving detail
            smoothed_channel = cv2.GaussianBlur(channel, (3, 3), 0.5)
            # Blend: 90% smoothed + 10% original to preserve detail
            smoothed_result[:, :, ch_idx] = 0.9 * smoothed_channel + 0.1 * channel

        final_result = np.clip(smoothed_result, 0, 255).astype(np.uint8)
        print("Applied slight smoothing to reduce NIQE")
    else:
        # No smoothing, return CLAHE result directly
        final_result = clahe_result
        print("Skipping Gaussian smoothing")

    return final_result


def apply_multi_scale_clahe(channel, ch_min=None, ch_max=None):

    clipLimit = 2.0  # Lower clipLimit to reduce over-enhancement and improve NIQE

    # Adaptive tile sizes based on image dimensions
    # Balanced weights for smoother result and lower NIQE
    h, w = channel.shape
    if min(h, w) < 256:
        tile_sizes = [(4, 4), (6, 6)]
        weights = [0.5, 0.5]  # Balanced weights to reduce over-enhancement
    elif min(h, w) < 512:
        tile_sizes = [(6, 6), (8, 8)]
        weights = [0.5, 0.5]  # Balanced weights
    else:
        tile_sizes = [(8, 8), (12, 12)]
        weights = [0.55, 0.45]  # Slightly favor larger tiles for smoother result

    # Range mapping if limits provided
    if ch_min is not None and ch_max is not None:
        channel_normalized = np.clip(channel, ch_min, ch_max).astype(np.float32)
        if ch_max > ch_min:
            channel_mapped = ((channel_normalized - ch_min) / (ch_max - ch_min) * 255.0).astype(np.uint8)
        else:
            channel_mapped = channel_normalized.astype(np.uint8)
    else:
        channel_mapped = channel

    # Multi-scale CLAHE processing
    enhanced_results = []
    for tile_size in tile_sizes:
        clahe = CLAHE_Replica(clipLimit=clipLimit, tileGridSize=tile_size)
        enhanced = clahe.apply(channel_mapped)
        enhanced_results.append(enhanced.astype(np.float32))

    # Weighted fusion of multi-scale results
    fused = np.zeros_like(enhanced_results[0])
    for enhanced, weight in zip(enhanced_results, weights):
        fused += enhanced * weight

    # Map back to original range if range mapping was used
    if ch_min is not None and ch_max is not None and ch_max > ch_min:
        fused = (fused / 255.0 * (ch_max - ch_min) + ch_min).astype(np.uint8)
        # Keep out-of-range pixels unchanged
        mask = (channel < ch_min) | (channel > ch_max)
        fused[mask] = channel[mask]
    else:
        fused = np.clip(fused, 0, 255).astype(np.uint8)

    return fused


def apply_two_stage_clahe(channel, ch_min=None, ch_max=None):

    clipLimit = 2.0  # Lower clipLimit to reduce over-enhancement and improve NIQE

    # Range mapping if limits provided
    if ch_min is not None and ch_max is not None:
        channel_normalized = np.clip(channel, ch_min, ch_max).astype(np.float32)
        if ch_max > ch_min:
            channel_mapped = ((channel_normalized - ch_min) / (ch_max - ch_min) * 255.0).astype(np.uint8)
        else:
            channel_mapped = channel_normalized.astype(np.uint8)
    else:
        channel_mapped = channel

    # Stage 1: Coarse CLAHE (larger tile size for global contrast)
    h, w = channel.shape
    if min(h, w) < 256:
        coarse_tile = (4, 4)
        fine_tile = (3, 3)
    elif min(h, w) < 512:
        coarse_tile = (8, 8)
        fine_tile = (6, 6)
    else:
        coarse_tile = (12, 12)
        fine_tile = (8, 8)

    clahe_coarse = CLAHE_Replica(clipLimit=clipLimit, tileGridSize=coarse_tile)
    stage1_result = clahe_coarse.apply(channel_mapped).astype(np.float32)

    clahe_fine = CLAHE_Replica(clipLimit=clipLimit, tileGridSize=fine_tile)
    stage2_result = clahe_fine.apply(stage1_result.astype(np.uint8)).astype(np.float32)

    final_result = 0.4 * stage1_result + 0.6 * stage2_result

    if ch_min is not None and ch_max is not None and ch_max > ch_min:
        final_result = (final_result / 255.0 * (ch_max - ch_min) + ch_min).astype(np.uint8)
        mask = (channel < ch_min) | (channel > ch_max)
        final_result[mask] = channel[mask]
    else:
        final_result = np.clip(final_result, 0, 255).astype(np.uint8)

    return final_result


def apply_clahe_enhancement(image):

    ratios = calculate_channel_ratios(image.astype(np.float32))
    channel_names = ['R', 'G', 'B']

    print(f"Improved CLAHE: multi-scale fusion + two-stage, avg ratio={np.mean(ratios):.4f}")
    print(f"All channels use range limit")

    enhanced_channels = []
    for ch_idx in range(3):
        channel = image[:, :, ch_idx].astype(np.uint8)
        ch_name = channel_names[ch_idx]

        # All channels use range limit
        ch_min, ch_max = calculate_channel_range(channel.astype(np.float32))
        ch_ratio = calculate_channel_ratio(channel.astype(np.float32))

        if ch_ratio < 0.5:
            # Low contrast: range mapping + two-stage CLAHE
            print(f"  Channel {ch_name}: range [{ch_min}, {ch_max}] (ratio={ch_ratio:.4f}<0.5) + two-stage CLAHE")
            enhanced_channels.append(apply_two_stage_clahe(channel, ch_min, ch_max))
        elif ch_ratio > 0.6:
            # High contrast: range mapping + multi-scale CLAHE + blend
            print(f"  Channel {ch_name}: range [{ch_min}, {ch_max}] (ratio={ch_ratio:.4f}>0.6) + multi-scale CLAHE + blend")
            enhanced_channel = apply_multi_scale_clahe(channel, ch_min, ch_max)
            # Blend factor to preserve original features and lower NIQE
            blend_factor = min(0.45, (ch_ratio - 0.6) * 0.5)
            enhanced_channels.append((enhanced_channel.astype(np.float32) * (1 - blend_factor) +
                                      channel.astype(np.float32) * blend_factor).astype(np.uint8))
        else:
            # Medium contrast: range mapping + two-stage CLAHE
            print(f"  Channel {ch_name}: range [{ch_min}, {ch_max}] (ratio={ch_ratio:.4f}) + two-stage CLAHE")
            enhanced_channels.append(apply_two_stage_clahe(channel, ch_min, ch_max))

    return np.stack(enhanced_channels, axis=2)


def process_images():
    """Process all images"""
    input_folder = "C:/Users/18438/PythonProject9/UIEB_dataset/OpenDataLab___UIEB/raw"
    output_folder = "C:/Users/18438/PythonProject9/OURS/uieb"

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    image_files = [f for f in os.listdir(input_folder)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))]

    if not image_files:
        print("No image files found")
        return

    print(f"Found {len(image_files)} images to process")

    for image_file in image_files:
        input_path = os.path.join(input_folder, image_file)
        output_path = os.path.join(output_folder, f"{os.path.splitext(image_file)[0]}_enhanced.png")
        print(f"\n{'=' * 70}\nProcessing: {image_file}\n{'=' * 70}")

        image = cv2.imread(input_path)
        if image is None:
            print(f"Cannot read image: {input_path}")
            continue

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        enhanced_image = iterative_average_histogram_matching(image_rgb, iterations=50, weight=0.12)
        cv2.imwrite(output_path, cv2.cvtColor(enhanced_image, cv2.COLOR_RGB2BGR))
        print(f"Image enhanced and saved: {output_path}")

    print("\nAll images processed!")


if __name__ == "__main__":
    process_images()