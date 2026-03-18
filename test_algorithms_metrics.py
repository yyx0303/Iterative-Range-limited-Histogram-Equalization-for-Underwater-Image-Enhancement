"""
Algorithm metrics evaluation script
Evaluates strength3, BHEFPL, fusion, TIP2016, UDCP, litenet, raunet, ibla on UIEB, EUVP, UFO, Challenge or Challenging datasets
Metrics: PSNR, SSIM, MAE, UIQM, UCIQE, NIQE, AG (no-reference)
Note: Challenge/Challenging datasets only compute no-reference metrics UIQM, UCIQE, AG
"""

import os
import cv2
import numpy as np
from tqdm import tqdm
import pandas as pd
from uiqm import getUIQM
from uciqe import getUCIQE
from niqe import getNIQE
from basic import metric_psnr, metric_ssim, metric_mae



def calculate_ag(image):
    """
    Calculate Average Gradient (AG)
    AG measures image sharpness and edge information
    
    Args:
        image: Image array (RGB format)
    
    Returns:
        float: AG value
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = image.astype(np.uint8)
    
    # Compute horizontal and vertical gradients using Sobel
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    
    return float(np.mean(grad_mag))

# Algorithm display name mapping (for output)
ALGORITHM_DISPLAY_NAMES = {
    'TIP2016': 'Underwater Image Enhancement by Dehazing With Minimum Information Loss and Histogram Distribution Prior',
    # Add other algorithm display names here
}


def is_challenge_dataset(dataset_name):
    """
    Check if dataset is Challenge/Challenging
    
    Args:
        dataset_name: Dataset name
    
    Returns:
        bool: True if Challenge or Challenging, else False
    """
    if dataset_name is None:
        return False
    return dataset_name.lower() in ['challenge', 'challenging']


def get_existing_path(*paths):
    """
    Select first existing path from multiple paths
    
    Args:
        *paths: Multiple paths (Path objects or strings)
    
    Returns:
        Path: First existing path, or first path if none exist
    """
    from pathlib import Path
    for path in paths:
        path_obj = Path(path) if not isinstance(path, Path) else path
        if path_obj.exists():
            return path_obj
    # Return first path if none exist (caller handles error)
    return Path(paths[0]) if not isinstance(paths[0], Path) else paths[0]


def get_image_name_mapping(result_folder, reference_folder, algorithm_name=None):
    """
    Get filename mapping between result and reference images
    Handles different naming formats (e.g. strength3's _enhanced suffix)
    
    Args:
        result_folder: Result images folder path
        reference_folder: Reference images folder path
        algorithm_name: Algorithm name (for dm, only process _enhanced suffix files)
    """
    # Get result file list
    all_result_files = [f for f in os.listdir(result_folder) 
                       if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    # For dm algorithm, only process _enhanced suffix files
    if algorithm_name and algorithm_name.lower() == 'dm':
        result_files = [f for f in all_result_files 
                       if f.lower().endswith(('_enhanced.png', '_enhanced.jpg', '_enhanced.jpeg'))]
    else:
        result_files = all_result_files
    
    reference_files = {f: f for f in os.listdir(reference_folder) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))}
    
    mapping = {}
    for result_file in result_files:
        # Try direct match
        if result_file in reference_files:
            mapping[result_file] = result_file
        else:
            # Try removing _enhanced suffix
            base_name = result_file.replace('_enhanced.png', '.png')
            base_name = base_name.replace('_enhanced.jpg', '.jpg')
            base_name = base_name.replace('_enhanced.jpeg', '.jpeg')
            
            if base_name in reference_files:
                mapping[result_file] = base_name
            else:
                # Try other matching if still not found
                # Extract base name (remove all suffixes)
                base = os.path.splitext(result_file)[0]
                base = base.replace('_enhanced', '')
                
                # Find matching reference file
                for ref_file in reference_files.keys():
                    ref_base = os.path.splitext(ref_file)[0]
                    if base == ref_base:
                        mapping[result_file] = ref_file
                        break
    
    return mapping


def evaluate_algorithm(algorithm_name, result_folder, reference_folder, dataset_name=None):
    """
    Evaluate metrics for a single algorithm
    
    Args:
        algorithm_name: Algorithm name
        result_folder: Result images folder path
        reference_folder: Reference images folder path (None for Challenge dataset)
        dataset_name: Dataset name (optional)
    
    Returns:
        dict: Dictionary containing all metrics
    """
    if not os.path.exists(result_folder):
        print(f"Warning: Result folder does not exist: {result_folder}")
        return None
    
    # Check if Challenge/Challenging dataset (no-reference metrics only)
    is_challenge = is_challenge_dataset(dataset_name)
    
    if not is_challenge:
        # Non-Challenge datasets need reference images
        if not reference_folder or not os.path.exists(reference_folder):
            print(f"Warning: Reference folder does not exist: {reference_folder}")
            return None
        
        # Get filename mapping
        file_mapping = get_image_name_mapping(result_folder, reference_folder, algorithm_name)
        
        # Statistics (for dm algorithm, only count _enhanced suffix files)
        all_result_files = [f for f in os.listdir(result_folder) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if algorithm_name and algorithm_name.lower() == 'dm':
            result_files_count = len([f for f in all_result_files 
                                     if f.lower().endswith(('_enhanced.png', '_enhanced.jpg', '_enhanced.jpeg'))])
        else:
            result_files_count = len(all_result_files)
        reference_files_count = len([f for f in os.listdir(reference_folder) 
                                    if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        if len(file_mapping) == 0:
            print(f"Warning: No matching image files found for algorithm {algorithm_name}")
            print(f"  Result folder image count: {result_files_count}")
            print(f"  Reference folder image count: {reference_files_count}")
            return None
        
        print(f"\nEvaluating algorithm: {algorithm_name}")
        print(f"  Result folder image count: {result_files_count}")
        print(f"  Reference folder image count: {reference_files_count}")
        print(f"  Successfully matched images: {len(file_mapping)}")
        
        if len(file_mapping) < result_files_count:
            print(f"  Warning: {result_files_count - len(file_mapping)} images have no reference, will skip")
        
        # Process each image (with-reference metrics)
        files_to_process = [(result_file, ref_file) for result_file, ref_file in file_mapping.items()]
    else:
        # Challenge dataset: process result images only, no reference needed
        all_result_files = [f for f in os.listdir(result_folder) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # For dm algorithm, only process _enhanced suffix files
        if algorithm_name and algorithm_name.lower() == 'dm':
            result_files = [f for f in all_result_files 
                           if f.lower().endswith(('_enhanced.png', '_enhanced.jpg', '_enhanced.jpeg'))]
        else:
            result_files = all_result_files
        
        if len(result_files) == 0:
            print(f"Warning: No image files in result folder: {result_folder}")
            return None
        
        print(f"\nEvaluating algorithm: {algorithm_name} (Challenge/Challenging - no-reference metrics only)")
        print(f"  Result folder image count: {len(result_files)}")
        
        # Process each image (no-reference metrics)
        files_to_process = [(result_file, None) for result_file in result_files]
    
    # Store all metrics
    psnr_values = []
    ssim_values = []
    mae_values = []
    uiqm_values = []
    uciqe_values = []
    niqe_values = []
    ag_values = []
    
    # Process each image
    for result_file, ref_file in tqdm(files_to_process, desc=f"Processing {algorithm_name}"):
        result_path = os.path.join(result_folder, result_file)
        
        # Read result image
        result_img = cv2.imread(result_path)
        
        if result_img is None:
            print(f"Warning: Cannot read result image: {result_path}")
            continue
        
        try:
            # If not Challenge dataset, compute with-reference metrics
            if not is_challenge and ref_file is not None:
                ref_path = os.path.join(reference_folder, ref_file)
                ref_img = cv2.imread(ref_path)
                
                if ref_img is None:
                    print(f"Warning: Cannot read reference image: {ref_path}, skipping")
                    continue
                
                # Ensure image dimensions match (for PSNR)
                if result_img.shape != ref_img.shape:
                    ref_img = cv2.resize(ref_img, (result_img.shape[1], result_img.shape[0]))
                
                # Compute PSNR (with-reference)
                psnr = metric_psnr(ref_img, result_img)
                psnr_values.append(psnr)
                
                # Compute SSIM (with-reference)
                ssim = metric_ssim(ref_img, result_img)
                ssim_values.append(ssim)
                
                # Compute MAE (with-reference)
                mae = metric_mae(ref_img, result_img)
                mae_values.append(mae)

            # Convert BGR to RGB before no-reference metrics
            result_img_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
            
            # Compute UIQM (no-reference)
            uiqm = getUIQM(result_img_rgb)
            uiqm_values.append(uiqm)
            
            # Compute UCIQE (no-reference)
            uciqe = getUCIQE(result_img_rgb)
            uciqe_values.append(uciqe)
            
            # Compute AG (no-reference) - use RGB format
            ag = calculate_ag(result_img_rgb)
            ag_values.append(ag)
            
            # Also compute NIQE if not Challenge dataset
            if not is_challenge:
                niqe = getNIQE(result_img_rgb)
                niqe_values.append(niqe)
            
        except Exception as e:
            print(f"Warning: Error processing image {result_file}: {e}, skipping")
            continue
    
    # Get display name (use mapping if exists, else original name)
    display_name = ALGORITHM_DISPLAY_NAMES.get(algorithm_name, algorithm_name)
    
    # Compute averages
    num_images = len(uiqm_values) if uiqm_values else 0
    results = {
        'dataset': dataset_name if dataset_name else 'Unknown',
        'algorithm': display_name,  # Use display name
        'num_images': num_images,
        'PSNR': np.mean(psnr_values) if psnr_values and not is_challenge else None,
        'SSIM': np.mean(ssim_values) if ssim_values and not is_challenge else None,
        'MAE': np.mean(mae_values) if mae_values and not is_challenge else None,
        'UIQM': np.mean(uiqm_values) if uiqm_values else 0,
        'UCIQE': np.mean(uciqe_values) if uciqe_values else 0,
        'NIQE': np.mean(niqe_values) if niqe_values and not is_challenge else None,
        'AG': np.mean(ag_values) if ag_values else 0,
    }
    
    return results


def get_dataset_config(dataset_name):
    """
    Get dataset configuration
    
    Args:
        dataset_name: Dataset name ('UIEB', 'EUVP', 'UFO', 'Challenge' or 'Challenging')
    
    Returns:
        dict: Reference image paths and algorithm result paths
    """
    from pathlib import Path
    
    # Dataset reference image path config
    # Challenge/Challenging datasets need no reference, no-reference metrics only
    dataset_reference_paths = {
        'UIEB': r"C:\Users\18438\PythonProject9\UIEB_dataset\OpenDataLab___UIEB\reference",
        'EUVP': r"D:\EUVP\EUVP Dataset\test_samples\GTr",
        'UFO': r"D:\UFO-120\train_val\hr",
        'Challenge': None,  # Challenge needs no reference
        'Challenging': None,  # Challenging needs no reference
    }
    
    # Lowercase dataset name (for paths)
    dataset_name_lower = dataset_name.lower()
    
    # Base path
    base_path = Path(r"C:\Users\18438\PythonProject9")
    
    # Algorithm config: name -> result folder path (dynamic per dataset)
    # Based on basic.py, dm/infer.py, raunet/quick_test.py output paths
    # For UFO, strength3 uses fixed ufo folder
    # For Challenge, use challenging as folder name
    if dataset_name == 'UFO':
        algorithms = {
            'strength3': base_path / 'OURS' / 'ufo',
            'fusion': base_path / 'fusion' / dataset_name_lower,
            'TIP2016': base_path / 'TIP2016' / dataset_name_lower,
            'UDCP': base_path / 'UDCP' / dataset_name_lower,
            'litenet': base_path / 'litenet' / dataset_name_lower,
            'dm': base_path / 'DM' / dataset_name_lower,
            'raunet': base_path / 'RAUNET' / dataset_name_lower,
            'ibla': base_path / 'ibla' / dataset_name_lower,
            'cclnet': base_path / 'cclnet' / dataset_name_lower,
        }
    elif is_challenge_dataset(dataset_name):
        # Challenge/Challenging use challenging as folder name
        # strength3 supports both challenge and challenging folder names
        strength3_path = get_existing_path(
            base_path / 'OURS' / 'challenging',
            base_path / 'OURS' / 'challenge'
        )
        algorithms = {
            'strength3': strength3_path,
            'fusion': base_path / 'fusion' / 'challenging-60',
            'TIP2016': base_path / 'TIP2016' / 'challenging',
            'UDCP': base_path / 'UDCP' / 'challenging',
            'litenet': base_path / 'litenet' / 'challenging',
            'dm': base_path / 'DM' / 'challenging-60',
            'raunet': base_path / 'RAUNET' / 'challenging',
            'ibla': base_path / 'ibla' / 'challenging',
            'cclnet': base_path / 'cclnet' / 'challenging',
        }
    else:
        algorithms = {
            'strength3': base_path / 'OURS' / dataset_name_lower,
            'fusion': base_path / 'fusion' / dataset_name_lower,
            'TIP2016': base_path / 'TIP2016' / dataset_name_lower,
            'UDCP': base_path / 'UDCP' / dataset_name_lower,
            'litenet': base_path / 'litenet' / dataset_name_lower,
            'dm': base_path / 'DM' / dataset_name_lower,
            'raunet': base_path / 'RAUNET' / dataset_name_lower,
            # IBLA traditional algorithm path (matches ibla/euvp, ibla/uieb)
            'ibla': base_path / 'ibla' / dataset_name_lower,
            'cclnet': base_path / 'cclnet' / dataset_name_lower,
        }
    
    # Convert to string paths
    algorithms_str = {k: str(v) for k, v in algorithms.items()}
    
    return {
        'reference_folder': dataset_reference_paths.get(dataset_name),
        'algorithms': algorithms_str
    }


def select_dataset():
    """Let user select dataset"""
    print("="*80)
    print("Algorithm Metrics Evaluation Script")
    print("="*80)
    print("Select dataset:")
    print()
    print("  1. UIEB")
    print("  2. EUVP")
    print("  3. UFO")
    print("  4. Challenge / Challenging")
    print()
    
    while True:
        choice = input("Enter option (1, 2, 3 or 4): ").strip()
        
        if choice == '1':
            return 'UIEB'
        elif choice == '2':
            return 'EUVP'
        elif choice == '3':
            return 'UFO'
        elif choice == '4':
            # Default to 'Challenge', code supports both 'Challenge' and 'Challenging'
            return 'Challenge'
        else:
            print("Invalid input, please enter 1, 2, 3 or 4.")


def main():
    """Main function"""
    # Select dataset
    dataset_name = select_dataset()
    
    # Get dataset config
    dataset_config = get_dataset_config(dataset_name)
    reference_folder = dataset_config['reference_folder']
    algorithms = dataset_config['algorithms']
    
    # Challenge/Challenging datasets need no reference images
    is_challenge = is_challenge_dataset(dataset_name)
    
    if not is_challenge:
        if not reference_folder or not os.path.exists(reference_folder):
            print(f"Error: Reference folder for dataset {dataset_name} does not exist: {reference_folder}")
            return
    
    print(f"\nSelected dataset: {dataset_name}")
    if is_challenge:
        print(f"Reference path: None (Challenge/Challenging - no-reference metrics only)")
    else:
        print(f"Reference path: {reference_folder}")
    print("\nAlgorithm result paths (auto-configured by dataset):")
    for alg_name, alg_path in algorithms.items():
        display_name = ALGORITHM_DISPLAY_NAMES.get(alg_name, alg_name)
        print(f"  {display_name}: {alg_path}")
    print("="*80)
    
    # Show menu and let user select algorithms
    print("\nSelect algorithms to evaluate (comma-separated numbers, or 'all' for all):")
    print()
    
    algorithm_list = list(algorithms.keys())
    for idx, alg_name in enumerate(algorithm_list, start=1):
        display_name = ALGORITHM_DISPLAY_NAMES.get(alg_name, alg_name)
        print(f"  {idx}. {display_name}")
    print(f"  {len(algorithm_list) + 1}. All algorithms")
    print()
    
    while True:
        choice = input("Enter option(s) (comma-separated): ").strip()
        
        if choice.lower() == 'all' or choice == str(len(algorithm_list) + 1):
            # Select all algorithms
            selected_algorithms = algorithms
            break
        elif ',' in choice:
            # Multiple selection
            try:
                indices = [int(x.strip()) for x in choice.split(',')]
                selected_algorithms = {}
                for idx in indices:
                    if 1 <= idx <= len(algorithm_list):
                        alg_name = algorithm_list[idx - 1]
                        selected_algorithms[alg_name] = algorithms[alg_name]
                    elif idx == len(algorithm_list) + 1:
                        # If "all" selected, choose all algorithms
                        selected_algorithms = algorithms
                        break
                    else:
                        print(f"Warning: Index {idx} out of range, ignored")
                
                if selected_algorithms:
                    break
                else:
                    print("No valid algorithm selected, please try again.")
            except ValueError:
                print("Invalid format, enter numbers or comma-separated numbers.")
        else:
            # Single selection
            try:
                idx = int(choice)
                if 1 <= idx <= len(algorithm_list):
                    alg_name = algorithm_list[idx - 1]
                    selected_algorithms = {alg_name: algorithms[alg_name]}
                    break
                elif idx == len(algorithm_list) + 1:
                    selected_algorithms = algorithms
                    break
                else:
                    print(f"Index {idx} out of range, enter 1-{len(algorithm_list) + 1}.")
            except ValueError:
                print("Invalid format, enter a number.")
    
    # Show selected algorithms (display names)
    selected_display_names = [ALGORITHM_DISPLAY_NAMES.get(alg, alg) for alg in selected_algorithms.keys()]
    print(f"\nSelected {len(selected_algorithms)} algorithm(s) for evaluation: {', '.join(selected_display_names)}")
    print("="*80)
    
    # Store all results
    all_results = []
    
    # Evaluate selected algorithms
    for alg_name, result_folder in selected_algorithms.items():
        result = evaluate_algorithm(alg_name, result_folder, reference_folder, dataset_name)
        if result:
            all_results.append(result)
    
    # Create result DataFrame
    if all_results:
        df = pd.DataFrame(all_results)
        
        # Reorder columns by dataset type
        if is_challenge:
            # Challenge/Challenging: UIQM, UCIQE, AG only
            columns_order = ['dataset', 'algorithm', 'num_images', 
                            'UIQM', 'UCIQE', 'AG']
        else:
            # Other datasets: all metrics
            columns_order = ['dataset', 'algorithm', 'num_images', 
                            'PSNR', 'SSIM', 'MAE',
                            'UIQM', 'UCIQE', 'NIQE', 'AG']
        df = df[columns_order]
        
        # Print results
        print("\n" + "="*80)
        print("Evaluation Results Summary")
        print("="*80)
        print(df.to_string(index=False))
        
        # Save to CSV (filename includes dataset)
        output_file = f'algorithm_metrics_results_{dataset_name.lower()}.csv'
        df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\nResults saved to: {output_file}")
        
        # Print brief statistics
        print("\n" + "="*80)
        print("Brief Statistics (Average)")
        print("="*80)
        if is_challenge:
            # Challenge/Challenging: UIQM, UCIQE, AG only
            print(f"{'Dataset':<10} {'Algorithm':<15} {'UIQM':<10} {'UCIQE':<10} {'AG':<10}")
            print("-"*65)
            for _, row in df.iterrows():
                print(f"{row['dataset']:<10} "
                      f"{row['algorithm']:<15} "
                      f"{row['UIQM']:<10.4f} "
                      f"{row['UCIQE']:<10.4f} "
                      f"{row['AG']:<10.4f}")
        else:
            # Other datasets: all metrics
            print(f"{'Dataset':<10} {'Algorithm':<15} {'PSNR':<10} {'SSIM':<10} {'MAE':<10} {'UIQM':<10} {'UCIQE':<10} {'NIQE':<10} {'AG':<10}")
            print("-"*110)
            for _, row in df.iterrows():
                psnr_str = f"{row['PSNR']:.4f}" if pd.notna(row['PSNR']) else "N/A"
                ssim_str = f"{row['SSIM']:.4f}" if pd.notna(row['SSIM']) else "N/A"
                mae_str = f"{row['MAE']:.4f}" if pd.notna(row['MAE']) else "N/A"
                print(f"{row['dataset']:<10} "
                      f"{row['algorithm']:<15} "
                      f"{psnr_str:<10} "
                      f"{ssim_str:<10} "
                      f"{mae_str:<10} "
                      f"{row['UIQM']:<10.4f} "
                      f"{row['UCIQE']:<10.4f} "
                      f"{row['NIQE']:<10.4f} "
                      f"{row['AG']:<10.4f}")
    else:
        print("No algorithms were successfully evaluated")


if __name__ == "__main__":
    main()

