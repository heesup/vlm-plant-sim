import json
import argparse
import matplotlib
matplotlib.use('Agg') # Force non-interactive backend for headless execution
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import itertools
from pathlib import Path
from PIL import Image

def extract_plot_info(params_path, img_ext=".jpeg"):
    """
    Extract required information from a single params.json file.
    Handles both {stem}.json and {stem}_params.json naming conventions.
    """
    try:
        with open(params_path, 'r') as f:
            data = json.load(f)
            
        # Check for Chl ground truth (MUST exist)
        leaf_optics = data.get('plant_properties', {}).get('leaf_optics', {})
        if 'chlorophyll_content' not in leaf_optics:
            return None
            
        chl = leaf_optics['chlorophyll_content']
            
        # Extract metadata
        metadata = data.get('metadata', {})
        dap = metadata.get('dap')
        if dap is None:
            return None
            
        # Extract plant count (handle structural change)
        pc = data.get('field', {}).get('layout', {}).get('plant_count')
        if pc is None:
            # New structure: count actual plant objects in the first plot
            plots = data.get('field', {}).get('plots', [])
            if plots:
                pc = len(plots[0].get('plants', []))
            else:
                pc = 0
        
        sun = data.get('environment', {}).get('sun', {})
        sun_el = sun.get('elevation_degrees', 0)
        sun_az = sun.get('azimuth_degrees', 0)
        
        # Determine image path
        # Strip _params if present to find matching image
        stem = params_path.stem
        if stem.endswith('_params'):
            stem = stem[:-7]
            
        img_path = params_path.parent / f"{stem}{img_ext}"
        if not img_path.exists():
            # Fallback check
            img_path = params_path.with_suffix(img_ext)
            if not img_path.exists():
                return None
        
        return {
            'img_path': img_path.name,
            'params_path': str(params_path),
            'dap': int(dap),
            'plant_count': pc,
            'chlorophyll': chl,
            'sun_el': sun_el,
            'sun_az': sun_az
        }
    except Exception as e:
        return None

def select_golden_set(data_dir, output_json, output_plot, target_daps, img_ext, debug):
    """Scan directory, select most diverse triplet across target DAPs."""
    print(f"Scanning directory: {data_dir}")
    print(f"Target DAPs: {target_daps}")
    print(f"Image Extension: {img_ext}")
    
    data_path = Path(data_dir)
    # Scan strictly for parameter files
    params_files = list(data_path.glob("*_params.json"))
    
    # Fallback for older naming convention: dap_*.json (but NOT camera/masks)
    if not params_files:
        params_files = [p for p in data_path.glob("dap_*.json") 
                        if not any(x in p.name for x in ["_camera", "_masks", "_boxes"])]
    
    # Exclude root params.json and any already existing golden sets
    params_files = [p for p in params_files if p.name not in ["params.json", "golden_fewshot_set.json"]]
    
    candidates = []
    for p in params_files:
        info = extract_plot_info(p, img_ext)
        if info:
            candidates.append(info)
            
    print(f"Found {len(candidates)} candidates with Chlorophyll ground truth and matching images.")
    
    if not candidates:
        print("No valid candidates found! Exiting.")
        return
        
    df = pd.DataFrame(candidates)
    
    # Verify all target DAPs are present
    groups = {}
    for dap in target_daps:
        subset = df[df['dap'] == dap]
        if subset.empty:
            print(f"Error: No candidates found for DAP {dap}.")
            available_daps = sorted(df['dap'].unique())
            print(f"Available DAPs in dataset: {available_daps}")
            return
        groups[dap] = subset.reset_index(drop=True)

    # 1. Normalize features for diversity calculation
    features = ['plant_count', 'chlorophyll', 'sun_el', 'sun_az']
    df_norm = df.copy()
    for f in features:
        f_min = df[f].min()
        f_max = df[f].max()
        if f_max > f_min:
            df_norm[f] = (df[f] - f_min) / (f_max - f_min)
        else:
            df_norm[f] = 0.0

    # 2. Iterate through all combinations (one from each target DAP)
    # Using the first 3 target DAPs if more are provided, or use all if 3
    comb_daps = target_daps[:3]
    if len(comb_daps) < 3:
        print("Error: Need at least 3 target DAPs for golden set selection.")
        return

    # Pre-calculate normalized vectors for efficiency
    norm_vecs = {}
    for dap in comb_daps:
        subset_orig = groups[dap]
        vecs = []
        for _, row in subset_orig.iterrows():
            # Match indices back to the global normalized dataframe
            match = df_norm[(df_norm['params_path'] == row['params_path'])].iloc[0]
            vecs.append(match[features].values.astype(float))
        norm_vecs[dap] = vecs

    # 2. Vectorized optimization for diversity selection
    print(f"Extracting feature matrices for DAPs {comb_daps}...")
    V1 = np.array(norm_vecs[comb_daps[0]])
    V2 = np.array(norm_vecs[comb_daps[1]])
    V3 = np.array(norm_vecs[comb_daps[2]])

    print(f"Pre-calculating distance matrices...")
    
    # Pairwise distance matrices using broadcasting
    D12 = np.linalg.norm(V1[:, np.newaxis, :] - V2[np.newaxis, :, :], axis=2)
    D23 = np.linalg.norm(V2[:, np.newaxis, :] - V3[np.newaxis, :, :], axis=2)
    D13 = np.linalg.norm(V1[:, np.newaxis, :] - V3[np.newaxis, :, :], axis=2)

    print("Evaluating all combinations using broadcasting...")
    # score[i,j,k] = D12[i,j] + D23[j,k] + D13[i,k]
    score_tensor = D12[:, :, np.newaxis] + D23[np.newaxis, :, :] + D13[:, np.newaxis, :]
    
    best_idx = np.unravel_index(np.argmax(score_tensor), score_tensor.shape)
    best_score = score_tensor[best_idx]
    
    golden_set = [
        groups[comb_daps[i]].loc[best_idx[i]].to_dict() for i in range(3)
    ]
    
    print("\nSelected Golden Set (Diversity Score: {:.3f}):".format(best_score))
    for g in golden_set:
        print(f"DAP {g['dap']}: {g['img_path']} | Count: {g['plant_count']} | Chl: {g['chlorophyll']:.2f} | Sun El: {g['sun_el']:.1f}° | Sun Az: {g['sun_az']:.1f}°")
        
    # Save output
    output_path = Path(output_json)
    # Ensure directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    output_plot_path = Path(output_plot)
    output_plot_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_json, 'w') as f:
        json.dump(golden_set, f, indent=4)
        print(f"\nSaved golden set parameters to {output_json}")
        
    if debug:
        # Simple plot: Chlorophyll vs Plant Count with Golden Set highlighted
        plt.figure(figsize=(6, 6))
        plt.scatter(df['plant_count'], df['chlorophyll'], alpha=0.3, color='gray', label='Candidates')
        
        g_counts = [g['plant_count'] for g in golden_set]
        g_chls = [g['chlorophyll'] for g in golden_set]
        plt.scatter(g_counts, g_chls, color='red', s=150, edgecolor='black', label='Golden Set', zorder=5)
        
        for g in golden_set:
            plt.annotate(f"DAP {g['dap']}", (g['plant_count'], g['chlorophyll']), xytext=(5,5), textcoords='offset points')

        plt.title("Golden Set Selection: Chlorophyll vs Plant Count")
        plt.xlabel("Plant Count")
        plt.ylabel("Chlorophyll Content")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(output_plot)
        print(f"Saved visualization to {output_plot}")

        # Image Grid
        num_images = len(golden_set)
        fig, axes = plt.subplots(1, num_images, figsize=(10, 6))
        
        for ax, g in zip(axes, golden_set):
            img_p = Path(g['params_path']).parent / g['img_path']
            if img_p.exists():
                img = Image.open(img_p)
                ax.imshow(img)
                # Structured multi-line title for clarity
                title = (f"DAP {g['dap']}: {g['img_path']}\n"
                         f"Count: {g['plant_count']} | Chl: {g['chlorophyll']:.2f}\n"
                         f"Sun El: {g['sun_el']:.1f}° | Sun Az: {g['sun_az']:.1f}°")
                ax.set_title(title, fontsize=9, pad=10)
            else:
                ax.text(0.5, 0.5, 'Img Not Found', ha='center', va='center')
            ax.axis('off')
        
        plt.subplots_adjust(wspace=0.1)
        img_out = str(Path(output_plot).with_name(Path(output_plot).stem + "_images.png"))
        plt.savefig(img_out, dpi=300, bbox_inches='tight')
        print(f"Saved image grid to {img_out}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--out_json", type=str, default="golden_fewshot_set.json")
    parser.add_argument("--out_plot", type=str, default="golden_set_distribution.png")
    parser.add_argument("--target_daps", type=str, default="10,50,90", help="Comma-separated DAPs (at least 3)")
    parser.add_argument("--img_ext", type=str, default=".jpeg", help="Image extension including dot")
    parser.add_argument("--debug", action="store_true", help="Generate debug visualizations")
    args = parser.parse_args()
    
    daps = [int(d.strip()) for d in args.target_daps.split(",")]
    select_golden_set(args.data_dir, args.out_json, args.out_plot, daps, args.img_ext, args.debug)

"""
python generate_golden_set_v2.py --data_dir data/raw/2025_Davis/real_ortho_chl --img_ext .png --target_daps 10,49,87 --out_json data/raw/2025_Davis/real_ortho_chl/golden_fewshot_set.json --debug
Scanning directory: data/raw/2025_Davis/real_ortho_chl
"""