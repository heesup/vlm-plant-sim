import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import re
import glob
import json
import argparse
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score, mean_squared_error
from pathlib import Path

# -----------------------------------------------------------------------------
# Configuration (2024 Dataset)
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
GROUND_TRUTH_PATH = str(PROJECT_ROOT / "data/raw/2024_Davis_Real/HELIOS_2024/Heesup_REAL_Ground_Truth_CCI_2024.csv")
EVAL_RESULTS_DIR = str(PROJECT_ROOT / "notebooks/evaluation_results/real_cropped_2024")
BASE_OUTPUT_DIR = os.path.join(EVAL_RESULTS_DIR, "summary_analysis")


# Field layout orientation (2024)
BED_MAP = {4: 0, 3: 1}  # Bed index to Grid Column
TIER_MAP = {t: 15 - t for t in range(1, 16)}  # Tier 15 -> 0, Tier 1 -> 14

# -----------------------------------------------------------------------------
# Modeling Logic
# -----------------------------------------------------------------------------
def sigmoid(x, L, k, x0):
    return L / (1 + np.exp(-k * (x - x0)))

def linear(x, m, c):
    return m * x + c

def fit_model_for_group(group, model_type='sigmoid'):
    x = group['DAP'].values
    y = group['Chl'].values
    if len(x) < 2: return None
    if model_type == 'sigmoid':
        if len(x) < 3: return None
        L_init, k_init, x0_init = max(y) * 1.5, 0.05, 60
        try:
            popt, _ = curve_fit(sigmoid, x, y, p0=[L_init, k_init, x0_init], maxfev=20000, bounds=(0, [200.0, 1.0, 200]))
            return popt
        except: return None
    elif model_type == 'linear':
        try: return np.polyfit(x, y, 1)
        except: return None
    return None

def predict(x, params, model_type='sigmoid'):
    if params is None: return None
    try:
        if model_type == 'sigmoid': 
            val = sigmoid(x, *params)
        elif model_type == 'linear': 
            val = linear(x, *params)
        else: return None
        # Ensure result is finite and non-negative
        if hasattr(val, '__iter__'):
            val = np.array(val)
            val[~np.isfinite(val)] = 0
            return np.maximum(0, val)
        return val if (np.isfinite(val) and val >= 0) else 0
    except: return 0

# -----------------------------------------------------------------------------
# Main Processing
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Model CCI from DAP (2024) and evaluate against CV models.")
    parser.add_argument("--model", type=str, choices=["sigmoid", "linear", "NN"], default="sigmoid")
    parser.add_argument("--method", type=str, default="Method5")
    args = parser.parse_args()

    model_type, method_filter = args.model, args.method
    output_dir = os.path.join(BASE_OUTPUT_DIR, model_type, method_filter)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"2024 Strategy: {model_type}, Method: {method_filter}")
    
    # Load and Pre-process GT
    df_gt = pd.read_csv(GROUND_TRUTH_PATH)
    df_gt['DAP'] = pd.to_numeric(df_gt['DAP'].astype(str).str.extract(r'(\d+)', expand=False), errors='coerce')
    df_gt = df_gt.dropna(subset=['DAP', 'Chl'])
    df_gt['DAP'] = df_gt['DAP'].astype(int)
    
    models = {}
    fig_fit, axes_fit = plt.subplots(15, 2, figsize=(12, 45), constrained_layout=True)
    fig_fit.suptitle(f"2024 {model_type.capitalize()} Strategy: Chlorophyll vs DAP", fontsize=20)
    
    groups = df_gt.groupby(['Bed', 'Tier'])
    for (bed, tier), group in groups:
        if bed not in BED_MAP or tier not in TIER_MAP: continue
        col, row = BED_MAP[bed], TIER_MAP[tier]
        ax = axes_fit[row, col]
        ax.scatter(group['DAP'], group['Chl'], color='red', label='Data')
        
        if model_type in ['sigmoid', 'linear']:
            popt = fit_model_for_group(group, model_type=model_type)
            if popt is not None:
                models[(bed, tier)] = popt
                x_fit = np.linspace(group['DAP'].min(), group['DAP'].max(), 100)
                y_fit = predict(x_fit, popt, model_type=model_type)
                ax.plot(x_fit, y_fit, 'b-', label='Fit')
        else: # NN
            models[(bed, tier)] = group
            
        ax.set_title(f"Bed {bed}, Tier {tier}")
        if (bed, tier) in models: ax.legend()

    plt.savefig(os.path.join(output_dir, f"gt_fittings_{model_type}.png"), dpi=100); plt.close()

    # -------------------------------------------------------------------------
    # Evaluation
    # -------------------------------------------------------------------------
    model_dirs = [d for d in os.listdir(EVAL_RESULTS_DIR) if os.path.isdir(os.path.join(EVAL_RESULTS_DIR, d)) and d != "summary_analysis"]
    
    for model_name in model_dirs:
        print(f"Processing model: {model_name}...")
        all_raw_estimations = []
        model_path = os.path.join(EVAL_RESULTS_DIR, model_name)
        json_files = glob.glob(os.path.join(model_path, "*.json"))
        
        for jf in json_files:
            bn = os.path.basename(jf)
            match = re.search(r"dap_(\d+)_plot_(\d+)_(\d+)", bn)
            if not match: continue
            dap, bed, tier = map(int, match.groups())
            if bed not in BED_MAP or tier not in TIER_MAP or (bed, tier) not in models: continue
            
            try:
                with open(jf, 'r') as f: data = json.load(f)
                leaf_optics = data.get('plant_properties', {}).get('leaf_optics', {})
                est_chl_raw = leaf_optics.get('chlorophyll_content')
                if est_chl_raw is None: continue
                if isinstance(est_chl_raw, dict):
                    params = est_chl_raw.get('distribution', {}).get('params', {})
                    est_chl = params.get('value') or ((params.get('min', 0) + params.get('max', 0)) / 2.0)
                else: est_chl = est_chl_raw

                method_match = re.search(r"(Method\d)", bn)
                all_raw_estimations.append({
                    'DAP': dap, 'Bed': bed, 'Tier': tier,
                    'Estimated_Chlorophyll': est_chl,
                    'Method': method_match.group(1) if method_match else "unknown",
                    'Filename': bn
                })
            except: continue
                
        if not all_raw_estimations: continue
        df_all = pd.DataFrame(all_raw_estimations)
        
        # Method Consensus (Averaging) BEFORE matching
        if method_filter == "average":
            df_consensus = df_all.groupby(['DAP', 'Bed', 'Tier'])['Estimated_Chlorophyll'].mean().reset_index()
        else:
            df_consensus = df_all[df_all['Filename'].str.contains(method_filter)]
            
        # Matching Logic
        final_matched_data = []
        for (bed, tier), sensing_group in df_consensus.groupby(['Bed', 'Tier']):
            if (bed, tier) not in models: continue
            
            if model_type in ['sigmoid', 'linear']:
                params = models[(bed, tier)]
                gt_group = df_gt[(df_gt['Bed'] == bed) & (df_gt['Tier'] == tier)]
                for _, row in sensing_group.iterrows():
                    true_val = predict(row['DAP'], params, model_type=model_type)
                    if true_val is not None and np.isfinite(true_val):
                        final_matched_data.append({**row.to_dict(), 'Ground_Truth_Chl': float(true_val)})
            else: # NN Mode - Lesser Set to Larger Set Matching
                gt_group = models[(bed, tier)]
                n_gt, n_s = len(gt_group), len(sensing_group)
                
                if n_gt <= n_s: # Match from each Ground Truth (lesser) to its nearest sensing estimation (larger)
                    for _, src_row in gt_group.iterrows():
                        best_match = sensing_group.loc[(sensing_group['DAP'] - src_row['DAP']).abs().idxmin()]
                        final_matched_data.append({
                            'Bed': bed, 'Tier': tier, 'DAP': best_match['DAP'],
                            'Estimated_Chlorophyll': best_match['Estimated_Chlorophyll'],
                            'Ground_Truth_Chl': src_row['Chl']
                        })
                else: # Match from each Estimation (lesser) to its nearest ground truth (larger)
                    for _, src_row in sensing_group.iterrows():
                        best_match = gt_group.loc[(gt_group['DAP'] - src_row['DAP']).abs().idxmin()]
                        final_matched_data.append({
                            'Bed': bed, 'Tier': tier, 'DAP': src_row['DAP'],
                            'Estimated_Chlorophyll': src_row['Estimated_Chlorophyll'],
                            'Ground_Truth_Chl': best_match['Chl']
                        })

        if not final_matched_data: continue
        df_eval = pd.DataFrame(final_matched_data)

        # Plots
        fig_eval, axes_eval = plt.subplots(15, 2, figsize=(12, 45), constrained_layout=True)
        fig_eval.suptitle(f"Ground Truth ({model_type}) vs Estimated Chlorophyll - {model_name} (2024)", fontsize=20)
        for (bed, tier), sub_df in df_eval.groupby(['Bed', 'Tier']):
            ax = axes_eval[TIER_MAP[tier], BED_MAP[bed]]
            X, Y = sub_df['Ground_Truth_Chl'], sub_df['Estimated_Chlorophyll']
            ax.scatter(X, Y, alpha=0.7)
            if len(X) > 1:
                m, c = np.polyfit(X, Y, 1)
                ax.plot(np.array([X.min(), X.max()]), m*np.array([X.min(), X.max()])+c, 'r-')
                ax.text(0.05, 0.95, f"R2: {r2_score(Y, m*X+c):.2f}\nRMSE: {np.sqrt(mean_squared_error(Y, m*X+c)):.2f}", 
                        transform=ax.transAxes, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.8))
            ax.set_title(f"Bed {bed}, Tier {tier}")
        plt.savefig(os.path.join(output_dir, f"{model_name}_grid.png"), dpi=100); plt.close()
        
        plt.figure(figsize=(10, 8))
        X, Y = df_eval['Ground_Truth_Chl'], df_eval['Estimated_Chlorophyll']
        plt.scatter(X, Y, c=df_eval['DAP'], cmap='viridis', alpha=0.6); plt.colorbar(label='DAP')
        m_agg, c_agg = np.polyfit(X, Y, 1)
        plt.plot(np.array([X.min(), X.max()]), m_agg*np.array([X.min(), X.max()])+c_agg, 'r-')
        plt.text(0.05, 0.95, f"R2: {r2_score(Y, m_agg*X+c_agg):.2f}\nRMSE: {np.sqrt(mean_squared_error(Y, m_agg*X+c_agg)):.2f}\nBias: {np.mean(Y-X):.2f}", 
                 transform=plt.gca().transAxes, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.8))
        plt.title(f"2024 Aggregated Performance ({model_type}): {model_name}")
        plt.xlabel("Ground truth Chlorophyll"); plt.ylabel("Estimation"); plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(output_dir, f"{model_name}_aggregated.png"), dpi=150); plt.close()

if __name__ == "__main__":
    main()
