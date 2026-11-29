import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import argparse
from pathlib import Path

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
GROUND_TRUTH_PATH = PROJECT_ROOT / "data/raw/2025_Davis/Davis_2025_Chlorophyll_scaled.csv"
OUTPUT_DIR = PROJECT_ROOT / "data/processed"
CSV_OUTPUT_FILE = OUTPUT_DIR / "interpolated_ch_real_ortho_2025.csv"
PLOT_OUTPUT_FILE = OUTPUT_DIR / "interpolated_ch_real_ortho_2025.png"

# Target DAPs for interpolation/extrapolation
TARGET_DAPS = [10, 28, 49, 70, 87]

# Field layout mapping (reused from model_cci_sigmoid.py)
BED_MAP = {3: 0, 2: 1}  # Bed index to Grid Column
TIER_MAP = {t: 13 - t for t in range(2, 14)}  # Tier index to Grid Row

# -----------------------------------------------------------------------------
# Modeling Functions
# -----------------------------------------------------------------------------
# Minimum physiologically plausible chlorophyll value (µg/cm²)
CHL_MIN = 15.0

def sigmoid(x, L, k, x0, b):
    """Sigmoid with a baseline offset b to prevent zero-floor extrapolations."""
    return b + L / (1 + np.exp(-k * (x - x0)))

def poly3(x, a, b, c):
    """3rd order polynomial passing through (0, CHL_MIN)."""
    return a * x**3 + b * x**2 + c * x + CHL_MIN

def fit_model(group, method='sigmoid'):
    x = group['DAP'].values
    y = group['Chl ug/cm^-2'].values
    
    # We need at least as many points as parameters (Sigmoid=4, Poly3=3)
    min_points = 4 if method == 'sigmoid' else 3
    if len(x) < min_points:
        return None
        
    try:
        if method == 'sigmoid':
            L_init = max(y) * 1.2
            k_init = 0.05
            x0_init = 90
            b_init = CHL_MIN
            popt, _ = curve_fit(
                sigmoid, x, y,
                p0=[L_init, k_init, x0_init, b_init],
                maxfev=10000,
                bounds=([0, 0, 0, CHL_MIN], [250.0, 1.0, 200.0, 30.0])
            )
        else: # poly3
            # Fit ax^3 + bx^2 + cx
            popt, _ = curve_fit(poly3, x, y, p0=[0, 0, 1.0])
        return popt
    except Exception as e:
        return None

def predict_chl(x, params, method='sigmoid'):
    if params is None:
        return np.nan
    try:
        if method == 'sigmoid':
            val = sigmoid(x, *params)
        else:
            val = poly3(x, *params)
            
        if not np.isfinite(val):
            return CHL_MIN
        return max(CHL_MIN, val)
    except:
        return CHL_MIN

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    # Fitting method for the CCI interpolation.
    #
    # The paper describes a polynomial fit for the CCI interpolation curve, and the
    # published artifact data/processed/interpolated_ch_real_ortho_2025.csv was in
    # fact produced with the 'poly3' method (3rd order polynomial through (0, CHL_MIN)):
    # recomputing it from data/raw/2025_Davis/Davis_2025_Chlorophyll_scaled.csv gives
    # MAE = 5.92e-16 and max abs diff = 7.11e-15 over all 120 rows.
    # The 'sigmoid' alternative cannot reproduce that CSV at all: every (Bed, Tier)
    # group in the ground truth holds only 3 points while the sigmoid fit needs >= 4,
    # so fit_model() returns None for all 24 groups and no rows are emitted.
    # The default below is therefore 'poly3'; pass --method sigmoid to try the
    # alternative fit.
    parser.add_argument("--method", type=str, choices=["sigmoid", "poly3"], default="poly3", 
                        help="Fitting method: 'sigmoid' or 'poly3' (3rd order polynomial passing through 0, min chl)")
    parser.add_argument("--input", type=Path, default=GROUND_TRUTH_PATH,
                        help="Ground truth CSV with the measured chlorophyll values")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Directory for the interpolated CSV and the figure")
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    csv_output_file = output_dir / CSV_OUTPUT_FILE.name
    plot_output_file = output_dir / PLOT_OUTPUT_FILE.name

    method_name = "Sigmoid" if args.method == "sigmoid" else f"3rd Order Polynomial (0, {CHL_MIN})"
    
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading ground truth from: {input_path}")
    df_gt = pd.read_csv(input_path)

    # Prepare plotting
    fig, axes = plt.subplots(12, 2, figsize=(12, 36), constrained_layout=True)
    fig.suptitle(f"{method_name} Fitting and Interpolated Chlorophyll (2025 Davis)", fontsize=20)

    interpolated_rows = []
    
    # Group by Bed, Tier
    groups = df_gt.groupby(['Bed', 'Tier'])
    
    print(f"Processing plots and generating figure...")
    
    for (bed, tier), group in groups:
        if bed not in BED_MAP or tier not in TIER_MAP:
            continue
            
        genotype = group['Genotype'].iloc[0]
        col, row = BED_MAP[bed], TIER_MAP[tier]
        ax = axes[row, col]
        
        # Plot ground truth
        ax.scatter(group['DAP'], group['Chl ug/cm^-2'], color='red', label='GT Data', s=30)
        
        # Fit model
        popt = fit_model(group, method=args.method)
        
        if popt is not None:
            # Plot the fitted curve
            x_fit = np.linspace(0, 120, 100)
            y_fit = [predict_chl(x, popt, method=args.method) for x in x_fit]
            ax.plot(x_fit, y_fit, 'b-', alpha=0.6, label=f'{args.method} Fit')
            
            # Predict for target DAPs
            target_vals = []
            for dap in TARGET_DAPS:
                chl_val = predict_chl(dap, popt, method=args.method)
                target_vals.append(chl_val)
                interpolated_rows.append({
                    'Bed': bed,
                    'Tier': tier,
                    'Genotype': genotype,
                    'DAP': dap,
                    'Interpolated_Chl': chl_val
                })
            
            # Plot interpolated points
            ax.scatter(TARGET_DAPS, target_vals, color='green', marker='X', s=60, edgecolors='black', label='Interpolated', zorder=5)
        
        ax.set_title(f"Bed {bed}, Tier {tier}\n({genotype})", fontsize=10)
        ax.set_xlim(0, 120)
        ax.set_ylim(0, 180)
        if row == 0 and col == 1:
            ax.legend(loc='upper left', fontsize=8)

    # Save outputs
    df_result = pd.DataFrame(interpolated_rows)
    df_result.to_csv(csv_output_file, index=False)
    plt.savefig(plot_output_file, dpi=100)
    plt.close()
    
    print(f"Successfully saved:")
    print(f"  - CSV: {csv_output_file}")
    print(f"  - Figure: {plot_output_file}")

if __name__ == "__main__":
    main()
