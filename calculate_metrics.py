#!/usr/bin/env python3
"""
Calculate metrics for blendshape predictions across different models.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
import os
from tqdm import tqdm
import warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
    
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
pio.renderers.default = "browser"


# Debug mode: Set to True to process only first 100 rows of the split
DEBUG = True
# DEBUG = False
DEBUG_NUM_ROWS = 100

# Analysis mode: 'original', 'group', or 'both'
ANALYSIS_MODE = 'both'  # Options: 'original', 'group', 'both'

# Blendshape definitions
BLENDSHAPES_ORDERED = ['_neutral', 'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight', 'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight', 'eyeBlinkLeft', 'eyeBlinkRight',
                       'eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight', 'eyeLookUpLeft', 'eyeLookUpRight', 'eyeSquintLeft', 'eyeSquintRight', 
                       'eyeWideLeft', 'eyeWideRight', 'jawForward', 'jawLeft', 'jawOpen', 'jawRight', 'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight', 'mouthFrownLeft', 'mouthFrownRight', 'mouthFunnel',
                       'mouthLeft', 'mouthLowerDownLeft', 'mouthLowerDownRight', 'mouthPressLeft', 'mouthPressRight', 'mouthPucker', 'mouthRight', 'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower', 
                       'mouthShrugUpper', 'mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight', 'mouthUpperUpLeft', 'mouthUpperUpRight', 'noseSneerLeft', 'noseSneerRight']

PROMINANT_MOUTH_BLENDSHAPES = set(['mouthPucker'])
PROMINANT_MOUTH_SMILE_BLENDSHAPES = set(['mouthSmileRight'])
PROMINANT_JAW_BLENDSHAPES = set(['jawOpen'])
EYE_BLINK_BLENDSHAPES = set(['eyeBlinkRight'])
CHEEKS_BLENDSHAPES = set(['cheekPuff'])

# PROMINANT_MOUTH_BLENDSHAPES = set(['mouthClose', 'mouthFunnel', 'mouthPucker', 'mouthDimpleLeft', 'mouthDimpleRight'])
# PROMINANT_MOUTH_SMILE_BLENDSHAPES = set(['mouthSmileLeft', 'mouthSmileRight','mouthFrownLeft', 'mouthFrownRight'])
# PROMINANT_JAW_BLENDSHAPES = set(['jawLeft', 'jawRight', 'jawOpen'])
# EYE_BLINK_BLENDSHAPES = set(['eyeBlinkLeft', 'eyeBlinkRight'])
# EYE_LOOK_BLENDSHAPES = set(['eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight'])
# CHEEKS_BLENDSHAPES = set(['cheekPuff', 'cheekSquintLeft' ,'cheekSquintRight'])
# BROW_BLENDSHAPES = set(['browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight'])

# Define blendshape groups (keys match GROUP_SPLIT_PATHS for per-group validation splits)
BLENDSHAPE_GROUPS = {
    'mouthPucker': PROMINANT_MOUTH_BLENDSHAPES,
    'mouthSmile': PROMINANT_MOUTH_SMILE_BLENDSHAPES,
    'jawOpen': PROMINANT_JAW_BLENDSHAPES,
    'eyeBlink': EYE_BLINK_BLENDSHAPES,
    'cheekPuff': CHEEKS_BLENDSHAPES,
}


# Paths

# SPLIT_PATH = Path('/mnt/ML/ModelsTrainResults/katya.ivantsiv/splits/blendshapes_KatyaIvantsiv_2025_11_06.pkl')
# SPLIT_PATH = Path('/mnt/ML/ModelsTrainResults/katya.ivantsiv/splits/LOUD_GIP_general_clean_250415_v2_with_blendshapes_cleaned2_with_attrs_with_side.pkl')
SPLIT_PATH = Path('/mnt/ML/ModelsTrainResults/katya.ivantsiv/splits/expressive_validation_with_side_20260111.pkl')
SPLITS_DIR = SPLIT_PATH.parent

# Per-group validation splits (different split per group for group metrics)
# Maps split key -> list of pkl filenames; run_paths are union when multiple files
# When SPLIT_PATH is blendshapes_KatyaIvantsiv_2025_11_06.pkl, use that same file for all groups
_UNIFIED_SPLIT = 'blendshapes_KatyaIvantsiv_2025_11_06.pkl'
if SPLIT_PATH.name == _UNIFIED_SPLIT:
    _single_split = [SPLIT_PATH.name]
    GROUP_SPLIT_PATHS = {
        'mouthPucker': _single_split,
        'mouthSmile': _single_split,
        'jawOpen': _single_split,
        'eyeBlink': _single_split,
        'cheekPuff': _single_split,
    }
else:
    GROUP_SPLIT_PATHS = {
        'mouthPucker': ['valid_expressive_mouthPucker.pkl'],
        'mouthSmile': ['valid_expressive_mouthSmileRight.pkl'],
        'jawOpen': ['valid_expressive_jawOpen.pkl'],
        'eyeBlink': ['valid_expressive_eyeBlinkRight.pkl'],
        'cheekPuff': ['valid_expressive_cheekPuff.pkl'],
    }

PREDICTIONS_BASE = Path('/mnt/ML/ModelsTrainResults/katya.ivantsiv/StreamingInferences/blendshapes')
GT_BASE_PATHS = [
    Path('/mnt/A3000/Recordings/v2_data'),
    Path('/mnt/ML/Development/katya.ivantsiv/blendshapes'),
]

# Configuration: Specify which models and history/lookahead combinations to evaluate
DEFAULT_HISTORY = 800
DEFAULT_LOOKAHEAD = 1
DEFAULT_DOWNSAMPLE_GT = True

MODEL_CONFIGS = [
    # {
    #     'model_name': 'blendshapes_loud',
    # },
    # {
    #     'model_name': 'new21_baseline_blendshapes_normalized',
    # },
    # {
    #     'model_name': 'causal_preprocessor_encoder_with_smile',
    # },
    {
        'model_name': 'causal_d512_h8_l18',
    },
    # {
    #     'model_name': 'onboarding_katya_causal_fastconformer_landmarks_all_blendshapes_one_sides',
    # },
    # {
    #     'model_name': 'causal_d512_h8_l18_no_landmarks',
    # },
    # {
    #     'model_name': 'causal_fastconformer_layernorm_landmarks_all_blendshapes_one_side',
    # },
    # {
    #     'model_name': 'd256_h4_l8',
    # },
    # {
    #     'model_name': 'd256_h4_l10',
    # },
    # {
    #     'model_name': 'd512_h8_l8',
    # },
    # {
    #     'model_name': 'd512_h8_l10',
    # },
    # Example: If you need to override defaults, specify them:
    # {
    #     'model_name': 'some_model',
    #     'history': 400,
    #     'lookahead': 2,
    #     'downsample_gt': False,
    # },
]

def plot_timeseries_and_scatter_comparison(gt, pred, pred2=None, idx=25, blendshape=None):

    t = np.arange(len(pred))

    gt_sig = gt[:, idx]
    pred_sig = pred[:, idx]

    has_pred2 = pred2 is not None
    if has_pred2:
        pred2_sig = pred2[:, idx]
        # Metrics for pred2 (no amplitude/offset adjustment)
        r2 = np.corrcoef(pred2_sig, gt_sig)[0, 1]
        rho2 = spearmanr(pred2_sig, gt_sig).statistic
        gt_var = np.var(gt_sig)
        mse2 = np.mean((pred2_sig - gt_sig) ** 2)
        mae2 = np.mean(np.abs(pred2_sig - gt_sig))
        rmse2 = np.sqrt(mse2)
        nmse2 = mse2 / gt_var if gt_var > 0 else np.nan
        nmse2_print = f"{nmse2:.4f}" if not np.isnan(nmse2) else "n/a"
        print(
            f"Pred2 (index {idx} {blendshape or ''}): "
            f"r={r2:.3f}, ρ={rho2:.3f}, MSE={mse2:.4f}, NMSE={nmse2_print}, RMSE={rmse2:.4f}, MAE={mae2:.4f}"
        )
        if np.isnan(nmse2):
            print("  (NMSE n/a because gt variance is 0)")

    # slider ranges
    amp_vals = np.linspace(0.5, 1.5, 21)
    offset_vals = np.arange(-10, 11, 1)  # integer cyclic shift

    # initial values
    amp0 = 1.0
    off0 = 0
    pred_adj0 = np.roll(pred_sig * amp0, off0)
    r0 = np.corrcoef(pred_adj0, gt_sig)[0, 1]
    rho0 = spearmanr(pred_adj0, gt_sig).statistic
    gt_var = np.var(gt_sig)
    mse0 = np.mean((pred_adj0 - gt_sig) ** 2)
    mae0 = np.mean(np.abs(pred_adj0 - gt_sig))
    rmse0 = np.sqrt(mse0)
    nmse0 = mse0 / gt_var if gt_var > 0 else np.nan

    def _title_text(r, rho, mse, nmse, rmse, mae, prefix="Pred"):
        nmse_str = f"{nmse:.4f}" if not np.isnan(nmse) else "n/a"
        return (
            f"{prefix} vs GT – index {idx} {blendshape} | r={r:.3f}, ρ={rho:.3f} | "
            f"MSE={mse:.4f}, NMSE={nmse_str}, RMSE={rmse:.4f}, MAE={mae:.4f}"
        )

    subplot_titles = [
        _title_text(r0, rho0, mse0, nmse0, rmse0, mae0),
        f"Time series – index {idx}"
    ]
    if has_pred2:
        nmse2_str = f"{nmse2:.4f}" if not np.isnan(nmse2) else "n/a"
        subplot_titles[0] += f"  |  Pred2: r={r2:.3f}, ρ={rho2:.3f}, MSE={mse2:.4f}, NMSE={nmse2_str}, RMSE={rmse2:.4f}, MAE={mae2:.4f}"

    # --- Create subplots ---
    fig = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.12,
        subplot_titles=subplot_titles
    )

    # --- Add traces (GT=blue, Pred=green, Pred2=orange in time series; scatter: Pred green, Pred2 orange) ---
    scatter = go.Scatter(
        x=gt_sig,
        y=pred_adj0,
        mode="markers",
        name="Pred vs GT",
        marker=dict(size=6, opacity=0.7, color="green")
    )
    fig.add_trace(scatter, row=1, col=1)

    if has_pred2:
        scatter2 = go.Scatter(
            x=gt_sig,
            y=pred2_sig,
            mode="markers",
            name="Pred2 vs GT",
            marker=dict(size=6, opacity=0.7, color="orange", symbol="diamond")
        )
        fig.add_trace(scatter2, row=1, col=1)

    gt_trace = go.Scatter(
        x=t,
        y=gt_sig,
        mode="lines",
        name="GT",
        line=dict(color="blue")
    )
    pred_trace = go.Scatter(
        x=t,
        y=pred_adj0,
        mode="lines",
        name="Pred (adjusted)",
        line=dict(color="green")
    )
    fig.add_trace(gt_trace, row=2, col=1)
    fig.add_trace(pred_trace, row=2, col=1)

    if has_pred2:
        pred2_trace = go.Scatter(
            x=t,
            y=pred2_sig,
            mode="lines",
            name="Pred2",
            line=dict(color="orange")
        )
        fig.add_trace(pred2_trace, row=2, col=1)

    # --- Slider steps ---
    def _slider_y_list(pred_new):
        # Trace order: scatter, [scatter2], gt_ts, pred_ts, [pred2_ts]
        if has_pred2:
            return [pred_new, pred2_sig, gt_sig, pred_new, pred2_sig]
        return [pred_new, gt_sig, pred_new]

    def _annotation_text(r, rho, mse, nmse, rmse, mae):
        t1 = _title_text(r, rho, mse, nmse, rmse, mae)
        if has_pred2:
            nmse2_str = f"{nmse2:.4f}" if not np.isnan(nmse2) else "n/a"
            t1 += f"  |  Pred2: r={r2:.3f}, ρ={rho2:.3f}, MSE={mse2:.4f}, NMSE={nmse2_str}, RMSE={rmse2:.4f}, MAE={mae2:.4f}"
        return t1

    amp_steps = []
    for amp in amp_vals:
        pred_new = np.roll(pred_sig * amp, off0)
        r = np.corrcoef(pred_new, gt_sig)[0, 1]
        rho = spearmanr(pred_new, gt_sig).statistic
        mse = np.mean((pred_new - gt_sig) ** 2)
        mae = np.mean(np.abs(pred_new - gt_sig))
        rmse = np.sqrt(mse)
        nmse = mse / gt_var if gt_var > 0 else np.nan
        amp_steps.append(dict(
            method="update",
            label=f"{amp:.2f}",
            args=[{"y": _slider_y_list(pred_new)},
                {"annotations": [dict(
                    text=_annotation_text(r, rho, mse, nmse, rmse, mae),
                    x=0.5, xref="paper",
                    y=1.05, yref="paper",
                    showarrow=False,
                    font=dict(size=14)
                )]}]
        ))

    offset_steps = []
    for off in offset_vals:
        pred_new = np.roll(pred_sig * amp0, off)  # cyclic shift
        r = np.corrcoef(pred_new, gt_sig)[0, 1]
        rho = spearmanr(pred_new, gt_sig).statistic
        mse = np.mean((pred_new - gt_sig) ** 2)
        mae = np.mean(np.abs(pred_new - gt_sig))
        rmse = np.sqrt(mse)
        nmse = mse / gt_var if gt_var > 0 else np.nan
        offset_steps.append(dict(
            method="update",
            label=f"{off}",
            args=[{"y": _slider_y_list(pred_new)},
                {"annotations": [dict(
                    text=_annotation_text(r, rho, mse, nmse, rmse, mae),
                    x=0.5, xref="paper",
                    y=1.05, yref="paper",
                    showarrow=False,
                    font=dict(size=14)
                )]}]
        ))

    # --- Layout with sliders below figure, offset one lower ---
    fig.update_layout(
        height=780,
        template="plotly_white",
        sliders=[
            dict(
                active=len(amp_vals)//2,
                currentvalue=dict(prefix="Amplitude: "),
                pad=dict(t=80),
                steps=amp_steps,
                x=0.05, xanchor="left",
                y=-0.12, yanchor="bottom"  # amplitude slider slightly above
            ),
            dict(
                active=len(offset_vals)//2,
                currentvalue=dict(prefix="Time offset: "),
                pad=dict(t=120),
                steps=offset_steps,
                x=0.05, xanchor="left",
                y=-0.22, yanchor="bottom"  # offset slider lower
            )
        ]
    )

    fig.show()

def get_blendshape_group_indices():
    """Get indices for each blendshape group based on BLENDSHAPES_ORDERED."""
    group_indices = {}
    for group_name, blendshape_set in BLENDSHAPE_GROUPS.items():
        indices = []
        for i, bs_name in enumerate(BLENDSHAPES_ORDERED):
            if bs_name in blendshape_set:
                indices.append(i)
        group_indices[group_name] = np.array(indices)
    return group_indices


def calculate_group_metrics(pred, gt, group_indices):
    """Calculate metrics for each blendshape group."""
    group_metrics = {}
    
    for group_name, indices in group_indices.items():
        if len(indices) == 0:
            continue
        
        # Extract blendshapes for this group
        pred_group = pred[:, indices]
        gt_group = gt[:, indices]
        
        # Flatten for overall group metrics - this is incorrect to flat!!
        pred_flat = pred_group
        gt_flat = gt_group
        
        # Calculate correlation (precision metric)
        if np.std(pred_flat) > 0 and np.std(gt_flat) > 0:
            correlation = np.corrcoef(pred_flat, gt_flat)[0, 1]
        else:
            correlation = np.nan
        
        # Calculate MSE, MAE, RMSE
        mse = np.mean((pred_flat - gt_flat) ** 2)
        mae = np.mean(np.abs(pred_flat - gt_flat))
        rmse = np.sqrt(mse)
        
        group_metrics[group_name] = {
            'correlation': correlation,
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
        }
    
    return group_metrics


def load_split(path=None):
    """Load the split file. If path is given, load that pkl; else use SPLIT_PATH."""
    p = path if path is not None else SPLIT_PATH
    df = pd.read_pickle(p)
    if path is None:
        print(f"Loading split from {SPLIT_PATH}...")
        print(f"Loaded {len(df)} samples")
        if DEBUG:
            original_len = len(df)
            df = df.head(DEBUG_NUM_ROWS)
            print(f"DEBUG MODE: Limited to first {len(df)} rows (out of {original_len})")
    return df


def load_group_splits():
    """
    Load per-group validation splits from GROUP_SPLIT_PATHS.
    Returns dict: group_name -> set(run_path). Run_paths for a group are the union of all pkls listed for that group.
    """
    group_run_paths = {}
    for group_name, pkl_names in GROUP_SPLIT_PATHS.items():
        paths_set = set()
        for name in pkl_names:
            p = SPLITS_DIR / name
            if not p.exists():
                print(f"Warning: group split not found {p}")
                continue
            df = pd.read_pickle(p)
            if 'run_path' in df.columns:
                paths_set.update(df['run_path'].astype(str).tolist())
            else:
                print(f"Warning: no run_path column in {p}")
        group_run_paths[group_name] = paths_set
        print(f"  Group '{group_name}': {len(paths_set)} runs from {pkl_names}")
    return group_run_paths


def get_df_union_for_group_splits(group_run_paths):
    """Build a single dataframe of run_paths that is the union of all group splits (for iteration)."""
    all_paths = set()
    for paths_set in group_run_paths.values():
        all_paths.update(paths_set)
    return pd.DataFrame({'run_path': sorted(all_paths)})


def get_history_lookahead_folder_name(history, lookahead):
    """Construct history_lookahead folder name from history and lookahead values."""
    return f'history_{history}_lookahead_{lookahead}'


def construct_prediction_path(model_name, history, lookahead, run_path):
    """Construct path to prediction file."""
    # Prediction structure: {model}/history_{history}_lookahead_{lookahead}/{run_path}/pred_blendshapes.npy
    history_lookahead = get_history_lookahead_folder_name(history, lookahead)
    pred_path = PREDICTIONS_BASE / model_name / history_lookahead / run_path / 'pred_blendshapes.npy'
    return pred_path


def construct_gt_path(run_path):
    """Construct path to ground truth file. Try multiple possible base paths."""
    # GT structure: {gt_base}/{run_path}/blendshapes.npy
    for gt_base in GT_BASE_PATHS:
        gt_path = gt_base / run_path / 'blendshapes.npy'
        if gt_path.exists():
            return gt_path
    # Return the first path even if it doesn't exist (for error reporting)
    return GT_BASE_PATHS[0] / run_path / 'blendshapes.npy'


def calculate_metrics(pred, gt, idx):
    """Calculate metrics between prediction and ground truth."""
    if pred.shape != gt.shape:
        return None

    pred = pred[:, idx]
    gt = gt[:, idx]
        
    # Calculate metrics
    mse = np.mean((pred - gt) ** 2)
    mae = np.mean(np.abs(pred - gt))
    rmse = np.sqrt(mse)
    # NMSE = MSE / signal variance (variance of ground truth)
    gt_var = np.var(gt)
    nmse = mse / gt_var if gt_var > 0 else np.nan
    
    # Calculate correlation (Pearson correlation coefficient)
    # Handle case where variance might be zero
    if np.std(pred) > 0 and np.std(gt) > 0:
        correlation = np.corrcoef(pred.T, gt.T)[0, 1]
    else:
        correlation = np.nan

    # Spearman's rank correlation (same scale as Pearson, [-1, 1])
    if np.std(pred) > 0 and np.std(gt) > 0:
        res = spearmanr(pred.ravel(), gt.ravel())
        spearman = res.statistic if hasattr(res, 'statistic') else res[0]
    else:
        spearman = np.nan

    result = {
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'nmse': nmse,
        'correlation': correlation,
        'spearman': spearman,
        'num_frames': pred.shape[0] if len(pred.shape) >= 1 else 1,
    }
    
    return result

def plot_correlation(gt, pred, idx=10):

    t = np.arange(len(pred))

    gt_sig = gt[:, idx]
    pred_sig = pred[:, idx]

    # slider ranges
    amp_vals = np.linspace(0.5, 1.5, 21)
    offset_vals = np.arange(-10, 11, 1)  # integer cyclic shift

    # initial values
    amp0 = 1.0
    off0 = 0
    pred_adj0 = np.roll(pred_sig * amp0, off0)
    r0 = np.corrcoef(pred_adj0, gt_sig)[0, 1]

    # --- Create subplots ---
    fig = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.12,
        subplot_titles=[
            f"Pred vs GT – index 25 (Pearson r = {r0:.3f})",
            "Time series – index 25"
        ]
    )

    # --- Add traces ---
    scatter = go.Scatter(
        x=gt_sig,
        y=pred_adj0,
        mode="markers",
        name="Pred vs GT",
        marker=dict(size=6, opacity=0.7)
    )
    fig.add_trace(scatter, row=1, col=1)

    gt_trace = go.Scatter(
        x=t,
        y=gt_sig,
        mode="lines",
        name="GT"
    )
    pred_trace = go.Scatter(
        x=t,
        y=pred_adj0,
        mode="lines",
        name="Pred (adjusted)"
    )
    fig.add_trace(gt_trace, row=2, col=1)
    fig.add_trace(pred_trace, row=2, col=1)

    # --- Slider steps ---
    amp_steps = []
    for amp in amp_vals:
        pred_new = np.roll(pred_sig * amp, off0)
        r = np.corrcoef(pred_new, gt_sig)[0, 1]
        amp_steps.append(dict(
            method="update",
            label=f"{amp:.2f}",
            args=[{"y": [pred_new, gt_sig, pred_new]},
                {"annotations": [dict(
                    text=f"Pred vs GT – index 25 (Pearson r = {r:.3f})",
                    x=0.5, xref="paper",
                    y=1.05, yref="paper",
                    showarrow=False,
                    font=dict(size=14)
                )]}]
        ))

    offset_steps = []
    for off in offset_vals:
        pred_new = np.roll(pred_sig * amp0, off)  # cyclic shift
        r = np.corrcoef(pred_new, gt_sig)[0, 1]
        offset_steps.append(dict(
            method="update",
            label=f"{off}",
            args=[{"y": [pred_new, gt_sig, pred_new]},
                {"annotations": [dict(
                    text=f"Pred vs GT – index 25 (Pearson r = {r:.3f})",
                    x=0.5, xref="paper",
                    y=1.05, yref="paper",
                    showarrow=False,
                    font=dict(size=14)
                )]}]
        ))

    # --- Layout with sliders below figure, offset one lower ---
    fig.update_layout(
        height=780,
        template="plotly_white",
        sliders=[
            dict(
                active=len(amp_vals)//2,
                currentvalue=dict(prefix="Amplitude: "),
                pad=dict(t=80),
                steps=amp_steps,
                x=0.05, xanchor="left",
                y=-0.12, yanchor="bottom"  # amplitude slider slightly above
            ),
            dict(
                active=len(offset_vals)//2,
                currentvalue=dict(prefix="Time offset: "),
                pad=dict(t=120),
                steps=offset_steps,
                x=0.05, xanchor="left",
                y=-0.22, yanchor="bottom"  # offset slider lower
            )
        ]
    )

def process_model_config(df, model_name, history, lookahead, downsample_gt=False, include_groups=False, group_indices=None, group_run_paths=None):
    """Process all samples for a given model configuration.
    If group_run_paths is provided (dict group_name -> set(run_path)), group metrics are aggregated
    only over runs that belong to that group's split.
    """
    history_lookahead = get_history_lookahead_folder_name(history, lookahead)
    print(f"  Processing {history_lookahead}...")
    if downsample_gt:
        print(f"  Downsampling GT (skip every 6th frame)")
    
    results = []
    
    for blendshape in group_indices.keys():
        blendshape = 'eyeBlink' #'jawOpen' ## TODO: remove this
        blendshape_index = group_indices[blendshape]
        run_paths = group_run_paths[blendshape]
        if DEBUG:
            run_paths = sorted(run_paths)[:DEBUG_NUM_ROWS]
        
        valid_samples = 0
        invalid_samples = 0
        aggregated_metrics = defaultdict(list)
        
        # Create progress bar with postfix to show current file
        pbar = tqdm(run_paths, total=len(run_paths), desc=f"    {model_name}/{history_lookahead}/{blendshape}")
            
        for run_path in pbar:
            # Construct paths
            pred_path = construct_prediction_path(model_name, history, lookahead, run_path)
            gt_path = construct_gt_path(run_path)
            
            # Load files
            if not pred_path.exists():
                invalid_samples += 1
                pbar.set_postfix({'file': f"Missing pred: {run_path.split('/')[-1]}", 
                                'valid': valid_samples, 'invalid': invalid_samples})
                continue
            
            if not gt_path.exists():
                invalid_samples += 1
                pbar.set_postfix({'file': f"Missing GT: {run_path.split('/')[-1]}", 
                                'valid': valid_samples, 'invalid': invalid_samples})
                continue
            
            try:
                pred = np.load(pred_path)
                gt = np.load(gt_path)
                
                # Downsample GT if needed (from 200fps to match features - skip every 6th frame)
                if downsample_gt:
                    mask = np.ones(gt.shape[0], dtype=bool)
                    mask[5::6] = False
                    gt = gt[mask]
                
                if np.abs(pred.shape[0] - gt.shape[0]) == 1:
                    size = min(pred.shape[0], gt.shape[0])
                    pred = pred[:size]
                    gt = gt[:size]
                
                # plot_correlation(gt, pred, idx=10)
                
                metrics = calculate_metrics(pred, gt, blendshape_index)
                if metrics is None:
                    invalid_samples += 1
                    continue
                
                # Aggregate metrics for this blendshape
                aggregated_metrics['mse'].append(metrics['mse'])
                aggregated_metrics['mae'].append(metrics['mae'])
                aggregated_metrics['rmse'].append(metrics['rmse'])
                aggregated_metrics['nmse'].append(metrics['nmse'])
                aggregated_metrics['correlation'].append(metrics['correlation'])
                aggregated_metrics['spearman'].append(metrics['spearman'])
                aggregated_metrics['run_path'].append(run_path)
                
                valid_samples += 1
                
            except Exception as e:
                invalid_samples += 1
                continue
        
        if valid_samples == 0:
            print(f"    No valid samples found for {model_name}/{history_lookahead}/{blendshape}")
            continue
        
        # Calculate aggregate statistics for this blendshape
        # Handle NaN values in correlation (filter them out for mean/std)
        correlation_values = [c for c in aggregated_metrics['correlation'] if not np.isnan(c)]
        spearman_values = [s for s in aggregated_metrics['spearman'] if not np.isnan(s)]
        
        nmse_values = [n for n in aggregated_metrics['nmse'] if not np.isnan(n)]
        result = {
            'model': model_name,
            'history': history,
            'lookahead': lookahead,
            'history_lookahead': history_lookahead,
            'blendshape': blendshape,
            'valid_samples': valid_samples,
            'invalid_samples': invalid_samples,
            'total_samples': len(run_paths),
            'mse_mean': np.mean(aggregated_metrics['mse']),
            'mse_std': np.std(aggregated_metrics['mse']),
            'mae_mean': np.mean(aggregated_metrics['mae']),
            'mae_std': np.std(aggregated_metrics['mae']),
            'rmse_mean': np.mean(aggregated_metrics['rmse']),
            'rmse_std': np.std(aggregated_metrics['rmse']),
            'nmse_mean': np.mean(nmse_values) if nmse_values else np.nan,
            'nmse_std': np.std(nmse_values) if nmse_values else np.nan,
            'correlation_mean': np.mean(correlation_values) if correlation_values else np.nan,
            'correlation_std': np.std(correlation_values) if correlation_values else np.nan,
            'spearman_mean': np.mean(spearman_values) if spearman_values else np.nan,
            'spearman_std': np.std(spearman_values) if spearman_values else np.nan,
        }
        results.append(result)
        print(f"    {blendshape}: Valid: {valid_samples}, Invalid: {invalid_samples}")
        
        n = 82  # e.g. 2nd minimum
        n_vec = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]
        for n in n_vec:
            abs_corr = np.abs(aggregated_metrics['correlation'])
            sorted_indices = np.argsort(abs_corr)
            min_n_index = sorted_indices[n - 1] 
            pred_path = construct_prediction_path(model_name, history, lookahead, aggregated_metrics['run_path'][min_n_index])
            pred_low_path = construct_prediction_path('d256_h4_l8', history, lookahead, aggregated_metrics['run_path'][min_n_index])
            gt_path = construct_gt_path(aggregated_metrics['run_path'][min_n_index])
            pred = np.load(pred_path)
            pred_low = np.load(pred_low_path)
            gt = np.load(gt_path)
            if downsample_gt:
                mask = np.ones(gt.shape[0], dtype=bool)
                mask[5::6] = False
                gt = gt[mask]
            if np.abs(pred.shape[0] - gt.shape[0]) == 1:
                size = min(pred.shape[0], gt.shape[0])
                pred = pred[:size]
                gt = gt[:size]
            print(pred_path)
            plot_timeseries_and_scatter_comparison(gt, pred, pred2=pred_low, idx=blendshape_index[0], blendshape=blendshape)
    
    if not results:
        print(f"    No valid samples found for {model_name}/{history_lookahead}")
        return None
    
    overall_result = {
            'model': model_name,
            'history': history,
            'lookahead': lookahead,
            'history_lookahead': history_lookahead,
            'blendshape': 'overall',
            'valid_samples': sum(r['valid_samples'] for r in results),
            'invalid_samples': sum(r['invalid_samples'] for r in results),
            'total_samples': len(run_paths),
            'mse_mean': sum(r['mse_mean'] * r['valid_samples'] for r in results) / sum(r['valid_samples'] for r in results),
            'mae_mean': sum(r['mae_mean'] * r['valid_samples'] for r in results) / sum(r['valid_samples'] for r in results),
            'rmse_mean': sum(r['rmse_mean'] * r['valid_samples'] for r in results) / sum(r['valid_samples'] for r in results),
            'nmse_mean': sum(r['nmse_mean'] * r['valid_samples'] for r in results) / sum(r['valid_samples'] for r in results),
            'correlation_mean': sum(r['correlation_mean'] * r['valid_samples'] for r in results) / sum(r['valid_samples'] for r in results),
            'spearman_mean': sum(r['spearman_mean'] * r['valid_samples'] for r in results) / sum(r['valid_samples'] for r in results),
        }
    results.append(overall_result)
    
    
    
    return results


def print_group_metrics_table(results_df):
    """Print a table showing correlation values for each model in each group category."""
    # Extract group correlation columns
    group_corr_cols = [col for col in results_df.columns if col.startswith('group_') and col.endswith('_correlation_mean')]
    
    if not group_corr_cols:
        print("\nNo group metrics available for table display")
        return
    
    # Create model labels if they don't exist
    if 'model_label' not in results_df.columns:
        results_df['model_label'] = results_df.apply(
            lambda row: f"{row['model']}\n(h={row['history']}, l={row['lookahead']})", 
            axis=1
        )
    
    # Extract group names from column names and map back to original names
    group_name_safe_to_original = {}
    for col in group_corr_cols:
        safe_name = col.replace('group_', '').replace('_correlation_mean', '')
        # Find original group name by matching safe name
        for orig_name in BLENDSHAPE_GROUPS.keys():
            orig_safe = orig_name.replace(' ', '_').replace('(', '').replace(')', '').replace('/', '_')
            if orig_safe == safe_name:
                group_name_safe_to_original[safe_name] = orig_name
                break
    
    # Get group names in order
    group_names = [group_name_safe_to_original.get(
        col.replace('group_', '').replace('_correlation_mean', ''),
        col.replace('group_', '').replace('_correlation_mean', '')
    ) for col in group_corr_cols]
    
    # Create table data
    table_data = {'Model': results_df['model_label'].tolist()}
    for group_name, col in zip(group_names, group_corr_cols):
        # Format correlation values to 4 decimal places, handle NaN
        values = results_df[col].apply(lambda x: f"{x:.4f}" if not np.isnan(x) else "N/A").tolist()
        table_data[group_name] = values
    
    # Create DataFrame for nice table formatting
    table_df = pd.DataFrame(table_data)
    
    # Print table
    print("\n" + "="*80)
    print("BLENDSHAPE GROUP PRECISION (CORRELATION) - BY MODEL")
    print("="*80)
    print(table_df.to_string(index=False))
    print("="*80 + "\n")


def main():
    """Main function to calculate metrics across all models."""
    if DEBUG:
        print("\n" + "="*80)
        print(f"DEBUG MODE ENABLED - Processing only first {DEBUG_NUM_ROWS} rows")
        print("="*80 + "\n")
    
    # Determine analysis mode
    include_original = ANALYSIS_MODE in ['original', 'both']
    include_groups = ANALYSIS_MODE in ['group', 'both']
    
    if include_groups:
        group_indices = get_blendshape_group_indices()
        print(f"\nBlendshape groups: {list(BLENDSHAPE_GROUPS.keys())}")
    else:
        group_indices = None
    
    # Load split(s): use per-group splits when GROUP_SPLIT_PATHS is set and we need group metrics
    group_run_paths = None
    if include_groups and GROUP_SPLIT_PATHS:
        print("\nLoading per-group validation splits...")
        group_run_paths = load_group_splits()
        df = get_df_union_for_group_splits(group_run_paths)
        if DEBUG:
            df = df.head(DEBUG_NUM_ROWS)
            print(f"DEBUG MODE: Limited to first {len(df)} rows")
        print(f"Union of group splits: {len(df)} runs")
    else:
        df = load_split()
    
    if not MODEL_CONFIGS:
        print("No model configurations specified!")
        return
    
    print(f"\nProcessing {len(MODEL_CONFIGS)} model configurations...")
    print(f"Analysis mode: {ANALYSIS_MODE} (original={include_original}, groups={include_groups})")
    
    # Process each model configuration
    all_results = []
    
    for config in tqdm(MODEL_CONFIGS, desc="Processing model configurations"):
        model_name = config['model_name']
        history = config.get('history', DEFAULT_HISTORY)
        lookahead = config.get('lookahead', DEFAULT_LOOKAHEAD)
        downsample_gt = config.get('downsample_gt', DEFAULT_DOWNSAMPLE_GT)
        
        print(f"\nProcessing model: {model_name} (history={history}, lookahead={lookahead})")
        result = process_model_config(df, model_name, history, lookahead, 
                                     downsample_gt=downsample_gt, 
                                     include_groups=include_groups,
                                     group_indices=group_indices,
                                     group_run_paths=group_run_paths)
        if result:
            all_results.extend(result if isinstance(result, list) else [result])
    
    # Create results DataFrame
    if not all_results:
        print("\nNo results to display!")
        return
    
    results_df = pd.DataFrame(all_results)
    
    # Display summary
    print("\n" + "="*80)
    print("METRICS SUMMARY")
    print("="*80)
    
    # Overall metrics
    display_cols = ['model', 'history', 'lookahead', 'valid_samples', 'mse_mean', 'nmse_mean', 'mae_mean', 'rmse_mean', 'correlation_mean']
    if 'blendshape' in results_df.columns:
        display_cols.insert(3, 'blendshape')
    print("\nOverall Metrics:")
    print(results_df[display_cols].to_string(index=False))
    
    # Save results
    output_path = Path('metrics_results.csv')
    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")
    
    # # Save detailed results with per-blendshape metrics if available
    # if 'mse_per_blendshape_mean' in results_df.columns:
    #     detailed_output = Path('metrics_results_detailed.pkl')
    #     results_df.to_pickle(detailed_output)
    #     print(f"Detailed results (with per-blendshape metrics) saved to {detailed_output}")
    
    # # Print group metrics table if available
    # if include_groups:
    #     print_group_metrics_table(results_df)
    
    # Create visualizations
    split_name = SPLIT_PATH.stem  # Get filename without extension
    if include_original:
        create_visualizations(results_df, split_name, DEBUG, DEBUG_NUM_ROWS)
    if include_groups:
        create_group_visualizations(results_df, split_name, DEBUG, DEBUG_NUM_ROWS)


def create_visualizations(results_df, split_name=None, debug=False, debug_num_rows=None):
    """Create plotly visualizations for overall metrics (one row per model)."""
    # Plot only overall metrics per model (filter out per-blendshape/per-group rows if present)
    if 'blendshape' in results_df.columns:
        plot_df = results_df[results_df['blendshape'] == 'overall'].copy()
        if plot_df.empty:
            print("No overall metrics found for visualization")
            return
    else:
        plot_df = results_df.copy()

    # Create model labels for x-axis
    plot_df['model_label'] = plot_df.apply(
        lambda row: f"{row['model']}\n(h={row['history']}, l={row['lookahead']})", 
        axis=1
    )
    
    # Define metrics to plot
    metrics_config = [
        {'name': 'MSE', 'mean_col': 'mse_mean', 'std_col': 'mse_std', 'title': 'Mean Squared Error'},
        {'name': 'NMSE', 'mean_col': 'nmse_mean', 'std_col': 'nmse_std', 'title': 'Normalized MSE (MSE / signal variance)'},
        {'name': 'MAE', 'mean_col': 'mae_mean', 'std_col': 'mae_std', 'title': 'Mean Absolute Error'},
        {'name': 'RMSE', 'mean_col': 'rmse_mean', 'std_col': 'rmse_std', 'title': 'Root Mean Squared Error'},
        {'name': 'Correlation', 'mean_col': 'correlation_mean', 'std_col': 'correlation_std', 'title': 'Correlation'},
    ]
    
    # Filter out metrics that don't exist in the dataframe
    available_metrics = [m for m in metrics_config if m['mean_col'] in plot_df.columns]
    
    if not available_metrics:
        print("No metrics available for visualization")
        return
    
    # Create subplots
    n_metrics = len(available_metrics)
    fig = make_subplots(
        rows=n_metrics, 
        cols=1,
        subplot_titles=[m['title'] for m in available_metrics],
        vertical_spacing=0.08,
        shared_xaxes=True
    )
    
    # Nice color palette - modern, professional colors
    color_palette = [
        '#2E86AB',  # Blue
        '#A23B72',  # Purple
        '#F18F01',  # Orange
        '#C73E1D',  # Red
        '#6A994E',  # Green
        '#BC4749',  # Dark Red
        '#219EBC',  # Light Blue
        '#FFB703',  # Yellow
    ]
    
    # Color scheme for each model (cycling through palette)
    n_models = len(plot_df)
    model_colors = [color_palette[i % len(color_palette)] for i in range(n_models)]
    
    # Add bar plots for each metric
    for idx, metric in enumerate(available_metrics, 1):
        mean_col = metric['mean_col']
        std_col = metric['std_col']
        
        # Get values
        x_values = plot_df['model_label'].tolist()
        y_values = plot_df[mean_col].tolist()
        
        # Get error bars if available
        error_y = None
        if std_col in plot_df.columns:
            error_y = dict(
                type='data',
                array=plot_df[std_col].tolist(),
                visible=True,
                color='rgba(0, 0, 0, 0.3)'
            )
        
        # Add bar plot with gradient colors for each model
        fig.add_trace(
            go.Bar(
                x=x_values,
                y=y_values,
                name=metric['name'],
                error_y=error_y,
                showlegend=False,
                marker=dict(
                    color=model_colors,
                    line=dict(color='rgba(0, 0, 0, 0.5)', width=1),
                    opacity=0.85
                )
            ),
            row=idx,
            col=1
        )
        
        # Update y-axis title
        fig.update_yaxes(title_text=metric['title'], row=idx, col=1)
    
    # Update layout with nicer styling
    title = "Blendshape Prediction Metrics Comparison"
    if split_name:
        title += f" - {split_name}"
    if debug and debug_num_rows:
        title += f" [DEBUG: {debug_num_rows} samples]"
    fig.update_layout(
        title_text=title,
        title_x=0.5,
        title_font=dict(size=20, color='#2C3E50'),
        height=300 * n_metrics,
        showlegend=False,
        xaxis_title="Model Configuration",
        plot_bgcolor='rgba(250, 250, 250, 1)',
        paper_bgcolor='white',
        font=dict(family='Arial, sans-serif', size=12, color='#2C3E50'),
    )
    
    # Update axes styling
    for i in range(1, n_metrics + 1):
        fig.update_xaxes(
            gridcolor='rgba(0, 0, 0, 0.1)',
            gridwidth=1,
            showgrid=True,
            row=i, col=1
        )
        fig.update_yaxes(
            gridcolor='rgba(0, 0, 0, 0.1)',
            gridwidth=1,
            showgrid=True,
            row=i, col=1
        )
    
    # Update x-axis labels for the bottom subplot only
    fig.update_xaxes(title_text="Model Configuration", row=n_metrics, col=1)
    
    # Show the plot
    fig.show()
    
    # Save the plot
    output_html = Path('metrics_visualization.html')
    fig.write_html(str(output_html))
    print(f"\nVisualization saved to {output_html}")


def create_group_visualizations(results_df, split_name=None, debug=False, debug_num_rows=None):
    """Create plotly visualizations for blendshape group metrics.
    Uses per-blendshape data: one row per (model, blendshape) with correlation_mean/nmse_mean.
    Pivots to one row per model with group_* columns for heatmaps and parallel coordinates.
    """
    # If we have per-blendshape rows (blendshape column and group names), pivot to wide format
    if 'blendshape' in results_df.columns:
        per_blendshape = results_df[
            (results_df['blendshape'] != 'overall') &
            (results_df['blendshape'].isin(BLENDSHAPE_GROUPS.keys()))
        ]
        if not per_blendshape.empty:
            # Build one row per (model, history, lookahead) with data from each blendshape row
            id_cols = ['model', 'history', 'lookahead']
            if 'history_lookahead' in results_df.columns:
                id_cols = ['model', 'history', 'lookahead', 'history_lookahead']
            wide_rows = []
            for (model, history, lookahead), grp in per_blendshape.groupby(['model', 'history', 'lookahead']):
                row = {'model': model, 'history': history, 'lookahead': lookahead}
                if 'history_lookahead' in grp.columns:
                    row['history_lookahead'] = grp['history_lookahead'].iloc[0]
                for _, r in grp.iterrows():
                    bs = r['blendshape']
                    row[f'group_{bs}_correlation_mean'] = r['correlation_mean']
                    row[f'group_{bs}_spearman_mean'] = r['spearman_mean']
                    row[f'group_{bs}_nmse_mean'] = r['nmse_mean']
                wide_rows.append(row)
            results_df = pd.DataFrame(wide_rows)

    # Extract group correlation columns (from wide format: one row per model)
    group_corr_cols = [col for col in results_df.columns if col.startswith('group_') and col.endswith('_correlation_mean')]
    # Sort to match BLENDSHAPE_GROUPS order for consistent axis order
    group_order = list(BLENDSHAPE_GROUPS.keys())
    group_corr_cols = sorted(
        group_corr_cols,
        key=lambda c: group_order.index(c.replace('group_', '').replace('_correlation_mean', ''))
        if c.replace('group_', '').replace('_correlation_mean', '') in group_order else 999
    )
    
    if not group_corr_cols:
        print("No group metrics available for visualization")
        return
    
    # Extract group names from column names and map back to original names
    group_name_safe_to_original = {}
    for col in group_corr_cols:
        safe_name = col.replace('group_', '').replace('_correlation_mean', '')
        # Find original group name by matching safe name
        for orig_name in BLENDSHAPE_GROUPS.keys():
            orig_safe = orig_name.replace(' ', '_').replace('(', '').replace(')', '').replace('/', '_')
            if orig_safe == safe_name:
                group_name_safe_to_original[safe_name] = orig_name
                break
    
    # Get group names in order (match column order)
    group_names = [group_name_safe_to_original.get(
        col.replace('group_', '').replace('_correlation_mean', ''),
        col.replace('group_', '').replace('_correlation_mean', '')
    ) for col in group_corr_cols]
    
    # Create model labels
    results_df['model_label'] = results_df.apply(
        lambda row: f"{row['model']}\n(h={row['history']}, l={row['lookahead']})", 
        axis=1
    )
    
    # Extract group NMSE columns (same order as correlation for consistent heatmaps)
    group_nmse_cols = [col for col in results_df.columns if col.startswith('group_') and col.endswith('_nmse_mean')]
    group_nmse_cols = sorted(
        group_nmse_cols,
        key=lambda c: group_order.index(c.replace('group_', '').replace('_nmse_mean', ''))
        if c.replace('group_', '').replace('_nmse_mean', '') in group_order else 999
    )
    
    # Heatmap: rows = models, columns = groups (Correlation)
    create_group_heatmap(results_df, group_names, group_corr_cols, split_name, debug, debug_num_rows, metric='Correlation')

    # Heatmap: rows = models, columns = groups (Spearman rank correlation)
    group_spearman_cols = [col for col in results_df.columns if col.startswith('group_') and col.endswith('_spearman_mean')]
    group_spearman_cols = sorted(
        group_spearman_cols,
        key=lambda c: group_order.index(c.replace('group_', '').replace('_spearman_mean', ''))
        if c.replace('group_', '').replace('_spearman_mean', '') in group_order else 999
    )
    if group_spearman_cols:
        group_names_spearman = [group_name_safe_to_original.get(
            col.replace('group_', '').replace('_spearman_mean', ''),
            col.replace('group_', '').replace('_spearman_mean', '')
        ) for col in group_spearman_cols]
        create_group_heatmap(results_df, group_names_spearman, group_spearman_cols, split_name, debug, debug_num_rows, metric='Spearman')
    
    # Heatmap: rows = models, columns = groups (NMSE)
    if group_nmse_cols:
        group_names_nmse = [group_name_safe_to_original.get(
            col.replace('group_', '').replace('_nmse_mean', ''),
            col.replace('group_', '').replace('_nmse_mean', '')
        ) for col in group_nmse_cols]
        create_group_heatmap(results_df, group_names_nmse, group_nmse_cols, split_name, debug, debug_num_rows, metric='NMSE')
    
    # Parallel Coordinates Plot with distinct model colors and legend
    create_group_parallel_coordinates(results_df, group_names, group_corr_cols, split_name, debug, debug_num_rows)
    
    # # Histograms in subplots with distinct model colors and legend
    # create_group_histograms(results_df, group_names, group_corr_cols, split_name, debug, debug_num_rows)


def create_group_heatmap(results_df, group_names, group_metric_cols, split_name=None, debug=False, debug_num_rows=None, metric='Correlation'):
    """Create heatmap visualization: rows = models, columns = groups."""
    # Prepare data for heatmap
    model_labels = results_df['model_label'].tolist()
    z_data = []
    
    for _, row in results_df.iterrows():
        row_values = []
        for col in group_metric_cols:
            val = row[col]
            row_values.append(val if not np.isnan(val) else 0)
        z_data.append(row_values)
    
    z_data = np.array(z_data)
    
    # Choose colorscale based on metric type
    # For correlation / Spearman: RdYlGn (green=good, red=bad, but reversed since higher is better)
    # For NMSE/MSE: RdYlGn reversed (red=bad/high, green=good/low)
    if metric in ('Correlation', 'Spearman'):
        colorscale = 'RdYlGn'  # Higher is better
    else:  # NMSE, MSE, MAE, RMSE
        colorscale = 'RdYlGn_r'  # Lower is better (reversed)
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=z_data,
        x=group_names,
        y=model_labels,
        colorscale=colorscale,
        text=[[f"{val:.4f}" if not np.isnan(val) else "N/A" for val in row] for row in z_data],
        texttemplate='%{text}',
        textfont={"size": 10},
        colorbar=dict(title=metric)
    ))
    
    title = f"Blendshape Group {metric} - Heatmap"
    if split_name:
        title += f" - {split_name}"
    if debug and debug_num_rows:
        title += f" [DEBUG: {debug_num_rows} samples]"
    
    fig.update_layout(
        title_text=title,
        title_x=0.5,
        title_font=dict(size=18, color='#2C3E50'),
        height=400 + len(model_labels) * 30,
        width=600 + len(group_names) * 80,
        xaxis_title="Blendshape Groups",
        yaxis_title="Models",
        plot_bgcolor='rgba(250, 250, 250, 1)',
        paper_bgcolor='white',
        font=dict(family='Arial, sans-serif', size=11, color='#2C3E50'),
    )
    
    fig.show()
    
    output_html = Path(f'group_metrics_heatmap_{metric.lower()}.html')
    fig.write_html(str(output_html))
    print(f"Group {metric} heatmap saved to {output_html}")


def create_group_parallel_coordinates(results_df, group_names, group_corr_cols, split_name=None, debug=False, debug_num_rows=None):
    """Create parallel coordinates plot: columns = groups, lines = models with distinct colors and legend."""
    # Prepare data
    dimensions = []
    for group_name, col in zip(group_names, group_corr_cols):
        dimensions.append(
            dict(
                label=group_name,
                values=results_df[col].fillna(0).tolist(),
                range=[0, 1]  # Correlation range
            )
        )
    
    # Create distinct color mapping for models
    unique_models = results_df['model_label'].unique()
    n_models = len(unique_models)
    # High-contrast, distinct color palette
    color_palette = [
        '#FF0000',  # Red
        '#0000FF',  # Blue
        '#00FF00',  # Green
        '#FF00FF',  # Magenta
        '#00FFFF',  # Cyan
        '#FFFF00',  # Yellow
        '#FF8000',  # Orange
        '#8000FF',  # Purple
        '#008000',  # Dark Green
        '#000080',  # Navy
        '#800080',  # Dark Magenta
        '#FF0080',  # Pink
        '#0080FF',  # Light Blue
        '#80FF00',  # Lime
        '#FF8080',  # Light Red
        '#8080FF',  # Light Blue
        '#80FF80',  # Light Green
        '#FF80FF',  # Light Magenta
        '#80FFFF',  # Light Cyan
        '#FFFF80',  # Light Yellow
        '#C00000',  # Dark Red
        '#0066CC',  # Medium Blue
        '#00CC66',  # Medium Green
        '#CC00CC',  # Medium Magenta
        '#00CCCC',  # Medium Cyan
    ]
    
    # Map each model to a color index (0 to n_models-1)
    model_to_index = {model: i for i, model in enumerate(unique_models)}
    model_indices = [model_to_index[model] for model in results_df['model_label']]
    
    # Create discrete colorscale - each model gets its own distinct color step
    # For discrete colors, we create a step function where each integer index maps to a color
    colorscale = []
    for i in range(n_models):
        color = color_palette[i % len(color_palette)]
        if n_models == 1:
            colorscale.append([0, color])
            colorscale.append([1, color])
        else:
            # Map each index to a range in [0, 1]
            start = i / n_models
            end = (i + 1) / n_models
            colorscale.append([start, color])
            if i < n_models - 1:
                # Add a tiny gap before next color to make it discrete
                colorscale.append([end - 0.001, color])
                colorscale.append([end, color])
            else:
                colorscale.append([1, color])
    
    # Create parallel coordinates plot with model indices as color
    try:
        fig = go.Figure(data=go.Parcoords(
            line=dict(
                color=model_indices,
                colorscale=colorscale,
                showscale=True,
                colorbar=dict(
                    title="Model",
                    tickmode='array',
                    tickvals=list(range(n_models)),  # Use integer indices
                    ticktext=[model.replace('\n', ' ') for model in unique_models],
                    len=0.6,
                    y=0.5,
                    yanchor='middle'
                )
            ),
            dimensions=dimensions
        ))
        
        # Note: Parcoords doesn't support line width directly
        # The lines will be visible but we can't make them thicker through the API
        
        title = "Blendshape Group Precision (Correlation) - Parallel Coordinates"
        if split_name:
            title += f" - {split_name}"
        if debug and debug_num_rows:
            title += f" [DEBUG: {debug_num_rows} samples]"
        
        fig.update_layout(
            title_text=title,
            title_x=0.5,
            title_font=dict(size=18, color='#2C3E50'),
            height=600,
            width=1400,  # Wider to accommodate legend
            plot_bgcolor='rgba(250, 250, 250, 1)',
            paper_bgcolor='white',
            font=dict(family='Arial, sans-serif', size=11, color='#2C3E50'),
        )
        
        fig.show()
        
        output_html = Path('group_metrics_parallel_coordinates.html')
        fig.write_html(str(output_html))
        print(f"Parallel coordinates plot saved to {output_html}")
    except Exception as e:
        print(f"Error creating parallel coordinates plot: {e}")
        import traceback
        traceback.print_exc()


def create_group_histograms(results_df, group_names, group_corr_cols, split_name=None, debug=False, debug_num_rows=None):
    """Create histogram subplots for each group with distinct model colors and legend."""
    n_groups = len(group_names)
    
    # Calculate number of rows and columns for subplots
    n_cols = 3
    n_rows = (n_groups + n_cols - 1) // n_cols
    
    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=group_names,
        vertical_spacing=0.12,
        horizontal_spacing=0.1
    )
    
    # Color palette for models - distinct colors
    unique_models = results_df['model_label'].unique()
    n_models = len(unique_models)
    # Extended color palette with more distinct colors
    color_palette = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
        '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
        '#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E',
        '#BC4749', '#219EBC', '#FFB703', '#8E44AD', '#E74C3C',
        '#3498DB', '#9B59B6', '#1ABC9C', '#F39C12', '#E67E22'
    ]
    model_colors = {model: color_palette[i % len(color_palette)] for i, model in enumerate(unique_models)}
    
    # Add small bar traces in first subplot for legend (one per model)
    # These will appear in the legend but be barely visible in the plot
    for model_label in unique_models:
        fig.add_trace(
            go.Bar(
                x=[model_label],
                y=[0.001],  # Very small value, barely visible
                name=model_label,
                showlegend=True,
                legendgroup=model_label,
                marker=dict(
                    color=model_colors.get(model_label, '#CCCCCC'),
                    line=dict(color='rgba(0, 0, 0, 0.5)', width=1),
                    opacity=0.85
                )
            ),
            row=1,
            col=1
        )
    
    # Create histogram for each group
    for idx, (group_name, col) in enumerate(zip(group_names, group_corr_cols)):
        row = (idx // n_cols) + 1
        col_num = (idx % n_cols) + 1
        
        # Get values for this group
        values = results_df[col].dropna().tolist()
        model_labels_for_group = results_df.loc[results_df[col].notna(), 'model_label'].tolist()
        
        if len(values) > 0:
            # Create bar chart with distinct colors per model
            fig.add_trace(
                go.Bar(
                    x=model_labels_for_group,
                    y=values,
                    name=group_name,
                    showlegend=False,  # Don't show in legend (we have model legend)
                    marker=dict(
                        color=[model_colors.get(ml, '#CCCCCC') for ml in model_labels_for_group],
                        line=dict(color='rgba(0, 0, 0, 0.5)', width=1),
                        opacity=0.85
                    )
                ),
                row=row,
                col=col_num
            )
            
            # Update y-axis
            fig.update_yaxes(
                title_text="Correlation",
                range=[0, 1.1],
                row=row,
                col=col_num
            )
            
            # Update x-axis
            fig.update_xaxes(
                title_text="Model",
                tickangle=-45,
                row=row,
                col=col_num
            )
    
    title = "Blendshape Group Precision (Correlation)"
    if split_name:
        title += f" - {split_name}"
    if debug and debug_num_rows:
        title += f" [DEBUG: {debug_num_rows} samples]"
    
    fig.update_layout(
        title_text=title,
        title_x=0.5,
        title_font=dict(size=18, color='#2C3E50'),
        height=300 * n_rows,
        width=1800,
        plot_bgcolor='rgba(250, 250, 250, 1)',
        paper_bgcolor='white',
        font=dict(family='Arial, sans-serif', size=10, color='#2C3E50'),
        legend=dict(
            title="Models",
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="right",
            x=1.02,
            font=dict(size=9),
            bgcolor='rgba(255, 255, 255, 0.8)',
            bordercolor='rgba(0, 0, 0, 0.2)',
            borderwidth=1
        )
    )
    
    fig.show()
    
    output_html = Path('group_metrics_histograms.html')
    fig.write_html(str(output_html))
    print(f"Group histograms saved to {output_html}")


if __name__ == '__main__':
    main()
