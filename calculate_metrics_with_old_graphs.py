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
warnings.filterwarnings('ignore')

from scipy.signal import find_peaks, savgol_filter
from scipy.stats import zscore

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
pio.renderers.default = "browser"


# Debug mode: Set to True to process only first 100 rows of the split
DEBUG = True
# DEBUG = False
DEBUG_NUM_ROWS = 10

# Analysis mode: 'original', 'group', or 'both'
ANALYSIS_MODE = 'both'  # Options: 'original', 'group', 'both'

# Blendshape definitions
BLENDSHAPES_ORDERED = ['_neutral', 'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight', 'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight', 'eyeBlinkLeft', 'eyeBlinkRight',
                       'eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight', 'eyeLookUpLeft', 'eyeLookUpRight', 'eyeSquintLeft', 'eyeSquintRight', 
                       'eyeWideLeft', 'eyeWideRight', 'jawForward', 'jawLeft', 'jawOpen', 'jawRight', 'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight', 'mouthFrownLeft', 'mouthFrownRight', 'mouthFunnel',
                       'mouthLeft', 'mouthLowerDownLeft', 'mouthLowerDownRight', 'mouthPressLeft', 'mouthPressRight', 'mouthPucker', 'mouthRight', 'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower', 
                       'mouthShrugUpper', 'mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight', 'mouthUpperUpLeft', 'mouthUpperUpRight', 'noseSneerLeft', 'noseSneerRight']

PROMINANT_MOUTH_BLENDSHAPES = set(['mouthClose', 'mouthFunnel', 'mouthPucker', 'mouthDimpleLeft', 'mouthDimpleRight'])
PROMINANT_MOUTH_SMILE_BLENDSHAPES = set(['mouthSmileLeft', 'mouthSmileRight','mouthFrownLeft', 'mouthFrownRight'])
PROMINANT_JAW_BLENDSHAPES = set(['jawLeft', 'jawRight', 'jawOpen'])
EYE_BLINK_BLENDSHAPES = set(['eyeBlinkLeft', 'eyeBlinkRight'])
EYE_LOOK_BLENDSHAPES = set(['eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight'])
CHEEKS_BLENDSHAPES = set(['cheekPuff', 'cheekSquintLeft' ,'cheekSquintRight'])
BROW_BLENDSHAPES = set(['browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight'])

# Define blendshape groups
BLENDSHAPE_GROUPS = {
    'Mouth (Prominent)': PROMINANT_MOUTH_BLENDSHAPES,
    'Mouth (Smile/Frown)': PROMINANT_MOUTH_SMILE_BLENDSHAPES,
    'Jaw': PROMINANT_JAW_BLENDSHAPES,
    'Eye (Blink)': EYE_BLINK_BLENDSHAPES,
    'Eye (Look)': EYE_LOOK_BLENDSHAPES,
    'Cheeks': CHEEKS_BLENDSHAPES,
    'Brow': BROW_BLENDSHAPES,
}


# Paths

SPLIT_PATH = Path('/mnt/ML/ModelsTrainResults/katya.ivantsiv/splits/blendshapes_KatyaIvantsiv_2025_11_06.pkl')
# SPLIT_PATH = Path('/mnt/ML/ModelsTrainResults/katya.ivantsiv/splits/LOUD_GIP_general_clean_250415_v2_with_blendshapes_cleaned2_with_attrs_with_side.pkl')
# SPLIT_PATH = Path('/mnt/ML/ModelsTrainResults/katya.ivantsiv/splits/expressive_validation_with_side_20260111.pkl')
SPLITS_DIR = SPLIT_PATH.parent

# When using blendshapes_KatyaIvantsiv_2025_11_06.pkl, use the same split for all groups
BLENDSHAPES_KATYAIVANTSIV_SPLIT = Path('/mnt/ML/ModelsTrainResults/katya.ivantsiv/splits/blendshapes_KatyaIvantsiv_2025_11_06.pkl')
if SPLIT_PATH == BLENDSHAPES_KATYAIVANTSIV_SPLIT:
    GROUP_SPLIT_PATHS = {group_name: [SPLIT_PATH.name] for group_name in BLENDSHAPE_GROUPS}
else:
    GROUP_SPLIT_PATHS = {}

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
    {
        'model_name': 'blendshapes_loud',
    },
    {
        'model_name': 'causal_preprocessor_encoder_with_smile',
    },
    {
        'model_name': 'new21_baseline_blendshapes_normalized',
    },
    {
        'model_name': 'causal_d512_h8_l18',
    },
    {
        'model_name': 'onboarding_katya_causal_fastconformer_landmarks_all_blendshapes_one_sides',
    },
    {
        'model_name': 'causal_d512_h8_l18_no_landmarks',
    },
    {
        'model_name': 'causal_fastconformer_layernorm_landmarks_all_blendshapes_one_side',
    },
    {
        'model_name': 'd256_h4_l8',
    },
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
        
        # Flatten for overall group metrics
        pred_flat = pred_group.flatten()
        gt_flat = gt_group.flatten()
        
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


def load_split():
    """Load the split file."""
    print(f"Loading split from {SPLIT_PATH}...")
    df = pd.read_pickle(SPLIT_PATH)
    print(f"Loaded {len(df)} samples")
    
    # Limit to first N rows if in debug mode
    if DEBUG:
        original_len = len(df)
        df = df.head(DEBUG_NUM_ROWS)
        print(f"DEBUG MODE: Limited to first {len(df)} rows (out of {original_len})")
    
    return df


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


def velocity_agreement(gt, pred, blendshape_name):
    """Calculate velocity agreement metrics between ground truth and prediction."""
    idx = BLENDSHAPES_ORDERED.index(blendshape_name)
    gt_smooth = savgol_filter(gt[:, idx], 9, 2, mode='interp')
    pred_smooth = savgol_filter(pred[:, idx], 9, 2, mode='interp')
    da, db = np.diff(gt_smooth), np.diff(pred_smooth)
    sign_match = np.mean(np.sign(da) == np.sign(db))
    r = np.corrcoef(da, db)[0, 1] if np.std(da) > 0 and np.std(db) > 0 else np.nan
    return sign_match, r


def blinking_counter(blendshape_values, blink_th=2):
    """Count blinks using peak detection on z-scored values."""
    z_scores = zscore(blendshape_values)
    peaks, _ = find_peaks(z_scores, height=blink_th, prominence=1.5, distance=5, width=(None, 20))
    return 0 if np.mean(blendshape_values > 0.44) > 0.5 else len(peaks)


def calculate_metrics(pred, gt, blendshape_names=None, include_groups=False, group_indices=None):
    """Calculate metrics between prediction and ground truth using velocity agreement, RMSE, and blink metrics."""
    if pred.shape != gt.shape:
        return None
    
    # Default blendshapes to compute metrics for
    if blendshape_names is None:
        blendshape_names = ['jawOpen', 'mouthFunnel', 'cheekPuff', 'eyeBlinkRight']
    
    result = {}
    
    # Calculate velocity agreement and RMSE for specified blendshapes
    for bs_name in blendshape_names:
        if bs_name not in BLENDSHAPES_ORDERED:
            continue
        idx = BLENDSHAPES_ORDERED.index(bs_name)
        
        # Velocity agreement
        sign_match, r = velocity_agreement(gt, pred, bs_name)
        result[f'sign_match_{bs_name}'] = sign_match
        result[f'r_{bs_name}'] = r
        
        # Calculate normalized RMSE for this blendshape
        rmse = np.sqrt(np.mean((gt[:, idx] - pred[:, idx]) ** 2))
        gt_mean = np.mean(gt[:, idx])
        if gt_mean > 0:
            rmse_normalized = rmse / gt_mean
        else:
            rmse_normalized = rmse
        result[f'rmse_{bs_name}'] = rmse_normalized
    
    # Blink counter for eyeBlinkRight
    if 'eyeBlinkRight' in BLENDSHAPES_ORDERED:
        eyeBlinkRight_idx = BLENDSHAPES_ORDERED.index("eyeBlinkRight")
        result['blink_counter_gt'] = blinking_counter(gt[:, eyeBlinkRight_idx], blink_th=2)
        result['blink_counter_pred'] = blinking_counter(pred[:, eyeBlinkRight_idx], blink_th=1.8)
    
    # Overall metrics (for backward compatibility)
    pred_flat = pred.flatten()
    gt_flat = gt.flatten()
    
    mse = np.mean((pred_flat - gt_flat) ** 2)
    mae = np.mean(np.abs(pred_flat - gt_flat))
    rmse = np.sqrt(mse)
    
    if np.std(pred_flat) > 0 and np.std(gt_flat) > 0:
        correlation = np.corrcoef(pred_flat, gt_flat)[0, 1]
    else:
        correlation = np.nan
    
    result.update({
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'correlation': correlation,
        'num_frames': pred.shape[0],
        'num_blendshapes': pred.shape[1] if len(pred.shape) == 2 else 1
    })
    
    # Per-blendshape metrics (if 2D array)
    if len(pred.shape) == 2:
        # Shape: (frames, blendshapes)
        mse_per_blendshape = np.mean((pred - gt) ** 2, axis=0)
        mae_per_blendshape = np.mean(np.abs(pred - gt), axis=0)
        rmse_per_blendshape = np.sqrt(mse_per_blendshape)
        
        # Correlation per blendshape
        correlation_per_blendshape = np.zeros(pred.shape[1])
        for i in range(pred.shape[1]):
            if np.std(pred[:, i]) > 0 and np.std(gt[:, i]) > 0:
                correlation_per_blendshape[i] = np.corrcoef(pred[:, i], gt[:, i])[0, 1]
            else:
                correlation_per_blendshape[i] = np.nan
        
        result.update({
            'mse_per_blendshape': mse_per_blendshape,
            'mae_per_blendshape': mae_per_blendshape,
            'rmse_per_blendshape': rmse_per_blendshape,
            'correlation_per_blendshape': correlation_per_blendshape,
        })
        
        # Group metrics if requested
        if include_groups and group_indices is not None:
            group_metrics = calculate_group_metrics(pred, gt, group_indices)
            result['group_metrics'] = group_metrics
    
    return result


def process_model_config(df, model_name, history, lookahead, downsample_gt=False, include_groups=False, group_indices=None, blendshape_names=None):
    """Process all samples for a given model configuration."""
    history_lookahead = get_history_lookahead_folder_name(history, lookahead)
    print(f"  Processing {history_lookahead}...")
    if downsample_gt:
        print(f"  Downsampling GT (skip every 6th frame)")
    
    # Default blendshapes to compute metrics for
    if blendshape_names is None:
        blendshape_names = ['jawOpen', 'mouthFunnel', 'cheekPuff', 'eyeBlinkRight']
    
    valid_samples = 0
    invalid_samples = 0
    aggregated_metrics = defaultdict(list)
    aggregated_group_metrics = defaultdict(lambda: defaultdict(list)) if include_groups else None
    
    # Create progress bar with postfix to show current file
    pbar = tqdm(df.iterrows(), total=len(df), desc=f"    {model_name}/{history_lookahead}")
    
    for idx, row in pbar:
        run_path = row['run_path']
        
        # Update progress bar to show current file
        pbar.set_postfix({'file': run_path.split('/')[-1] if '/' in run_path else run_path, 
                         'valid': valid_samples, 'invalid': invalid_samples})
        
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
            
            metrics = calculate_metrics(pred, gt, blendshape_names=blendshape_names, 
                                      include_groups=include_groups, group_indices=group_indices)
            if metrics is None:
                invalid_samples += 1
                continue
            
            # Aggregate overall metrics
            aggregated_metrics['mse'].append(metrics['mse'])
            aggregated_metrics['mae'].append(metrics['mae'])
            aggregated_metrics['rmse'].append(metrics['rmse'])
            aggregated_metrics['correlation'].append(metrics['correlation'])
            
            # Aggregate velocity agreement and RMSE metrics for each blendshape
            for bs_name in blendshape_names:
                if f'sign_match_{bs_name}' in metrics:
                    key = f'sign_match_{bs_name}'
                    if key not in aggregated_metrics:
                        aggregated_metrics[key] = []
                    aggregated_metrics[key].append(metrics[key])
                
                if f'r_{bs_name}' in metrics:
                    key = f'r_{bs_name}'
                    if key not in aggregated_metrics:
                        aggregated_metrics[key] = []
                    aggregated_metrics[key].append(metrics[key])
                
                if f'rmse_{bs_name}' in metrics:
                    key = f'rmse_{bs_name}'
                    if key not in aggregated_metrics:
                        aggregated_metrics[key] = []
                    aggregated_metrics[key].append(metrics[key])
            
            # Aggregate blink counters
            if 'blink_counter_gt' in metrics:
                if 'blink_counter_gt' not in aggregated_metrics:
                    aggregated_metrics['blink_counter_gt'] = []
                aggregated_metrics['blink_counter_gt'].append(metrics['blink_counter_gt'])
            
            if 'blink_counter_pred' in metrics:
                if 'blink_counter_pred' not in aggregated_metrics:
                    aggregated_metrics['blink_counter_pred'] = []
                aggregated_metrics['blink_counter_pred'].append(metrics['blink_counter_pred'])
            
            if 'mse_per_blendshape' in metrics:
                if 'mse_per_blendshape_list' not in aggregated_metrics:
                    aggregated_metrics['mse_per_blendshape_list'] = []
                aggregated_metrics['mse_per_blendshape_list'].append(metrics['mse_per_blendshape'])
            
            if 'correlation_per_blendshape' in metrics:
                if 'correlation_per_blendshape_list' not in aggregated_metrics:
                    aggregated_metrics['correlation_per_blendshape_list'] = []
                aggregated_metrics['correlation_per_blendshape_list'].append(metrics['correlation_per_blendshape'])
            
            # Aggregate group metrics if available
            if include_groups and 'group_metrics' in metrics:
                for group_name, group_metric_dict in metrics['group_metrics'].items():
                    for metric_name, metric_value in group_metric_dict.items():
                        aggregated_group_metrics[group_name][metric_name].append(metric_value)
            
            valid_samples += 1
            
        except Exception as e:
            invalid_samples += 1
            continue
    
    if valid_samples == 0:
        print(f"    No valid samples found for {model_name}/{history_lookahead}")
        return None
    
    # Calculate aggregate statistics
    # Handle NaN values in correlation (filter them out for mean/std)
    correlation_values = [c for c in aggregated_metrics['correlation'] if not np.isnan(c)]
    
    result = {
        'model': model_name,
        'history': history,
        'lookahead': lookahead,
        'history_lookahead': history_lookahead,
        'valid_samples': valid_samples,
        'invalid_samples': invalid_samples,
        'total_samples': len(df),
        'mse_mean': np.mean(aggregated_metrics['mse']),
        'mse_std': np.std(aggregated_metrics['mse']),
        'mae_mean': np.mean(aggregated_metrics['mae']),
        'mae_std': np.std(aggregated_metrics['mae']),
        'rmse_mean': np.mean(aggregated_metrics['rmse']),
        'rmse_std': np.std(aggregated_metrics['rmse']),
        'correlation_mean': np.mean(correlation_values) if correlation_values else np.nan,
        'correlation_std': np.std(correlation_values) if correlation_values else np.nan,
    }
    
    # Aggregate velocity agreement and RMSE metrics for each blendshape
    for bs_name in blendshape_names:
        for metric_type in ['sign_match', 'r', 'rmse']:
            key = f'{metric_type}_{bs_name}'
            if key in aggregated_metrics:
                values = aggregated_metrics[key]
                # Filter NaN values for correlation (r)
                if metric_type == 'r':
                    valid_values = [v for v in values if not np.isnan(v)]
                    if valid_values:
                        result[f'{key}_mean'] = np.mean(valid_values)
                        result[f'{key}_std'] = np.std(valid_values)
                    else:
                        result[f'{key}_mean'] = np.nan
                        result[f'{key}_std'] = np.nan
                else:
                    result[f'{key}_mean'] = np.mean(values)
                    result[f'{key}_std'] = np.std(values)
    
    # Aggregate blink counters
    if 'blink_counter_gt' in aggregated_metrics:
        result['blink_counter_gt_mean'] = np.mean(aggregated_metrics['blink_counter_gt'])
        result['blink_counter_gt_std'] = np.std(aggregated_metrics['blink_counter_gt'])
    
    if 'blink_counter_pred' in aggregated_metrics:
        result['blink_counter_pred_mean'] = np.mean(aggregated_metrics['blink_counter_pred'])
        result['blink_counter_pred_std'] = np.std(aggregated_metrics['blink_counter_pred'])
    
    # Per-blendshape metrics if available
    if 'mse_per_blendshape_list' in aggregated_metrics:
        mse_per_bs = np.array(aggregated_metrics['mse_per_blendshape_list'])
        result['mse_per_blendshape_mean'] = np.mean(mse_per_bs, axis=0)
        result['mse_per_blendshape_std'] = np.std(mse_per_bs, axis=0)
    
    if 'correlation_per_blendshape_list' in aggregated_metrics:
        corr_per_bs = np.array(aggregated_metrics['correlation_per_blendshape_list'])
        result['correlation_per_blendshape_mean'] = np.mean(corr_per_bs, axis=0)
        result['correlation_per_blendshape_std'] = np.std(corr_per_bs, axis=0)
    
    # Aggregate group metrics if available
    if include_groups and aggregated_group_metrics:
        for group_name, group_metric_dict in aggregated_group_metrics.items():
            # Sanitize group name for column name (replace spaces and special chars)
            group_name_safe = group_name.replace(' ', '_').replace('(', '').replace(')', '').replace('/', '_')
            for metric_name, metric_values in group_metric_dict.items():
                # Filter NaN values for correlation
                if metric_name == 'correlation':
                    valid_values = [v for v in metric_values if not np.isnan(v)]
                    if valid_values:
                        result[f'group_{group_name_safe}_{metric_name}_mean'] = np.mean(valid_values)
                        result[f'group_{group_name_safe}_{metric_name}_std'] = np.std(valid_values)
                    else:
                        result[f'group_{group_name_safe}_{metric_name}_mean'] = np.nan
                        result[f'group_{group_name_safe}_{metric_name}_std'] = np.nan
                else:
                    result[f'group_{group_name_safe}_{metric_name}_mean'] = np.mean(metric_values)
                    result[f'group_{group_name_safe}_{metric_name}_std'] = np.std(metric_values)
    
    print(f"    Valid: {valid_samples}, Invalid: {invalid_samples}")
    return result


def blink_detection_stats(gt, pred, model_name):
    """Calculate and print blink detection statistics."""
    print(f"\n=== Blink Detection Stats for {model_name} ===")
    correct, missed, imagined = 0, 0, 0
    for gt_val, pred_val in zip(gt, pred):
        if gt_val == pred_val:
            correct += gt_val
        elif pred_val < gt_val:
            missed += (gt_val - pred_val)
            correct += pred_val
        else:
            correct += gt_val
            imagined += (pred_val - gt_val)
    total, totl_pred = correct + missed + imagined, correct + missed
    print(f"Correct: {correct}, Missed: {missed}, Imagined: {imagined}, Total: {total}")
    if totl_pred > 0:
        print(f"Correct: {100*correct/totl_pred:.1f}%, Missed: {100*missed/totl_pred:.1f}%, Imagined: {100*imagined/total:.1f}% (Total: {sum(gt)} blinks)")
    else:
        print(f"Total: {sum(gt)} blinks")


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
    
    # Load split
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
                                     blendshape_names=['jawOpen', 'mouthFunnel', 'cheekPuff', 'eyeBlinkRight'])
        if result:
            all_results.append(result)
    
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
    display_cols = ['model', 'history', 'lookahead', 'valid_samples', 'mse_mean', 'mae_mean', 'rmse_mean', 'correlation_mean']
    available_cols = [col for col in display_cols if col in results_df.columns]
    print("\nOverall Metrics:")
    print(results_df[available_cols].to_string(index=False))
    
    # Velocity agreement and RMSE metrics
    blendshape_names = ['jawOpen', 'mouthFunnel', 'cheekPuff']
    print("\n" + "="*80)
    print("VELOCITY AGREEMENT & RMSE METRICS")
    print("="*80)
    
    for bs_name in blendshape_names:
        print(f"\n{bs_name}:")
        bs_cols = []
        for metric_type in ['sign_match', 'r', 'rmse']:
            col = f'{metric_type}_{bs_name}_mean'
            if col in results_df.columns:
                bs_cols.append(col)
        
        if bs_cols:
            display_df = results_df[['model', 'history', 'lookahead'] + bs_cols].copy()
            # Format column names for display
            display_df.columns = [col.replace(f'_{bs_name}_mean', '').replace('_', ' ').title() 
                                 if col not in ['model', 'history', 'lookahead'] else col 
                                 for col in display_df.columns]
            print(display_df.to_string(index=False))
    
    # Blink detection statistics
    if 'blink_counter_gt_mean' in results_df.columns and 'blink_counter_pred_mean' in results_df.columns:
        print("\n" + "="*80)
        print("BLINK DETECTION ANALYSIS")
        print("="*80)
        
        for idx, row in results_df.iterrows():
            model_label = f"{row['model']} (h={row['history']}, l={row['lookahead']})"
            # We need to compute stats from aggregated data, but for now show means
            print(f"\n{model_label}:")
            print(f"  GT blinks (mean): {row['blink_counter_gt_mean']:.2f} ± {row.get('blink_counter_gt_std', 0):.2f}")
            print(f"  Pred blinks (mean): {row['blink_counter_pred_mean']:.2f} ± {row.get('blink_counter_pred_std', 0):.2f}")
    
    # Save results
    output_path = Path('metrics_results.csv')
    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")
    
    # Save detailed results with per-blendshape metrics if available
    if 'mse_per_blendshape_mean' in results_df.columns:
        detailed_output = Path('metrics_results_detailed.pkl')
        results_df.to_pickle(detailed_output)
        print(f"Detailed results (with per-blendshape metrics) saved to {detailed_output}")
    
    # Print group metrics table if available
    if include_groups:
        print_group_metrics_table(results_df)
    
    # Create visualizations
    split_name = SPLIT_PATH.stem  # Get filename without extension
    if include_original:
        create_visualizations(results_df, split_name, DEBUG, DEBUG_NUM_ROWS)
        create_velocity_metrics_visualization(results_df, split_name, DEBUG, DEBUG_NUM_ROWS)
    if include_groups:
        create_group_visualizations(results_df, split_name, DEBUG, DEBUG_NUM_ROWS)


def create_visualizations(results_df, split_name=None, debug=False, debug_num_rows=None):
    """Create plotly visualizations for metrics."""
    # Create model labels for x-axis
    results_df['model_label'] = results_df.apply(
        lambda row: f"{row['model']}\n(h={row['history']}, l={row['lookahead']})", 
        axis=1
    )
    
    # Define metrics to plot
    metrics_config = [
        {'name': 'MSE', 'mean_col': 'mse_mean', 'std_col': 'mse_std', 'title': 'Mean Squared Error'},
        {'name': 'MAE', 'mean_col': 'mae_mean', 'std_col': 'mae_std', 'title': 'Mean Absolute Error'},
        {'name': 'RMSE', 'mean_col': 'rmse_mean', 'std_col': 'rmse_std', 'title': 'Root Mean Squared Error'},
        {'name': 'Correlation', 'mean_col': 'correlation_mean', 'std_col': 'correlation_std', 'title': 'Correlation'},
    ]
    
    # Filter out metrics that don't exist in the dataframe
    available_metrics = [m for m in metrics_config if m['mean_col'] in results_df.columns]
    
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
    n_models = len(results_df)
    model_colors = [color_palette[i % len(color_palette)] for i in range(n_models)]
    
    # Add bar plots for each metric
    for idx, metric in enumerate(available_metrics, 1):
        mean_col = metric['mean_col']
        std_col = metric['std_col']
        
        # Get values
        x_values = results_df['model_label'].tolist()
        y_values = results_df[mean_col].tolist()
        
        # Get error bars if available
        error_y = None
        if std_col in results_df.columns:
            error_y = dict(
                type='data',
                array=results_df[std_col].tolist(),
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


def create_velocity_metrics_visualization(results_df, split_name=None, debug=False, debug_num_rows=None):
    """Create visualization for velocity agreement and RMSE metrics - similar to plot_model_comparison."""
    blendshape_names = ['jawOpen', 'mouthFunnel', 'cheekPuff']
    
    # Create model labels
    results_df['model_label'] = results_df.apply(
        lambda row: f"{row['model']}\n(h={row['history']}, l={row['lookahead']})", 
        axis=1
    )
    
    model_labels = results_df['model_label'].tolist()
    
    # Color palette for blendshapes
    PLOT_COLORS = ['#ff7f0e', '#2ca02c', '#d62728']  # Orange, Green, Red
    
    # Create subplots: 3 columns for sign_match, r, and rmse
    fig = make_subplots(
        rows=1, 
        cols=3, 
        subplot_titles=("'%' of time movement is in the same direction", 
                       "Strength of velocity correlation",
                       "RMSE"), 
        shared_yaxes=False, 
        horizontal_spacing=0.1
    )
    
    for bs_name, color in zip(blendshape_names, PLOT_COLORS):
        # Extract metrics for this blendshape
        sign_means = []
        sign_stds = []
        r_means = []
        r_stds = []
        rmse_means = []
        rmse_stds = []
        
        for _, row in results_df.iterrows():
            sign_col = f'sign_match_{bs_name}_mean'
            sign_std_col = f'sign_match_{bs_name}_std'
            r_col = f'r_{bs_name}_mean'
            r_std_col = f'r_{bs_name}_std'
            rmse_col = f'rmse_{bs_name}_mean'
            rmse_std_col = f'rmse_{bs_name}_std'
            
            sign_means.append(row.get(sign_col, np.nan))
            sign_stds.append(row.get(sign_std_col, 0))
            r_means.append(row.get(r_col, np.nan))
            r_stds.append(row.get(r_std_col, 0))
            rmse_means.append(row.get(rmse_col, np.nan))
            rmse_stds.append(row.get(rmse_std_col, 0))
        
        # Sign match plot
        fig.add_trace(
            go.Scatter(
                x=model_labels, 
                y=sign_means, 
                mode='lines+markers', 
                name=f'{bs_name} (Sign Match)', 
                line=dict(color=color, width=3), 
                marker=dict(size=10, color=color), 
                error_y=dict(type='data', array=sign_stds, visible=True, color=color), 
                showlegend=False
            ), 
            row=1, 
            col=1
        )
        
        # Velocity correlation plot
        fig.add_trace(
            go.Scatter(
                x=model_labels, 
                y=r_means, 
                mode='lines+markers', 
                name=f'{bs_name}', 
                line=dict(color=color, width=3), 
                marker=dict(size=10, color=color), 
                error_y=dict(type='data', array=r_stds, visible=True, color=color), 
                showlegend=True
            ), 
            row=1, 
            col=2
        )
        
        # RMSE plot
        fig.add_trace(
            go.Scatter(
                x=model_labels, 
                y=rmse_means, 
                mode='lines+markers', 
                name=f'{bs_name} (RMSE)', 
                line=dict(color=color, width=3), 
                marker=dict(size=10, color=color), 
                error_y=dict(type='data', array=rmse_stds, visible=True, color=color), 
                showlegend=False
            ), 
            row=1, 
            col=3
        )
    
    title = "Model Performance Comparison - Velocity Agreement & RMSE"
    if split_name:
        title += f" - {split_name}"
    if debug and debug_num_rows:
        title += f" [DEBUG: {debug_num_rows} samples]"
    
    fig.update_layout(
        title_text=title,
        title_x=0.5,
        height=500, 
        width=1500, 
        hovermode='x unified', 
        legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
        plot_bgcolor='rgba(250, 250, 250, 1)',
        paper_bgcolor='white',
        font=dict(family='Arial, sans-serif', size=12, color='#2C3E50'),
    )
    
    fig.update_xaxes(title_text="Model", row=1, col=1)
    fig.update_xaxes(title_text="Model", row=1, col=2)
    fig.update_xaxes(title_text="Model", row=1, col=3)
    
    fig.show()
    
    output_html = Path('velocity_metrics_visualization.html')
    fig.write_html(str(output_html))
    print(f"\nVelocity metrics visualization saved to {output_html}")


def create_group_visualizations(results_df, split_name=None, debug=False, debug_num_rows=None):
    """Create plotly visualizations for blendshape group metrics."""
    # Extract group correlation columns
    group_corr_cols = [col for col in results_df.columns if col.startswith('group_') and col.endswith('_correlation_mean')]
    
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
    
    # Get group names in order
    group_names = [group_name_safe_to_original.get(
        col.replace('group_', '').replace('_correlation_mean', ''),
        col.replace('group_', '').replace('_correlation_mean', '')
    ) for col in group_corr_cols]
    
    # Create model labels
    results_df['model_label'] = results_df.apply(
        lambda row: f"{row['model']}\n(h={row['history']}, l={row['lookahead']})", 
        axis=1
    )
    
    # Extract group MSE columns
    group_mse_cols = [col for col in results_df.columns if col.startswith('group_') and col.endswith('_mse_mean')]
    
    # Heatmap: rows = models, columns = groups (Correlation)
    create_group_heatmap(results_df, group_names, group_corr_cols, split_name, debug, debug_num_rows, metric='Correlation')
    
    # Heatmap: rows = models, columns = groups (MSE)
    if group_mse_cols:
        # Get group names for MSE (should be same as correlation)
        group_names_mse = [group_name_safe_to_original.get(
            col.replace('group_', '').replace('_mse_mean', ''),
            col.replace('group_', '').replace('_mse_mean', '')
        ) for col in group_mse_cols]
        create_group_heatmap(results_df, group_names_mse, group_mse_cols, split_name, debug, debug_num_rows, metric='MSE')
    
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
    # For correlation: RdYlGn (green=good, red=bad, but reversed since higher is better)
    # For MSE: RdYlGn reversed (red=bad/high MSE, green=good/low MSE)
    if metric == 'Correlation':
        colorscale = 'RdYlGn'  # Higher is better
    else:  # MSE, MAE, RMSE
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


def plot_blendshape_groups_sample(model_name, sample_idx=0, history=None, lookahead=None, downsample_gt=None):
    """Plot predictions vs ground truth for each blendshape group on one sample.
    
    Args:
        model_name: Name of the model to plot
        sample_idx: Index of the sample in the split (default: 0)
        history: History value (default: DEFAULT_HISTORY)
        lookahead: Lookahead value (default: DEFAULT_LOOKAHEAD)
        downsample_gt: Whether to downsample GT (default: DEFAULT_DOWNSAMPLE_GT)
    """
    # Use defaults if not specified
    if history is None:
        history = DEFAULT_HISTORY
    if lookahead is None:
        lookahead = DEFAULT_LOOKAHEAD
    if downsample_gt is None:
        downsample_gt = DEFAULT_DOWNSAMPLE_GT
    
    # Load split
    df = load_split()
    
    if sample_idx >= len(df):
        print(f"Error: sample_idx {sample_idx} is out of range. Split has {len(df)} samples.")
        return
    
    # Get the sample
    row = df.iloc[sample_idx]
    run_path = row['run_path']
    
    print(f"\nPlotting sample {sample_idx}: {run_path}")
    print(f"Model: {model_name}, history={history}, lookahead={lookahead}")
    
    # Construct paths
    pred_path = construct_prediction_path(model_name, history, lookahead, run_path)
    gt_path = construct_gt_path(run_path)
    
    # Check if files exist
    if not pred_path.exists():
        print(f"Error: Prediction file not found: {pred_path}")
        return
    
    if not gt_path.exists():
        print(f"Error: Ground truth file not found: {gt_path}")
        return
    
    # Load data
    pred = np.load(pred_path)
    gt = np.load(gt_path)
    
    # Downsample GT if needed
    if downsample_gt:
        mask = np.ones(gt.shape[0], dtype=bool)
        mask[5::6] = False
        gt = gt[mask]
    
    # Align lengths if needed
    if np.abs(pred.shape[0] - gt.shape[0]) == 1:
        size = min(pred.shape[0], gt.shape[0])
        pred = pred[:size]
        gt = gt[:size]
    
    if pred.shape != gt.shape:
        print(f"Error: Shape mismatch - pred: {pred.shape}, gt: {gt.shape}")
        return
    
    # Get group indices
    group_indices = get_blendshape_group_indices()
    
    # Create subplots: one for each group
    n_groups = len(BLENDSHAPE_GROUPS)
    fig = make_subplots(
        rows=n_groups,
        cols=1,
        subplot_titles=list(BLENDSHAPE_GROUPS.keys()),
        vertical_spacing=0.08,
        shared_xaxes=True
    )
    
    # Color palette for blendshapes within each group
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']
    
    # Time axis (frames)
    time_axis = np.arange(pred.shape[0])
    
    # Plot each group
    for group_idx, (group_name, blendshape_set) in enumerate(BLENDSHAPE_GROUPS.items(), 1):
        indices = group_indices[group_name]
        
        if len(indices) == 0:
            continue
        
        # Get blendshape names for this group
        blendshape_names = [BLENDSHAPES_ORDERED[i] for i in indices]
        
        # Plot each blendshape in the group
        for bs_idx, (bs_name, bs_idx_in_array) in enumerate(zip(blendshape_names, indices)):
            color = colors[bs_idx % len(colors)]
            
            # Plot GT
            fig.add_trace(
                go.Scatter(
                    x=time_axis,
                    y=gt[:, bs_idx_in_array],
                    mode='lines',
                    name=f'{bs_name} (GT)',
                    line=dict(color=color, width=2, dash='solid'),
                    legendgroup=f'{group_name}_{bs_name}',
                    showlegend=True,
                ),
                row=group_idx,
                col=1
            )
            
            # Plot Pred
            fig.add_trace(
                go.Scatter(
                    x=time_axis,
                    y=pred[:, bs_idx_in_array],
                    mode='lines',
                    name=f'{bs_name} (Pred)',
                    line=dict(color=color, width=2, dash='dash'),
                    legendgroup=f'{group_name}_{bs_name}',
                    showlegend=True,
                ),
                row=group_idx,
                col=1
            )
        
        # Update y-axis for this subplot
        fig.update_yaxes(title_text="Blendshape Value", row=group_idx, col=1)
    
    # Update x-axis for bottom subplot
    fig.update_xaxes(title_text="Frame", row=n_groups, col=1)
    
    # Update layout
    title = f"Blendshape Groups: GT vs Pred - {model_name}"
    title += f"\nSample: {run_path.split('/')[-1] if '/' in run_path else run_path}"
    
    fig.update_layout(
        title_text=title,
        title_x=0.5,
        title_font=dict(size=16, color='#2C3E50'),
        height=200 * n_groups,
        width=1400,
        plot_bgcolor='rgba(250, 250, 250, 1)',
        paper_bgcolor='white',
        font=dict(family='Arial, sans-serif', size=11, color='#2C3E50'),
        legend=dict(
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
    
    # Update axes styling
    for i in range(1, n_groups + 1):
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
    
    # Show the plot
    fig.show()
    
    # Save the plot
    output_html = Path(f'blendshape_groups_sample_{sample_idx}_{model_name}.html')
    fig.write_html(str(output_html))
    print(f"\nPlot saved to {output_html}")


if __name__ == '__main__':
    main()
    
    # Plot blendshape groups for one sample:
    plot_blendshape_groups_sample(
        model_name='blendshapes_loud',  # Change to your model name
        sample_idx=0,  # Change to desired sample index
        history=800,  # Optional, defaults to DEFAULT_HISTORY
        lookahead=1,  # Optional, defaults to DEFAULT_LOOKAHEAD
        downsample_gt=True  # Optional, defaults to DEFAULT_DOWNSAMPLE_GT
    )