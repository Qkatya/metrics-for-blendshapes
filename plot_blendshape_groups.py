#!/usr/bin/env python3
"""
Standalone script to plot blendshape groups (GT vs Pred) for one sample.
"""

from calculate_metrics import plot_blendshape_groups_sample, DEFAULT_HISTORY, DEFAULT_LOOKAHEAD, DEFAULT_DOWNSAMPLE_GT

# Configuration - modify these values
MODEL_NAME = 'blendshapes_loud'  # Change to your model name
SAMPLE_IDX = 0  # Index of sample in the split (0 = first sample)
HISTORY = DEFAULT_HISTORY  # Optional: specify history value
LOOKAHEAD = DEFAULT_LOOKAHEAD  # Optional: specify lookahead value
DOWNSAMPLE_GT = DEFAULT_DOWNSAMPLE_GT  # Optional: whether to downsample GT

if __name__ == '__main__':
    plot_blendshape_groups_sample(
        model_name=MODEL_NAME,
        sample_idx=SAMPLE_IDX,
        history=HISTORY,
        lookahead=LOOKAHEAD,
        downsample_gt=DOWNSAMPLE_GT
    )
