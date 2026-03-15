import sys
from pathlib import Path
import pandas as pd

sys.path.append('/home/tzahi.gabzi/Projects/Misplacement/')

from adaptive_spot_tracker_for_algo import *

from pandarallel import pandarallel

pandarallel.initialize(progress_bar=True)

imu_base_path = Path('/mnt/A3000/Recordings/v2_data/')
dd1["spots_png_path"] = dd1[['run_path', 'tar_id', 'placement']].apply(lambda row: imu_base_path/row['run_path']/(str(row['tar_id'])+ '.' + str(row['placement']) + '.png'), axis=1)

config = AnalysisConfig()

dd1[['delta_x','delta_y', 'saturation_pct', 'mean_energy']] = dd1['spots_png_path'].parallel_apply(lambda p: analyze_image_regions(p, config)).apply(pd.Series)