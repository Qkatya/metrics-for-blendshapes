import pandas as pd
import cx_Oracle as cx


run_path_to_query = "', '".join(df.run_path.astype(str).values)

query = f"""
SELECT 
    f.q_stage_relative_path as run_path,
    ed.descriptor_value as have_glasses
    
FROM dwh.q_frames_details as f
LEFT JOIN public.experiment_descriptors as ed ON ed.experiment_id = f.session_id
WHERE ed.descriptor_type = 'glasses'
AND f.q_stage_relative_path IN ('{run_path_to_query}')
"""

# Execute the query
df = cx.read_sql(
    "postgresql://bits_viewer:qviewer1@q-data-db-replica.q.ai:5432/q-data-db-prod",
    query,
    return_type="pandas"
)

df.head()
