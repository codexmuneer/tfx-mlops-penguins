import os
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_ROOT = os.path.join(ROOT_DIR, '..', 'data')  # default data folder (project/data)
PIPELINE_ROOT = os.path.join(ROOT_DIR, '..', 'pipeline_output')
METADATA_PATH = os.path.join(ROOT_DIR, 'metadata', 'metadata.db')
SERVING_MODEL_DIR = os.path.join(ROOT_DIR, '..', 'serving_model')
TFX_TEMP_DIR = os.path.join(ROOT_DIR, '..', 'tfx_temp')
