"""Keep files created by the local Method 1 run inside this checkout."""
import os
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent / 'local_data' / 'method1'
WEIGHTS = BASE / 'weights' / 'tabicl-classifier-v1.1-0506.ckpt'
if not WEIGHTS.is_file():
    raise FileNotFoundError(WEIGHTS)
for variable, subdir in {
    'TEMP': 'tmp', 'TMP': 'tmp', 'TMPDIR': 'tmp', 'JOBLIB_TEMP_FOLDER': 'tmp/joblib',
    'HF_HOME': 'cache/huggingface', 'HF_HUB_CACHE': 'cache/huggingface/hub',
    'HUGGINGFACE_HUB_CACHE': 'cache/huggingface/hub', 'TORCH_HOME': 'cache/torch',
    'TORCHINDUCTOR_CACHE_DIR': 'cache/inductor', 'TRITON_CACHE_DIR': 'cache/triton',
    'CUDA_CACHE_PATH': 'cache/cuda', 'NUMBA_CACHE_DIR': 'cache/numba',
    'MPLCONFIGDIR': 'cache/matplotlib', 'XDG_CACHE_HOME': 'cache',
    'PYTHONPYCACHEPREFIX': 'cache/pycache',
}.items():
    path = BASE / subdir
    path.mkdir(parents=True, exist_ok=True)
    os.environ[variable] = str(path)
os.environ['METHOD1_CHECKPOINT'] = str(WEIGHTS)
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
