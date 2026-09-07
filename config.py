
from pathlib import Path

RAW_DIR = Path("data/raw/extracted/training_data")           # shapenet_car_dataset.py raw meshes
CACHE_DIR = Path("data/shape-net/cache")                                # cached .npz + manifest.json
CKPT_DIR = Path("checkpoints")                                # training checkpoints


BLENDEDNET_RAW_DIR = Path("data/blendednet_raw")
BLENDEDNET_CACHE_ARCHIVE = BLENDEDNET_RAW_DIR / "blendednet_cache.tar.gz"  # packed cache from blendednet_dataset.py
BLENDEDNET_CACHE_DIR = Path("data/blendednet-data/cache_blendednet")                      # extracted .npz + manifest.json
BLENDEDNET_CKPT_DIR = Path("checkpoints_blendednet")