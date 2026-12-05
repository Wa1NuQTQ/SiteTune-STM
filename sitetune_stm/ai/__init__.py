"""Local YOLO detection and DINO feature adapters."""

import os

# This application uses PyTorch only. Keep Transformers from importing
# unrelated TensorFlow/JAX installations in the user's Python environment.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
