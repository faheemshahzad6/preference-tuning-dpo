"""Preference tuning on a laptop: a pairwise reward model and DPO, evaluated on held-out pairs."""

import os

# Cap the MPS allocator at about 16 GB on a 128 GB Mac so this can share the machine with other jobs.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.15")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.1")
