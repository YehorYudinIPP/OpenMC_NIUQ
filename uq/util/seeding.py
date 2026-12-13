"""
seeding.py - reproducible per-run random seeds for UQ campaigns.

Each campaign has one master seed.  Run *i* gets an OpenMC transport seed and
a pebble-packing seed drawn from ``numpy.random.SeedSequence(master_seed,
spawn_key=(i,))``: statistically independent streams, fully reproducible from
(master_seed, run index).
"""

import hashlib
import os
import re

import numpy as np

SEED_COLUMNS = ('openmc_seed', 'pebble_seed')

_RUN_DIR_RE = re.compile(r'run_(\d+)$')


def draw_master_seed():
    """Draw a fresh master seed from OS entropy (positive, fits in int63)."""
    return int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0]) >> 1


def run_index_from_dir(target_dir):
    """
    Run index from an EasyVVUQ run directory (``.../run_<N>``).

    Falls back to a stable hash of the absolute path when the name does not
    follow the EasyVVUQ convention.
    """
    name = os.path.basename(os.path.normpath(target_dir))
    match = _RUN_DIR_RE.search(name)
    if match:
        return int(match.group(1))
    digest = hashlib.sha256(os.path.abspath(target_dir).encode()).digest()
    return int.from_bytes(digest[:4], 'little')


def derive_run_seeds(master_seed, run_index):
    """
    Return ``(openmc_seed, pebble_seed)`` for one run.

    Both are positive ints < 2**32 (valid for OpenMC and Python ``random``).
    """
    ss = np.random.SeedSequence(int(master_seed), spawn_key=(int(run_index),))
    a, b = ss.generate_state(2, dtype=np.uint32)
    return int(a) + 1, int(b) + 1
