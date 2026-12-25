"""Restricted .npy loader: numeric/string arrays only, never pickle.

Label dictionaries stored as object arrays require pickle; those are
refused here. Callers needing dict labels must convert them to a safe
format (JSON/npz of numeric arrays) first.
"""
import numpy as np


def restricted_load_npy(path):
    return np.load(path, allow_pickle=False)
