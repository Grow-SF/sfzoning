"""Deterministic compressed .npz writer (fixed zip timestamps so identical arrays produce identical bytes)."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

NPZ_DATE = (1980, 1, 1, 0, 0, 0)


def save_npz(f: Path, **arrays) -> None:
    """Write a compressed .npz whose zip members carry fixed timestamp `NPZ_DATE`."""
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
        for name, a in arrays.items():
            info = zipfile.ZipInfo(f"{name}.npy", NPZ_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            with z.open(info, "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(a), allow_pickle=False)
