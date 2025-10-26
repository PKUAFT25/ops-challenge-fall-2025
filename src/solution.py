from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit


@njit(cache=True)
def _rolling_percentile_rank(values: np.ndarray, window: int) -> np.ndarray:
    n = values.shape[0]
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        start = 0
        if i + 1 > window:
            start = i + 1 - window
        current_val = values[i]
        total = i - start + 1
        count = 0
        for j in range(start, i + 1):
            if values[j] <= current_val:
                count += 1
        out[i] = count / total
    return out


def ops_rolling_rank(input_path: str, window: int = 20) -> np.ndarray:
    df = pd.read_parquet(input_path)

    close_values = np.ascontiguousarray(df["Close"].to_numpy(dtype=np.float64))
    indices_map = df.groupby("symbol", sort=False).indices

    result = np.empty(close_values.shape[0], dtype=np.float32)
    for idx in indices_map.values():
        group_vals = close_values[idx]
        result[idx] = _rolling_percentile_rank(group_vals, window)

    return result[:, None]
