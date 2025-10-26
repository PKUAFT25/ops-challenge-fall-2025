import numpy as np
import pandas as pd
from numba import njit


@njit(cache=True)
def _rolling_rank(values: np.ndarray, window: int) -> np.ndarray:
    """Compute rolling percentile rank for a 1D float array."""
    size = values.size
    result = np.empty(size, dtype=np.float32)

    for i in range(size):
        start = 0
        if i + 1 > window:
            start = i + 1 - window

        current = values[i]
        length = i - start + 1

        if np.isnan(current):
            result[i] = 0.0
            continue

        count = 0
        for j in range(start, i + 1):
            val = values[j]
            if not np.isnan(val) and val <= current:
                count += 1

        result[i] = np.float32(count / length)

    return result


def ops_rolling_rank(input_path: str, window: int = 20) -> np.ndarray:
    if window < 1:
        raise ValueError("window must be a positive integer")

    df = pd.read_parquet(input_path, columns=["symbol", "Close"])

    if df.empty:
        return np.empty((0, 1), dtype=np.float32)

    symbols = df["symbol"].to_numpy()
    close_values = df["Close"].to_numpy(dtype=np.float32, copy=False)
    output = np.empty(close_values.shape[0], dtype=np.float32)

    change_points = np.flatnonzero(symbols[1:] != symbols[:-1]) + 1
    segment_count = change_points.size + 1
    unique_count = pd.unique(symbols).size

    if segment_count == unique_count:
        start = 0
        for end in change_points:
            output[start:end] = _rolling_rank(close_values[start:end], window)
            start = end
        output[start:] = _rolling_rank(close_values[start:], window)
    else:
        for _, indices in df.groupby("symbol", sort=False).groups.items():
            pos = indices.to_numpy()
            segment = np.ascontiguousarray(close_values[pos])
            output[pos] = _rolling_rank(segment, window)

    return output.reshape(-1, 1)


