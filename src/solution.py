import numpy as np
import pandas as pd
from numba import njit


@njit(cache=True)
def _remove_from_sorted(buf: np.ndarray, size: int, value: float) -> int:
    idx = -1
    if np.isnan(value):
        for i in range(size - 1, -1, -1):
            if np.isnan(buf[i]):
                idx = i
                break
    else:
        for i in range(size):
            if buf[i] == value:
                idx = i
                break

    if idx == -1:
        return size

    for j in range(idx, size - 1):
        buf[j] = buf[j + 1]

    return size - 1


@njit(cache=False)
def _insertion_index(buf: np.ndarray, size: int, value: float) -> int:
    if size == 0:
        return 0
    if np.isnan(value):
        return size

    left = 0
    right = size
    while left < right:
        mid = (left + right) // 2
        mid_val = buf[mid]
        if np.isnan(mid_val):
            right = mid
        elif mid_val <= value:
            left = mid + 1
        else:
            right = mid
    return left


@njit(cache=False)
def rolling_rank_numba(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 0:
        raise ValueError("window must be a positive integer")

    n = values.shape[0]
    out = np.empty(n, dtype=np.float32)
    if n == 0:
        return out

    sorted_buf = np.empty(window, dtype=values.dtype)
    size = 0

    for i in range(n):
        current = values[i]
        if size == window:
            old_value = values[i - window]
            size = _remove_from_sorted(sorted_buf, size, old_value)

        pos = _insertion_index(sorted_buf, size, current)
        for j in range(size, pos, -1):
            buf_idx = j
            sorted_buf[buf_idx] = sorted_buf[buf_idx - 1]
        sorted_buf[pos] = current
        size += 1

        if np.isnan(current):
            out[i] = 0.0
        else:
            out[i] = (pos + 1) / size

    return out


def ops_rolling_rank(input_path: str, window: int = 20) -> np.ndarray:
    df = pd.read_parquet(input_path, columns=["symbol", "Close"]).reset_index(drop=True)
    close_values = df["Close"].to_numpy(dtype=np.float32, copy=True)
    output = np.empty(close_values.shape[0], dtype=np.float32)

    grouped = df.groupby("symbol", sort=False)
    for idx in grouped.indices.values():
        positions = np.asarray(idx, dtype=np.int64)
        segment = np.ascontiguousarray(close_values[positions])
        output[positions] = rolling_rank_numba(segment, int(window))

    return output[:, None]
