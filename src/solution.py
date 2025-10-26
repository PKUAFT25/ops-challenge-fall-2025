import numpy as np
import pandas as pd
from numba import njit


@njit
def _rolling_rank(
    values: np.ndarray,
    codes: np.ndarray,
    n_symbols: int,
    window: int,
) -> np.ndarray:
    """
    Compute rolling percentile ranks symbol-by-symbol while preserving row order.
    """
    n = values.size
    out = np.empty(n, dtype=np.float32)

    if window < 1:
        window = 1

    # Per-symbol circular buffers store the latest `window` values.
    buffers = np.empty((n_symbols, window), dtype=np.float64)
    counts = np.zeros(n_symbols, dtype=np.int32)
    next_pos = np.zeros(n_symbols, dtype=np.int32)

    for idx in range(n):
        sym = codes[idx]
        insert_pos = next_pos[sym]
        buffers[sym, insert_pos] = values[idx]

        count = counts[sym]
        if count < window:
            count += 1
            counts[sym] = count
        next_pos[sym] = (insert_pos + 1) % window

        val = values[idx]
        valid_len = count
        rank_sum = 0
        for j in range(valid_len):
            if buffers[sym, j] <= val:
                rank_sum += 1

        out[idx] = rank_sum / valid_len

    return out


def ops_rolling_rank(input_path: str, window: int = 20) -> np.ndarray:
    df = pd.read_parquet(input_path, columns=["symbol", "Close"])

    symbols, uniques = pd.factorize(df["symbol"], sort=False)
    n_symbols = uniques.size

    # Use float64 values to keep numerical stability inside numba loop.
    values = df["Close"].to_numpy(dtype=np.float64, copy=False)
    codes = symbols.astype(np.int32, copy=False)

    ranks = _rolling_rank(values, codes, n_symbols, int(window))

    return ranks.reshape(-1, 1)
