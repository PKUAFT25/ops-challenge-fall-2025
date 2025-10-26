import numpy as np
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import as_strided

def _rolling_rank_last_fast(x: np.ndarray, window: int, blk: int = 5_000_000) -> np.ndarray:
    """
    返回“百分位”：窗口内 <= 末端值 的数量 / 窗口长度。
    形状 (n,)；前 window-1 个点按 min_periods=1 计算。
    采用计数法 + 分块，比逐行排序更快。
    """
    assert x.ndim == 1
    x = np.asarray(x, dtype=np.float32, order="C")
    n = x.size
    w = int(window)

    out = np.empty(n, dtype=np.float32)
    if n == 0:
        return out

    # (1) 前 w-1 个位置：min_periods=1，用当前长度 L=i+1
    upto = min(w - 1, n)
    for i in range(upto):
        L = i + 1
        win = x[:L]
        out[i] = (win <= win[-1]).sum() / float(L)

    # (2) 其余完整窗口：计数法（不排序） + 分块
    if n >= w:
        one = x.strides[0]
        num = n - w + 1
        base = 0
        while base < num:
            take = min(blk, num - base)
            X = as_strided(
                x[base: base + take + w - 1],
                shape=(take, w),
                strides=(one, one)
            )
            last = X[:, -1][:, None]            # (take,1)
            cnt = (X <= last).sum(axis=1)       # (take,)
            out[w - 1 + base: w - 1 + base + take] = cnt.astype(np.float32) / float(w)
            base += take

    return out



def ops_rolling_rank(input_path: str, window: int = 20) -> np.ndarray:
    table = pq.read_table(input_path, columns=["symbol", "Close"])
    encoded = table["symbol"].dictionary_encode().combine_chunks()
    codes = encoded.indices.to_numpy(zero_copy_only=False)
    close = table["Close"].to_numpy(zero_copy_only=False).astype(np.float32)

    n = close.size
    if n == 0:
        return np.empty((0, 1), dtype=np.float32)

    w = int(window)

    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    sorted_close = close[order]

    out_sorted = np.empty(n, dtype=np.float32)
    diff = np.diff(sorted_codes)
    starts = np.r_[0, np.nonzero(diff)[0] + 1]
    ends = np.r_[starts[1:], n]

    for s, e in zip(starts, ends):
        out_sorted[s:e] = _rolling_rank_last_fast(sorted_close[s:e], w, blk=5_000_000)

    result = np.empty(n, dtype=np.float32)
    result[order] = out_sorted
    return result.reshape(-1, 1)
