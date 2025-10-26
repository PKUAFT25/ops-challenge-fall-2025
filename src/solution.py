import pandas as pd
import numpy as np
import numba
import os

# 1. 导入 joblib
from joblib import Parallel, delayed

# --------------------------------------------------------------------
# 2. Numba JIT 函数
# --------------------------------------------------------------------
@numba.njit
def numba_rank_window(window_data: np.ndarray) -> float:
    n = window_data.shape[0]
    if n == 0:
        return np.nan
    current_val = window_data[-1]
    if np.isnan(current_val):
        return np.nan
    rank_sum = 0
    valid_count = 0
    for i in range(n):
        val = window_data[i]
        if not np.isnan(val):
            valid_count += 1
            if val <= current_val:
                rank_sum += 1
    if valid_count == 0:
        return np.nan
    return rank_sum / valid_count

# --------------------------------------------------------------------
# 3. Worker 函数 (保持在顶层)
# --------------------------------------------------------------------
def rolling_percentile_rank_worker(series: pd.Series) -> pd.Series:
    """
    对单个 Series (即单个 symbol) 计算 rolling rank
    """
    return series.rolling(window=20, min_periods=1).apply(
        numba_rank_window, raw=True
    )

# --------------------------------------------------------------------
# 4. 主函数 (使用 Joblib)
# --------------------------------------------------------------------
def ops_rolling_rank(input_path: str, window: int = 20) -> np.ndarray:
    
    # a. 读取数据
    df = pd.read_parquet(input_path)
    
    # b. 确定要使用的核心数
    # n_jobs=-1 告诉 joblib 使用所有可用的核心
    num_cores = -1 
    
    # c. 准备数据：拆分为 Series 列表
    groups = [group['Close'] for _, group in df.groupby('symbol')]
    
    # d. 使用 Joblib 并行执行
    #    这就是 joblib 的魔力所在。它比 Pool 更健壮。
    results_list = Parallel(n_jobs=num_cores)(
        delayed(rolling_percentile_rank_worker)(group) for group in groups
    )
        
    # e. 合并结果并按原始索引排序
    ranks = pd.concat(results_list).sort_index()

    # f. 返回最终结果
    res = ranks.values.astype(np.float32)
    return res[:, None] # must be [N, 1]