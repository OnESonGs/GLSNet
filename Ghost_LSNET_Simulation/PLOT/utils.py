import sys
from pathlib import Path

import numpy as np
import scipy.stats as stats
import torch

PLOT_DIR = Path(__file__).resolve().parent
SIM_DIR = PLOT_DIR.parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from common import Baseline_MLP, wiener_filter_rows  # noqa: E402


def calculate_mse(original: np.ndarray, filtered: np.ndarray) -> float:
    return float(np.mean((original - filtered) ** 2))


def WIENER_FILTER_LOAD(dbvalue, channel_name: str, XX: np.ndarray, YY: np.ndarray, loop: int):
    """
    Bootstrap MSE evaluation for adaptive-window 1D Wiener filtering (window sizes 3..19).

    Precomputes row-wise Wiener filtering once across all channel realizations and reuses
    per-row MSE during the bootstrap loop, preserving exact RNG draw order while running
    thousands of times faster.
    """
    n_total = XX.shape[0]
    sample_size = min(1000, n_total)
    num_signals = XX.shape[-1]

    tperfect_all = YY.reshape(n_total, num_signals)
    tnoisy_all = XX.reshape(n_total, num_signals)

    orig_row_mse = np.mean((tperfect_all - tnoisy_all) ** 2, axis=1)
    size_row_mse = {}
    for size in range(3, 20):
        filtered_all = wiener_filter_rows(tnoisy_all, mysize=size)
        size_row_mse[size] = np.mean((tperfect_all - filtered_all) ** 2, axis=1)

    mse_list = []
    for _ in range(loop):
        indices = np.random.choice(n_total, size=sample_size, replace=True)
        mmse_opt = float(np.mean(orig_row_mse[indices]))

        for size in range(3, 20):
            mmse = float(np.mean(size_row_mse[size][indices]))
            if mmse < mmse_opt:
                mmse_opt = mmse

        mse_list.append(mmse_opt)

    return mse_list


def get_flops(model_cls, input_length: int = 1001):
    """Profile and print model GFLOPs and parameter count (batch size = 8, as in paper)."""
    from thop import profile

    model = model_cls()
    dummy_input = torch.randn(8, 1, input_length)
    flops, params = profile(model, inputs=(dummy_input,), verbose=False)
    print(f"{model.name}: FLOPs: {flops / 1e9:.6f} GFLOPs, Params: {params / 1e6:.3f} M")
    return flops, params


def mean_confidence_interval(data, confidence: float = 0.99):
    arr = np.asarray(data, dtype=np.float64)
    mean = float(np.mean(arr))
    if len(arr) <= 1:
        return mean, mean, mean
    sem = float(stats.sem(arr))
    interval = float(sem * stats.t.ppf((1.0 + confidence) / 2.0, len(arr) - 1))
    return mean, mean - interval, mean + interval


if __name__ == "__main__":
    from DNCNN.DNCNN import DNCNN
    from GHOST_LSNET.Ghost_LSNet import LSGhostNet_1D
    from LSNET.LSNet import LSNet_1D

    get_flops(LSGhostNet_1D)
    get_flops(LSNet_1D)
    get_flops(DNCNN)
    get_flops(Baseline_MLP, input_length=20)
