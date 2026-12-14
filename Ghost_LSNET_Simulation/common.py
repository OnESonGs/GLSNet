import logging
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import scipy.interpolate as si
from scipy.io import loadmat
from scipy.ndimage import correlate1d
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.utils.data import Dataset

# Root directory of Ghost_LSNET_Simulation
SIM_DIR = Path(__file__).resolve().parent

# Standard IEEE 802.11 / WLAN subcarrier index grids (excluding 5 DC subcarriers -2..2)
SCIDX_4X = np.hstack((np.arange(-500, -2, 1), np.arange(3, 501, 1)))
SCIDX_2X = np.hstack((np.arange(-500, -2, 2), np.arange(4, 501, 2)))
TARGET_SCIDX_4X = np.arange(-500, 501, 1)
MID_INDICES = SCIDX_4X + 500


# Backward- and forward-compatible AMP custom autograd decorators (PyTorch <2.4 and >=2.4)
if hasattr(torch, "amp") and hasattr(torch.amp, "custom_fwd"):
    def _custom_fwd(**kwargs):
        return torch.amp.custom_fwd(device_type="cuda", **kwargs)

    def _custom_bwd(fn):
        return torch.amp.custom_bwd(fn, device_type="cuda")
else:
    _custom_fwd = torch.cuda.amp.custom_fwd
    _custom_bwd = torch.cuda.amp.custom_bwd


def set_seed(seed: int = 777777) -> None:
    """Set random seeds for NumPy and PyTorch (CPU & CUDA) to reproduce paper results."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SkaFunction(Function):
    """1D Small-Kernel Aggregation (spatial-adaptive grouped convolution) autograd function."""

    @staticmethod
    @_custom_fwd(cast_inputs=torch.float32)
    def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        kernel_size = w.shape[2]
        pad = (kernel_size - 1) // 2
        ctx.save_for_backward(x, w)
        ctx.pad = pad

        _, in_channels, _ = x.shape
        weight_channels = w.shape[1]
        x_padded = F.pad(x, (pad, pad), mode="constant", value=0)
        x_unfold = x_padded.unfold(2, kernel_size, 1).permute(0, 1, 3, 2)
        group_indices = torch.arange(in_channels, device=x.device) % weight_channels
        w_expanded = w[:, group_indices]
        return (x_unfold * w_expanded).sum(dim=2)

    @staticmethod
    @_custom_bwd
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x, w = ctx.saved_tensors
        pad = ctx.pad
        batch_size, in_channels, length = x.shape
        weight_channels = w.shape[1]
        kernel_size = w.shape[2]

        x_padded = F.pad(x, (pad, pad), mode="constant", value=0)
        x_unfold = x_padded.unfold(2, kernel_size, 1).permute(0, 1, 3, 2)
        group_indices = torch.arange(in_channels, device=x.device) % weight_channels
        w_expanded = w[:, group_indices]

        grad_input = None
        if ctx.needs_input_grad[0]:
            grad_output_expanded = grad_output.unsqueeze(2)
            grad_input_unfold = (grad_output_expanded * w_expanded).permute(0, 1, 3, 2)
            grad_input_padded = F.fold(
                grad_input_unfold.contiguous().view(batch_size, in_channels * kernel_size, length),
                output_size=(1, length + 2 * pad),
                kernel_size=(1, kernel_size),
                padding=(0, 0),
                stride=(1, 1),
            ).squeeze(2)
            grad_input = grad_input_padded[:, :, pad : pad + length]

        grad_weight = None
        if ctx.needs_input_grad[1]:
            grad_output_expanded = grad_output.unsqueeze(2)
            grad_weight_per_channel = x_unfold * grad_output_expanded
            grad_weight = torch.zeros_like(w)
            for group_idx in range(weight_channels):
                mask = group_indices == group_idx
                if mask.any():
                    grad_weight[:, group_idx] = grad_weight_per_channel[:, mask].sum(dim=1)

        return grad_input, grad_weight


class SKA1d(nn.Module):
    def __init__(self, in_channels: int, groups: int = None):
        super().__init__()
        self.groups = groups or max(1, in_channels // 4)

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return SkaFunction.apply(x, weight)


class Conv1d_BN(nn.Sequential):
    def __init__(
        self,
        a: int,
        b: int,
        ks: int = 1,
        stride: int = 1,
        pad: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bn_weight_init: float = 1,
    ):
        super().__init__()
        self.add_module(
            "c",
            nn.Conv1d(a, b, ks, stride, pad, dilation, groups, bias=False),
        )
        self.add_module("bn", nn.BatchNorm1d(b))
        nn.init.constant_(self.bn.weight, bn_weight_init)
        nn.init.constant_(self.bn.bias, 0)

    @torch.no_grad()
    def fuse(self) -> nn.Conv1d:
        c, bn = self._modules.values()
        w = bn.weight / (bn.running_var + bn.eps) ** 0.5
        w = c.weight * w[:, None, None]
        b = bn.bias - bn.running_mean * bn.weight / (bn.running_var + bn.eps) ** 0.5
        m = nn.Conv1d(
            w.size(1) * self.c.groups,
            w.size(0),
            self.c.kernel_size,
            stride=self.c.stride,
            padding=self.c.padding,
            dilation=self.c.dilation,
            groups=self.c.groups,
            device=c.weight.device,
            dtype=c.weight.dtype,
        )
        m.weight.data.copy_(w)
        m.bias.data.copy_(b)
        return m


class Attention1d(nn.Module):
    def __init__(
        self,
        dim: int,
        key_dim: int,
        num_heads: int = 8,
        attn_ratio: int = 4,
        resolution: int = 16,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.scale = key_dim ** -0.5
        self.key_dim = key_dim
        self.nh_kd = nh_kd = key_dim * num_heads
        self.d = int(attn_ratio * key_dim)
        self.dh = int(attn_ratio * key_dim) * num_heads
        self.attn_ratio = attn_ratio
        h = self.dh + nh_kd * 2

        self.qkv = Conv1d_BN(dim, h, ks=1)
        self.proj = nn.Sequential(
            nn.ReLU(),
            Conv1d_BN(self.dh, dim, bn_weight_init=0),
        )
        self.dw = Conv1d_BN(nh_kd, nh_kd, 3, 1, 1, groups=nh_kd)

        # Vectorized relative-distance index matrix: identical to |i - j| lookup table
        coords = torch.arange(resolution, dtype=torch.long)
        bias_idxs = (coords.unsqueeze(1) - coords.unsqueeze(0)).abs()
        self.attention_biases = nn.Parameter(torch.zeros(num_heads, resolution))
        self.register_buffer("attention_bias_idxs", bias_idxs)

    @torch.no_grad()
    def train(self, mode: bool = True):
        super().train(mode)
        if hasattr(self, "ab"):
            del self.ab
        if not mode:
            self.ab = self.attention_biases[:, self.attention_bias_idxs]
        return self

    def _apply(self, fn):
        super()._apply(fn)
        if hasattr(self, "ab"):
            with torch.no_grad():
                self.ab = self.attention_biases[:, self.attention_bias_idxs]
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        if not self.training:
            with torch.no_grad():
                self.ab = self.attention_biases[:, self.attention_bias_idxs]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, L = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, -1, L).split([self.nh_kd, self.nh_kd, self.dh], dim=1)
        q = self.dw(q)
        q = q.view(B, self.num_heads, -1, L)
        k = k.view(B, self.num_heads, -1, L)
        v = v.view(B, self.num_heads, -1, L)

        bias = (
            self.attention_biases[:, self.attention_bias_idxs]
            if self.training
            else self.ab
        )
        attn = ((q.transpose(-2, -1) @ k) * self.scale + bias).softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).reshape(B, -1, L)
        return self.proj(x)


class Residual(nn.Module):
    def __init__(self, m: nn.Module, drop: float = 0.0):
        super().__init__()
        self.m = m
        self.drop = drop

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.drop > 0:
            mask = (
                torch.rand(x.size(0), 1, 1, device=x.device)
                .ge_(self.drop)
                .div(1 - self.drop)
                .detach()
            )
            return x + self.m(x) * mask
        return x + self.m(x)


class Baseline_MLP(nn.Module):
    """Edge-subcarrier MLP denoiser used alongside LSGhostNet-1D."""

    def __init__(self):
        super(Baseline_MLP, self).__init__()
        self.name = "Baseline_MLP"
        self.fc1 = nn.Linear(20, 16)
        self.relu = nn.ReLU()
        self.fc3 = nn.Linear(16, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.relu(x)
        return self.fc3(x)


def my_loss(y_p: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """Mean L-infinity (max absolute subcarrier error) loss used in the paper."""
    return torch.max(torch.abs(y_p - y_true), dim=-1)[0].mean()


def slice_with_margin(tensor: torch.Tensor, margin: int) -> torch.Tensor:
    """Slice edge subcarriers according to margin (0: full band, >0 / <0: trim edges)."""
    if margin == 0:
        return tensor
    if margin > 0:
        return tensor[:, :, margin:-margin]
    return tensor[:, :, -margin:margin]


class CustomDataset(Dataset):
    """Residual noise-learning dataset returning (noisy_signal, noise = noisy - perfect)."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor):
        self.x = x  # noisy data
        self.y = y  # perfect data

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.x[idx] - self.y[idx]


def resolve_dataset_dir(folder_name: str = None) -> Path:
    """Resolve the dataset directory reliably regardless of current working directory."""
    if folder_name:
        candidate = Path(folder_name) / "dataset"
        if candidate.exists():
            return candidate
        if Path(folder_name) not in (Path(".."), Path("../"), Path("."), Path("./")):
            return candidate
    return SIM_DIR / "dataset"


def _interp_4x80(y_2d: np.ndarray) -> np.ndarray:
    """Fast vectorized linear interpolation of the 5 DC subcarriers (-2, -1, 0, 1, 2)."""
    out = np.empty((y_2d.shape[0], 1001), dtype=y_2d.dtype)
    out[:, :498] = y_2d[:, :498]
    weights = (np.arange(1, 6, dtype=y_2d.dtype) / 6.0)[None, :]
    out[:, 498:503] = y_2d[:, 497:498] + weights * (y_2d[:, 498:499] - y_2d[:, 497:498])
    out[:, 503:] = y_2d[:, 498:]
    return out


def _interp_rows(x: np.ndarray, y_2d: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    f = si.interp1d(
        x,
        y_2d,
        kind="linear",
        axis=-1,
        fill_value=(y_2d[:, 0], y_2d[:, -1]),
        bounds_error=False,
    )
    return f(x_new)


def load_channel_data(
    folder_name: str,
    db_value,
    file_index: int,
    file_num: int,
    channel_list: Sequence[str],
    interpolate_mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load WLAN channel .mat files and linearly interpolate DC subcarriers.

    Vectorized across all samples simultaneously (bit-identical in float32 to row-wise
    scipy.interpolate.interp1d, with O(1) DC slice interpolation for 4x80).
    """
    if interpolate_mode not in ("4x80", "2x80"):
        raise ValueError(
            f"Unsupported interpolate_mode={interpolate_mode!r}. Expected '4x80' or '2x80'."
        )

    dataset_dir = resolve_dataset_dir(folder_name)
    all_noisy_channels = []
    all_perfect_channels = []

    for index in range(file_index, file_index + file_num):
        for item in channel_list:
            perfect_path = dataset_dir / item / f"perfectChannel{item}{db_value}dB_{index}.mat"
            noisy_path = dataset_dir / item / f"noisyChannel{item}{db_value}dB_{index}.mat"
            if not perfect_path.exists() or not noisy_path.exists():
                missing = perfect_path if not perfect_path.exists() else noisy_path
                raise FileNotFoundError(
                    f"Dataset file not found: {missing}\n"
                    f"Note: The repository bundles the 40dB sample file (*40dB_1.mat) under {dataset_dir}. "
                    f"For full paper training/evaluation across 0-40dB (10 files per SNR), place all .mat files "
                    f"under {dataset_dir}/<ChB|ChD>/, or pass --demo to test on the bundled 40dB_1.mat sample."
                )
            all_perfect_channels.append(np.asarray(loadmat(str(perfect_path))["perfectChannel"]))
            all_noisy_channels.append(np.asarray(loadmat(str(noisy_path))["noisyChannel"]))

    final_noisy_channel = np.vstack(all_noisy_channels)
    final_perfect_channel = np.vstack(all_perfect_channels)

    if final_perfect_channel.shape[1] != 996 or final_noisy_channel.shape[1] != 996:
        raise ValueError(
            f"Expected 996 subcarriers per raw channel sample, got "
            f"perfect={final_perfect_channel.shape}, noisy={final_noisy_channel.shape}."
        )

    p_perfect_channel = _interp_4x80(final_perfect_channel)
    if interpolate_mode == "4x80":
        p_noisy_channel = _interp_4x80(final_noisy_channel)
    else:  # '2x80'
        noisy_2x = _interp_rows(SCIDX_4X, final_noisy_channel, SCIDX_2X)
        p_noisy_channel = _interp_rows(SCIDX_2X, noisy_2x, TARGET_SCIDX_4X)

    num_samples = p_noisy_channel.shape[0]
    return (
        p_noisy_channel.reshape(num_samples, 1, 1001),
        p_perfect_channel.reshape(num_samples, 1, 1001),
    )


def get_evm_func_for_mid(
    indices: np.ndarray,
    prediction: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    report_mode: str = "snr",
    verbose: bool = True,
) -> float:
    """
    Compute pre-/post-denoising EVM & SNR across paired real/imaginary channel realizations.

    Vectorized NumPy implementation producing exact float64 equivalence to the original loop.
    Returns post-denoising SNR improvement (eevm - eevm0, in dB).
    """
    loss = x[:, indices, :] - y[:, indices, :]
    pred_err = prediction[:, indices, :] - loss
    y_sel = y[:, indices, :]

    mse0 = np.sum(loss[0::2] ** 2, axis=(1, 2)) + np.sum(loss[1::2] ** 2, axis=(1, 2))
    mse = np.sum(pred_err[0::2] ** 2, axis=(1, 2)) + np.sum(pred_err[1::2] ** 2, axis=(1, 2))
    power = np.sum(y_sel[0::2] ** 2, axis=(1, 2)) + np.sum(y_sel[1::2] ** 2, axis=(1, 2))

    evm0 = mse0 / power
    evm = mse / power

    snr0 = -np.mean(10.0 * np.log10(evm0))
    snr_post = -np.mean(10.0 * np.log10(evm))

    if verbose:
        if report_mode == "evm":
            lin_evm0 = 10.0 * np.log10(np.mean(evm0))
            lin_evm = 10.0 * np.log10(np.mean(evm))
            print("(Linear) Original EVM: %.10f" % lin_evm0)
            print("(Linear) Post-EVM:     %.10f" % lin_evm)
            print("(Non-linear) Original EVM: %.10f" % (-snr0))
            print("(Non-linear) Post-EVM:     %.10f" % (-snr_post))
        else:
            print("Original SNR: %.10f dB" % snr0)
            print("Post-SNR:     %.10f dB" % snr_post)

    return float(snr_post - snr0)


def wiener_filter_rows(signals_2d: np.ndarray, mysize: int) -> np.ndarray:
    """
    Vectorized row-wise 1D Wiener filter matching `scipy.signal.wiener(row, mysize=mysize)`
    applied independently along axis=1.
    """
    if mysize <= 0:
        return signals_2d.copy()
    kernel = np.ones(mysize, dtype=signals_2d.dtype)
    local_mean = correlate1d(signals_2d, kernel, axis=1, mode="constant", cval=0.0) / mysize
    local_var = (
        correlate1d(signals_2d ** 2, kernel, axis=1, mode="constant", cval=0.0) / mysize
        - local_mean ** 2
    )
    noise = np.mean(local_var, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = (signals_2d - local_mean) * (1.0 - noise / local_var) + local_mean
    return np.where(local_var < noise, local_mean, res)


def setup_logger(name: str, log_file, level: int = logging.INFO) -> logging.Logger:
    """Configure a non-leaking logger with dedicated file and console handlers."""
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_path = str(log_path.resolve())

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    has_target_file = False
    has_stream = False
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            if getattr(handler, "baseFilename", None) == resolved_path:
                has_target_file = True
            else:
                logger.removeHandler(handler)
                handler.close()
        elif isinstance(handler, logging.StreamHandler):
            has_stream = True

    if not has_target_file:
        file_handler = logging.FileHandler(resolved_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    if not has_stream:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    return logger
