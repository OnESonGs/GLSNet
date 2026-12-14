import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import medfilt
import torch
from tqdm import tqdm

PLOT_DIR = Path(__file__).resolve().parent
SIM_DIR = PLOT_DIR.parent
for _p in (str(SIM_DIR), str(PLOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import (  # noqa: E402
    Baseline_MLP,
    MID_INDICES,
    get_evm_func_for_mid,
    load_channel_data,
    wiener_filter_rows,
)
from DNCNN.DNCNN import DNCNN  # noqa: E402
from GHOST_LSNET.Ghost_LSNet import LSGhostNet_1D  # noqa: E402
from LSNET.LSNet import LSNet_1D  # noqa: E402
from plot_MSE import _predict_full_dataset, _resolve_checkpoint  # noqa: E402
from utils import calculate_mse, mean_confidence_interval  # noqa: E402


def _compute_smoothed_subcarrier_snr(signal_2d: np.ndarray, ref_2d: np.ndarray) -> np.ndarray:
    """Vectorized per-subcarrier SNR (dB) with 55-tap median smoothing on mid-band [10:-10]."""
    signal_power = np.mean(np.abs(signal_2d) ** 2, axis=0)
    noise_power = np.mean(np.abs(signal_2d - ref_2d) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr_per_subcarrier = 10.0 * np.log10(signal_power / np.maximum(noise_power, 1e-30))
    filtered_mid = medfilt(snr_per_subcarrier[10:-10], kernel_size=55)
    return np.concatenate((snr_per_subcarrier[:10], filtered_mid, snr_per_subcarrier[-10:]))


def _bootstrap_subcarrier_snr(
    x_np: np.ndarray,
    y_np: np.ndarray,
    p_np: np.ndarray,
    loop: int,
) -> list:
    n_total = x_np.shape[0]
    sample_size = min(1000, n_total)

    x_test = x_np.reshape(n_total, 1001, 1)
    y_test = y_np.reshape(n_total, 1001, 1)
    p_test = p_np.reshape(n_total, 1001, 1)
    get_evm_func_for_mid(MID_INDICES[:], p_test, x_test, y_test)

    denoised_all = x_np.reshape(n_total, 1001) - p_np.reshape(n_total, 1001)
    perfect_all = y_np.reshape(n_total, 1001)

    snr_list = []
    for _ in range(loop):
        boot_idx = np.random.choice(n_total, size=sample_size, replace=True)
        snr_list.append(
            _compute_smoothed_subcarrier_snr(denoised_all[boot_idx], perfect_all[boot_idx])
        )
    return snr_list


def WIENER_FILTER_LOAD(dbvalue, channel_name: str, X: np.ndarray, Y: np.ndarray, loop: int):
    """
    Bootstrap per-subcarrier SNR evaluation for adaptive-window 1D Wiener filtering.

    Note on paper result fidelity:
    In the published paper's original plotting code, after selecting `optsize` against
    `tperfectChannel`, `y` was assigned the Wiener-filtered signal and `x` was assigned
    `tnoisyChannel`, computing `10 * log10(E[|x|^2] / E[|x - wiener(x)|^2])`. That exact
    calculation is preserved here so regenerated figures match the published paper.
    """
    n_total = X.shape[0]
    sample_size = min(1000, n_total)
    num_signals = X.shape[-1]

    tperfect_all = Y.reshape(n_total, num_signals)
    tnoisy_all = X.reshape(n_total, num_signals)

    orig_row_mse = np.mean((tperfect_all - tnoisy_all) ** 2, axis=1)
    wiener_cache = {}
    size_row_mse = {}
    for size in range(3, 20):
        filtered_all = wiener_filter_rows(tnoisy_all, mysize=size)
        wiener_cache[size] = filtered_all
        size_row_mse[size] = np.mean((tperfect_all - filtered_all) ** 2, axis=1)

    snr_list = []
    for _ in range(loop):
        boot_idx = np.random.choice(n_total, size=sample_size, replace=True)
        mmse_opt = float(np.mean(orig_row_mse[boot_idx]))
        optsize = 0

        for size in range(3, 20):
            mmse = float(np.mean(size_row_mse[size][boot_idx]))
            if mmse < mmse_opt:
                mmse_opt = mmse
                optsize = size

        noisy_sub = tnoisy_all[boot_idx]
        filtered_sub = wiener_cache[optsize][boot_idx] if optsize > 0 else noisy_sub
        snr_list.append(_compute_smoothed_subcarrier_snr(noisy_sub, filtered_sub))

    return snr_list


def GLSNET_EVALUATE(
    db_value: int,
    model_name: str,
    channel_name: str,
    DLNET: torch.nn.Module,
    X: np.ndarray,
    Y: np.ndarray,
    loop: int,
    num_files: int = 10,
    epochs: int = 200,
    mlp_epochs: int = 2000,
):
    device = next(DLNET.parameters()).device
    ckpt_main = _resolve_checkpoint(
        model_name,
        channel_name,
        f"{model_name}_margin10_num{num_files}_epoch{epochs}_model{DLNET.name}_setting4x80_dB{db_value}_channel{channel_name}.weights.pth",
    )
    DLNET.load_state_dict(torch.load(ckpt_main, weights_only=True, map_location=device))
    DLNET.eval()

    ckpt_mlp_pos = _resolve_checkpoint(
        model_name,
        channel_name,
        f"num{num_files}epoch{mlp_epochs}_Baseline_MLP_4x80_{db_value}dB_{channel_name}_margin10.weights.pth",
    )
    ckpt_mlp_neg = _resolve_checkpoint(
        model_name,
        channel_name,
        f"num{num_files}epoch{mlp_epochs}_Baseline_MLP_4x80_{db_value}dB_{channel_name}_margin-10.weights.pth",
    )
    mlp1 = Baseline_MLP().to(device)
    mlp2 = Baseline_MLP().to(device)
    mlp1.load_state_dict(torch.load(ckpt_mlp_pos, weights_only=True, map_location=device))
    mlp2.load_state_dict(torch.load(ckpt_mlp_neg, weights_only=True, map_location=device))
    mlp1.eval()
    mlp2.eval()

    def _combined_forward(inputs: torch.Tensor) -> torch.Tensor:
        out_left = mlp1(inputs[:, :, :20])
        out_mid = DLNET(inputs)[:, :, 10:-10]
        out_right = mlp2(inputs[:, :, -20:])
        return torch.cat((out_left, out_mid, out_right), dim=2)

    p_all = _predict_full_dataset(X, Y, device, _combined_forward)
    return _bootstrap_subcarrier_snr(X, Y, p_all, loop)


def DNCNN_EVALUATE(
    db_value: int,
    model_name: str,
    channel_name: str,
    DLNET: torch.nn.Module,
    X: np.ndarray,
    Y: np.ndarray,
    loop: int,
    num_files: int = 10,
    epochs: int = 200,
):
    device = next(DLNET.parameters()).device
    ckpt_path = _resolve_checkpoint(
        model_name,
        channel_name,
        f"{model_name}_margin0_num{num_files}_epoch{epochs}_model{model_name}_setting4x80_dB{db_value}_channel{channel_name}.weights.pth",
    )
    DLNET.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location=device))
    DLNET.eval()

    p_all = _predict_full_dataset(X, Y, device, DLNET)
    return _bootstrap_subcarrier_snr(X, Y, p_all, loop)


def LSNET_EVALUATE(
    db_value: int,
    model_name: str,
    channel_name: str,
    DLNET: torch.nn.Module,
    X: np.ndarray,
    Y: np.ndarray,
    loop: int,
    num_files: int = 10,
    epochs: int = 200,
):
    device = next(DLNET.parameters()).device
    ckpt_path = _resolve_checkpoint(
        model_name,
        channel_name,
        f"{model_name}_margin0_num{num_files}_epoch{epochs}_model{DLNET.name}_setting4x80_dB{db_value}_channel{channel_name}.weights.pth",
    )
    DLNET.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location=device))
    DLNET.eval()

    p_all = _predict_full_dataset(X, Y, device, DLNET)
    return _bootstrap_subcarrier_snr(X, Y, p_all, loop)


def plot_func(
    ans_list: np.ndarray,
    model_list,
    channel_name: str,
    db_value: int,
    output_dir: Path = None,
):
    main_int_colors = [
        (150, 16, 69),
        (249, 183, 109),
        (136, 127, 216),
        (73, 101, 175),
        (128, 203, 164),
    ]
    main_colors = [(r / 255, g / 255, b / 255) for r, g, b in main_int_colors]
    line_styles = ["-", "--", "-.", ":"]

    plt.figure(figsize=(12, 7), dpi=300)
    ax = plt.gca()
    ax.set_axisbelow(True)

    x_axis = np.arange(0, 1001)
    for idx, (snr_data, model_name) in enumerate(zip(ans_list, model_list)):
        snr_mean = snr_data[:, 0]
        snr_low = snr_data[:, 1]
        snr_high = snr_data[:, 2]

        main_color = main_colors[idx % len(main_colors)]
        line_style = line_styles[idx % len(line_styles)]

        ax.plot(x_axis, snr_high, linestyle=line_style, color=main_color, linewidth=3.0)
        ax.plot(x_axis, snr_low, linestyle=line_style, color=main_color, linewidth=3.0)
        ax.plot(
            x_axis,
            snr_mean,
            linestyle=line_style,
            color=main_color,
            label=f"{model_name} (Mean ± 99% CI)",
            linewidth=1.0,
        )

    ax.set_xlabel("Sub-carrier Index", fontsize=18, fontweight="bold")
    ax.set_ylabel(f"The SNR of Sub-carriers (dB) in {channel_name}", fontsize=18, fontweight="bold")
    ax.set_xticks(np.arange(0, 1001, 100))
    ax.tick_params(axis="both", which="major", labelsize=18)
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, color="#E0E0E0")
    leg = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.4),
        fontsize=18,
        framealpha=1,
        edgecolor="black",
    )
    plt.setp(leg.get_lines(), linewidth=3.0)
    plt.tight_layout()

    out_dir = PLOT_DIR if output_dir is None else Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"{channel_name}_SNR_per_subcarriers_{db_value}dB.eps"
    plt.savefig(
        save_path,
        format="eps",
        dpi=300,
        bbox_inches="tight",
        backend="ps",
        pad_inches=0.1,
    )
    plt.close()
    return save_path


def get_snr(
    channel_name: str,
    loop: int,
    device: torch.device,
    snr_list=None,
    test_file_index: int = 10,
    num_files: int = 10,
    epochs: int = 200,
    mlp_epochs: int = 2000,
    folder_name: str = None,
    output_dir: Path = None,
):
    snrs = [40, 30, 20, 10, 0] if snr_list is None else list(snr_list)
    model_list = ["GHOST_LSNET", "LSNET", "DNCNN", "WIENER FILTER"]

    glsnet = LSGhostNet_1D().to(device)
    lsnet = LSNet_1D().to(device)
    dncnn = DNCNN().to(device)

    saved_paths = []
    for snr in tqdm(snrs, desc=f"Evaluating Subcarrier SNR ({channel_name})", unit="SNR"):
        x, y = load_channel_data(folder_name, snr, test_file_index, 1, [channel_name], "4x80")

        ans1 = np.array(
            GLSNET_EVALUATE(
                snr,
                "GHOST_LSNET",
                channel_name,
                glsnet,
                x,
                y,
                loop,
                num_files=num_files,
                epochs=epochs,
                mlp_epochs=mlp_epochs,
            )
        )
        ans2 = np.array(
            LSNET_EVALUATE(
                snr, "LSNET", channel_name, lsnet, x, y, loop, num_files=num_files, epochs=epochs
            )
        )
        ans3 = np.array(
            DNCNN_EVALUATE(
                snr, "DNCNN", channel_name, dncnn, x, y, loop, num_files=num_files, epochs=epochs
            )
        )
        ans4 = np.array(WIENER_FILTER_LOAD(snr, channel_name, x, y, loop))

        arr1 = [mean_confidence_interval(ans1[:, idx]) for idx in range(1001)]
        arr2 = [mean_confidence_interval(ans2[:, idx]) for idx in range(1001)]
        arr3 = [mean_confidence_interval(ans3[:, idx]) for idx in range(1001)]
        arr4 = [mean_confidence_interval(ans4[:, idx]) for idx in range(1001)]

        ans_list = np.array([arr1, arr2, arr3, arr4])
        saved_paths.append(
            plot_func(ans_list, model_list, channel_name, snr, output_dir=output_dir)
        )
    return saved_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot per-subcarrier SNR with 99% bootstrap confidence intervals.")
    parser.add_argument("--channels", nargs="+", default=["ChB", "ChD"], help="Channel models")
    parser.add_argument("--snrs", nargs="+", type=int, default=[40, 30, 20, 10, 0], help="SNR values in dB")
    parser.add_argument("--loop", type=int, default=1000, help="Bootstrap iterations (paper default: 1000)")
    parser.add_argument("--data-dir", type=str, default=None, help="Parent folder containing dataset/")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for EPS plots")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Evaluate single-file demo checkpoints trained on the bundled 40dB_1.mat dataset",
    )
    parser.add_argument("--epochs", type=int, default=200, help="DL model epoch tag in checkpoint filename")
    parser.add_argument("--mlp-epochs", type=int, default=2000, help="MLP epoch tag in checkpoint filename")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.demo:
        demo_snrs = [40] if args.snrs == [40, 30, 20, 10, 0] else args.snrs
        for ch_name in args.channels:
            get_snr(
                channel_name=ch_name,
                loop=args.loop,
                device=device,
                snr_list=demo_snrs,
                test_file_index=1,
                num_files=1,
                epochs=args.epochs,
                mlp_epochs=args.mlp_epochs,
                folder_name=args.data_dir,
                output_dir=args.output_dir,
            )
    else:
        for ch_name in args.channels:
            get_snr(
                channel_name=ch_name,
                loop=args.loop,
                device=device,
                snr_list=args.snrs,
                epochs=args.epochs,
                mlp_epochs=args.mlp_epochs,
                folder_name=args.data_dir,
                output_dir=args.output_dir,
            )
