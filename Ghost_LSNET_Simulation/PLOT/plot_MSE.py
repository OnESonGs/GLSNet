import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PLOT_DIR = Path(__file__).resolve().parent
SIM_DIR = PLOT_DIR.parent
for _p in (str(SIM_DIR), str(PLOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import Baseline_MLP, CustomDataset, load_channel_data  # noqa: E402
from DNCNN.DNCNN import DNCNN  # noqa: E402
from GHOST_LSNET.Ghost_LSNet import LSGhostNet_1D  # noqa: E402
from LSNET.LSNet import LSNet_1D  # noqa: E402
from utils import WIENER_FILTER_LOAD, calculate_mse, mean_confidence_interval  # noqa: E402


def _resolve_checkpoint(model_dir_name: str, channel_name: str, filename: str) -> Path:
    primary = SIM_DIR / model_dir_name / "checkpoint" / channel_name / filename
    if primary.exists():
        return primary
    legacy = SIM_DIR / model_dir_name / "checkpoint" / filename
    if legacy.exists():
        return legacy
    return primary


def _predict_full_dataset(
    x_np: np.ndarray,
    y_np: np.ndarray,
    device: torch.device,
    forward_fn,
    batch_size: int = 64,
) -> np.ndarray:
    """
    Run deterministic eval-mode inference once across all channel realizations.
    Because all eval-mode layers are sample-independent, indexing `p_all[indices]` in the
    bootstrap loop is bit-for-bit identical (max diff = 0.0) to re-running inference 1,000 times.
    """
    dataset = CustomDataset(
        torch.from_numpy(x_np).float().to(device),
        torch.from_numpy(y_np).float().to(device),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    preds = []
    with torch.no_grad():
        for inputs, _ in loader:
            preds.append(forward_fn(inputs).cpu())
    return torch.cat(preds, dim=0).numpy()


def _bootstrap_mse(
    x_np: np.ndarray,
    y_np: np.ndarray,
    p_np: np.ndarray,
    loop: int,
) -> list:
    n_total = x_np.shape[0]
    sample_size = min(1000, n_total)
    x_all = x_np.reshape(n_total, 1001, 1)
    y_all = y_np.reshape(n_total, 1001, 1)
    denoised_all = x_all - p_np.reshape(n_total, 1001, 1)

    mse_list = []
    for _ in range(loop):
        indices = np.random.choice(n_total, size=sample_size, replace=True)
        mse_list.append(calculate_mse(y_all[indices], denoised_all[indices]))
    return mse_list


def load_model_GLSNET(
    db_value: int,
    channel_name: str,
    model_name: str,
    DLNET: torch.nn.Module,
    XX: np.ndarray,
    YY: np.ndarray,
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

    p_all = _predict_full_dataset(XX, YY, device, _combined_forward)
    return _bootstrap_mse(XX, YY, p_all, loop)


def load_model_LSNET(
    db_value: int,
    channel_name: str,
    model_name: str,
    DLNET: torch.nn.Module,
    XX: np.ndarray,
    YY: np.ndarray,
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

    p_all = _predict_full_dataset(XX, YY, device, DLNET)
    return _bootstrap_mse(XX, YY, p_all, loop)


def load_model_DNCNN(
    db_value: int,
    model_name: str,
    channel_name: str,
    DLNET: torch.nn.Module,
    XX: np.ndarray,
    YY: np.ndarray,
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

    p_all = _predict_full_dataset(XX, YY, device, DLNET)
    return _bootstrap_mse(XX, YY, p_all, loop)


def plotfunc_mse(
    arr_list: np.ndarray,
    model_list,
    channel_name: str,
    snr_values=None,
    output_dir: Path = None,
):
    x_axis = np.asarray([0, 10, 20, 30, 40] if snr_values is None else snr_values)
    int_colors = [
        (150, 16, 69),
        (249, 183, 109),
        (136, 127, 216),
        (73, 101, 175),
        (128, 203, 164),
        (49, 83, 109),
        (128, 101, 109),
    ]
    main_colors = [(r / 255, g / 255, b / 255) for r, g, b in int_colors]
    marker_list = ["o", "^", "p", "s", "+", "d", "*"]

    plt.figure(figsize=(12, 7), dpi=300)
    ax = plt.gca()
    ax.set_axisbelow(True)

    for idx, (mse_data, model_name) in enumerate(zip(arr_list, model_list)):
        mse_mean = mse_data[:, 0]
        mse_low = mse_data[:, 1]
        mse_high = mse_data[:, 2]

        main_color = main_colors[idx % len(main_colors)]
        ax.plot(x_axis, mse_high, linestyle="-.", color=main_color, linewidth=2.0)
        ax.plot(x_axis, mse_low, linestyle="-.", color=main_color, linewidth=2.0)
        ax.plot(
            x_axis,
            mse_mean,
            linestyle="-",
            marker=marker_list[idx],
            markersize=12,
            label=f"{model_name} (Mean ± 99% CI)",
            color=main_color,
            linewidth=1.0,
        )

    plt.xlabel(f"SNR of Original Signal in {channel_name}", fontsize=18)
    plt.ylabel(f"MSE of Filtered Signal in {channel_name}", fontsize=18)
    plt.yscale("log")
    plt.tick_params(axis="both", which="major", labelsize=18)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.legend(loc="upper right", fontsize=18, framealpha=1, edgecolor="black")
    plt.tight_layout()

    out_dir = PLOT_DIR if output_dir is None else Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"{channel_name}_MSE.eps"
    plt.savefig(
        save_path,
        format="eps",
        dpi=300,
        bbox_inches="tight",
        backend="ps",
    )
    plt.close()
    return save_path


def get_mse(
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
    snrs = [0, 10, 20, 30, 40] if snr_list is None else list(snr_list)
    model_list = ["GHOST_LSNET", "LSNET", "DNCNN", "WIENER FILTER"]

    glsnet = LSGhostNet_1D().to(device)
    lsnet = LSNet_1D().to(device)
    dncnn = DNCNN().to(device)

    arr1, arr2, arr3, arr4 = [], [], [], []
    for snr in tqdm(snrs, desc=f"Evaluating MSE ({channel_name})", unit="SNR"):
        XX, YY = load_channel_data(folder_name, snr, test_file_index, 1, [channel_name], "4x80")

        mse1 = np.array(
            load_model_GLSNET(
                snr,
                channel_name,
                "GHOST_LSNET",
                glsnet,
                XX,
                YY,
                loop,
                num_files=num_files,
                epochs=epochs,
                mlp_epochs=mlp_epochs,
            )
        )
        arr1.append(mean_confidence_interval(mse1))

        mse2 = np.array(
            load_model_LSNET(
                snr, channel_name, "LSNET", lsnet, XX, YY, loop, num_files=num_files, epochs=epochs
            )
        )
        arr2.append(mean_confidence_interval(mse2))

        mse3 = np.array(
            load_model_DNCNN(
                snr, "DNCNN", channel_name, dncnn, XX, YY, loop, num_files=num_files, epochs=epochs
            )
        )
        arr3.append(mean_confidence_interval(mse3))

        mse4 = np.array(WIENER_FILTER_LOAD(snr, channel_name, XX, YY, loop))
        arr4.append(mean_confidence_interval(mse4))

    arr_list = np.array([arr1, arr2, arr3, arr4])
    return plotfunc_mse(arr_list, model_list, channel_name, snr_values=snrs, output_dir=output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot MSE vs. SNR with 99% bootstrap confidence intervals.")
    parser.add_argument("--channels", nargs="+", default=["ChB", "ChD"], help="Channel models")
    parser.add_argument("--snrs", nargs="+", type=int, default=[0, 10, 20, 30, 40], help="SNR values in dB")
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
        demo_snrs = [40] if args.snrs == [0, 10, 20, 30, 40] else args.snrs
        for ch_name in args.channels:
            get_mse(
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
            get_mse(
                channel_name=ch_name,
                loop=args.loop,
                device=device,
                snr_list=args.snrs,
                epochs=args.epochs,
                mlp_epochs=args.mlp_epochs,
                folder_name=args.data_dir,
                output_dir=args.output_dir,
            )
