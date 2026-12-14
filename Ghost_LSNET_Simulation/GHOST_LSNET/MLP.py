import argparse
import sys
import time
from pathlib import Path

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

MODULE_DIR = Path(__file__).resolve().parent
SIM_DIR = MODULE_DIR.parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from common import (  # noqa: E402
    Baseline_MLP,
    CustomDataset,
    get_evm_func_for_mid,
    load_channel_data,
    my_loss,
    set_seed,
    setup_logger,
)


def _select_edge_band(x: torch.Tensor, y: torch.Tensor, margin: int) -> CustomDataset:
    if margin < 0:
        return CustomDataset(x[:, :, margin * 2 :], y[:, :, margin * 2 :])
    return CustomDataset(x[:, :, : margin * 2], y[:, :, : margin * 2])


def _slice_edge_labels(labels: torch.Tensor, margin: int) -> torch.Tensor:
    if margin < 0:
        return labels[:, :, margin:]
    return labels[:, :, :margin]


def train_mlp(
    m: int,
    margin: int,
    db_value: int,
    channel_name: str,
    train_file_num: int = 8,
    valid_file_num: int = 1,
    test_file_num: int = 1,
    epoch: int = 2000,
    folder_name: str = None,
):
    """
    Train and/or evaluate the edge-band Baseline_MLP denoiser.

    Args:
        m: Running mode index (0: 'train', 1: 'prediction').
        margin: Signed edge-band width (+10 for leading 10 subcarriers, -10 for trailing 10).
        db_value: Channel SNR in dB (0, 10, 20, 30, 40).
        channel_name: WLAN standard channel model ('ChB' or 'ChD').
    """
    if margin == 0:
        raise ValueError("margin must be non-zero for edge-band Baseline_MLP (+10 or -10).")

    mode_list = ["train", "prediction"]
    mode = mode_list[m]
    seed = 777777

    file_num = train_file_num + valid_file_num + test_file_num
    batch_size = 64
    lr = 0.001
    setting = "4x80"

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Baseline_MLP()
    model_name = model.name

    log_file = (
        MODULE_DIR / "logs" / f"{model_name}_{channel_name}_{db_value}dB_margin{margin}_training.log"
    )
    logger = setup_logger(f"{model_name}_{channel_name}_{db_value}_m{margin}", log_file)

    logger.info(f"used device is: {device}")
    model = model.to(device)

    checkpoint_save_path = (
        MODULE_DIR
        / "checkpoint"
        / channel_name
        / f"num{file_num}epoch{epoch}_{model.name}_{setting}_{db_value}dB_{channel_name}_margin{margin}.weights.pth"
    )
    checkpoint_save_path.parent.mkdir(parents=True, exist_ok=True)

    if mode == "train":
        optimizer = Adam(model.parameters(), lr=lr)
        best_valid_loss = float("inf")

        x1, y1 = load_channel_data(folder_name, db_value, 1, train_file_num, [channel_name], setting)
        train_dataset = _select_edge_band(
            torch.from_numpy(x1).float(), torch.from_numpy(y1).float(), margin
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

        if valid_file_num == 0:
            x2, y2 = load_channel_data(folder_name, db_value, 1, 1, [channel_name], setting)
        else:
            x2, y2 = load_channel_data(
                folder_name, db_value, 1 + train_file_num, valid_file_num, [channel_name], setting
            )
        valid_dataset = _select_edge_band(
            torch.from_numpy(x2).float(), torch.from_numpy(y2).float(), margin
        )
        valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        for loop in range(epoch):
            model.train()
            train_loss_item = 0.0
            start_time = time.time()

            for inputs, labels in train_loader:
                inputs = inputs.to(device)
                labels = _slice_edge_labels(labels.to(device), margin)

                optimizer.zero_grad()
                outputs = model(inputs)

                loss = my_loss(outputs, labels)
                loss.backward()
                optimizer.step()
                train_loss_item += loss.item()

            epoch_loss = train_loss_item / len(train_loader)
            logger.info(
                f"EPOCH: {loop}/{epoch}-Train Loss: {epoch_loss:.6f}   "
                f"used time/epoch: {time.time() - start_time:.2f}s"
            )

            start_time = time.time()
            model.eval()
            valid_loss = 0.0
            with torch.no_grad():
                for inputs, labels in valid_loader:
                    inputs = inputs.to(device)
                    labels = _slice_edge_labels(labels.to(device), margin)

                    outputs = model(inputs)
                    loss = my_loss(outputs, labels)
                    valid_loss += loss.item()

            valid_loss /= len(valid_loader)
            logger.info(
                f"EPOCH: {loop}/{epoch}-Valid Loss: {valid_loss:.6f}   "
                f"used time/epoch: {time.time() - start_time:.2f}s"
            )

            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                torch.save(model.state_dict(), checkpoint_save_path)
                logger.info(f"Best model saved with validation loss: {best_valid_loss:.6f}")

    if mode == "prediction":
        if valid_file_num == 0 or test_file_num == 0:
            x, y = load_channel_data(folder_name, db_value, 1, 1, [channel_name], setting)
        else:
            x, y = load_channel_data(
                folder_name,
                db_value,
                1 + train_file_num + valid_file_num,
                test_file_num,
                [channel_name],
                setting,
            )
        test_dataset = _select_edge_band(
            torch.from_numpy(x).float().to(device),
            torch.from_numpy(y).float().to(device),
            margin,
        )
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        logger.info(f"Loading best model from {checkpoint_save_path}")
        model.load_state_dict(torch.load(checkpoint_save_path, weights_only=True, map_location=device))
        model.eval()

        test_loss = 0.0
        with torch.no_grad():
            for inputs, labels in test_loader:
                labels = _slice_edge_labels(labels, margin)
                outputs = model(inputs)
                test_loss += my_loss(outputs, labels).item()
        test_loss /= len(test_loader)
        logger.info(f"Edge-band Test Loss (margin={margin}): {test_loss:.6f}")
        return test_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or evaluate edge-band Baseline_MLP.")
    parser.add_argument("--mode", type=int, default=0, choices=[0, 1], help="0: train, 1: prediction")
    parser.add_argument("--margins", nargs="+", type=int, default=[10, -10], help="Edge band margins")
    parser.add_argument("--channels", nargs="+", default=["ChB", "ChD"], help="Channel models")
    parser.add_argument("--snrs", nargs="+", type=int, default=[40, 30, 20, 10, 0], help="SNR values in dB")
    parser.add_argument("--epochs", type=int, default=2000, help="Training epochs (paper default: 2000)")
    parser.add_argument("--data-dir", type=str, default=None, help="Parent folder containing dataset/")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run single-file quick verification using the bundled 40dB_1.mat dataset",
    )
    args = parser.parse_args()

    if args.demo:
        snrs = [40] if args.snrs == [40, 30, 20, 10, 0] else args.snrs
        for ch_name in args.channels:
            for snr_db in snrs:
                for mg in args.margins:
                    train_mlp(
                        args.mode,
                        mg,
                        snr_db,
                        ch_name,
                        train_file_num=1,
                        valid_file_num=0,
                        test_file_num=0,
                        epoch=args.epochs,
                        folder_name=args.data_dir,
                    )
    else:
        for ch_name in args.channels:
            for snr_db in args.snrs:
                for mg in args.margins:
                    train_mlp(
                        args.mode,
                        mg,
                        snr_db,
                        ch_name,
                        epoch=args.epochs,
                        folder_name=args.data_dir,
                    )