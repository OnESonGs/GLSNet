import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

MODULE_DIR = Path(__file__).resolve().parent
SIM_DIR = MODULE_DIR.parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from common import (  # noqa: E402
    CustomDataset,
    MID_INDICES,
    get_evm_func_for_mid as _shared_get_evm,
    load_channel_data,
    my_loss,
    set_seed,
    setup_logger,
    slice_with_margin,
)


class DNCNN(nn.Module):
    """
    20-layer 1D DnCNN baseline denoiser.
    Input:  (B, 1, L) noisy channel signal
    Output: (B, 1, L) predicted channel noise
    """

    def __init__(self):
        super(DNCNN, self).__init__()
        self.name = "DNCNN"
        ch = 96
        # Preserve exact attribute names (c1, a1, c2, b2, a2, ..., c20) and init order for state_dict compatibility
        self.c1 = nn.Conv1d(in_channels=1, out_channels=ch, kernel_size=3, padding=1)
        self.a1 = nn.ReLU(inplace=True)
        for idx in range(2, 20):
            setattr(self, f"c{idx}", nn.Conv1d(in_channels=ch, out_channels=ch, kernel_size=3, padding=1))
            setattr(self, f"b{idx}", nn.BatchNorm1d(num_features=ch))
            setattr(self, f"a{idx}", nn.ReLU(inplace=True))
        self.c20 = nn.Conv1d(in_channels=ch, out_channels=1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.a1(self.c1(x))
        for idx in range(2, 20):
            c = getattr(self, f"c{idx}")
            b = getattr(self, f"b{idx}")
            a = getattr(self, f"a{idx}")
            x = a(b(c(x)))
        return self.c20(x)


def get_evm_func_for_mid(indices, prediction, x, y):
    return _shared_get_evm(indices, prediction, x, y, report_mode="evm")


def train_dncnn(
    m: int,
    margin: int,
    db_value: int,
    channel_name: str,
    train_file_num: int = 8,
    valid_file_num: int = 1,
    test_file_num: int = 1,
    epoch: int = 200,
    folder_name: str = None,
):
    """
    Train and/or evaluate 1D DnCNN.

    Args:
        m: Running mode index (0: 'train' + test evaluation, 1: 'prediction' only).
        margin: Edge subcarrier margin (paper default: 0).
        db_value: Channel SNR in dB (0, 10, 20, 30, 40).
        channel_name: WLAN standard channel model ('ChB' or 'ChD').
    """
    mode_list = ["train", "prediction"]
    mode = mode_list[m]

    seed = 777777
    set_seed(seed)

    file_num = train_file_num + valid_file_num + test_file_num
    batch_size = 64
    setting = "4x80"
    bk_ver = "DNCNN"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DNCNN()
    model_name = model.name

    log_file = MODULE_DIR / "logs" / f"{model_name}_{channel_name}_{db_value}dB_training.log"
    logger = setup_logger(f"{model_name}_{channel_name}_{db_value}", log_file)

    logger.info(f"used device is: {device}")
    model = model.to(device)

    ckpt_filename = (
        f"{bk_ver}_margin{margin}_num{file_num}_epoch{epoch}"
        f"_model{model.name}_setting{setting}_dB{db_value}_channel{channel_name}.weights.pth"
    )
    # Match PLOT/ directory structure: checkpoint/<channel_name>/<filename>
    checkpoint_save_path = MODULE_DIR / "checkpoint" / channel_name / ckpt_filename
    legacy_checkpoint_path = MODULE_DIR / "checkpoint" / ckpt_filename
    checkpoint_save_path.parent.mkdir(parents=True, exist_ok=True)

    if mode == "train":
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        best_valid_loss = float("inf")

        x1, y1 = load_channel_data(folder_name, db_value, 1, train_file_num, [channel_name], setting)
        train_dataset = CustomDataset(torch.from_numpy(x1).float(), torch.from_numpy(y1).float())
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

        if valid_file_num == 0:
            x2, y2 = load_channel_data(folder_name, db_value, 1, 1, [channel_name], setting)
        else:
            x2, y2 = load_channel_data(
                folder_name, db_value, 1 + train_file_num, valid_file_num, [channel_name], setting
            )
        valid_dataset = CustomDataset(torch.from_numpy(x2).float(), torch.from_numpy(y2).float())
        valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        for loop in range(epoch):
            model.train()
            train_loss_item = 0.0
            start_time = time.time()

            for inputs, labels in train_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                outputs = model(inputs)
                labels = slice_with_margin(labels, margin)
                outputs = slice_with_margin(outputs, margin)

                loss = my_loss(outputs, labels)
                loss.backward()
                optimizer.step()
                train_loss_item += loss.item()

            epoch_loss = train_loss_item / len(train_loader)
            logger.info(
                f"EPOCH: {loop}/{epoch}-Train Loss: {epoch_loss:.4f}   "
                f"used time/epoch: {time.time() - start_time:.2f}s"
            )

            start_time = time.time()
            model.eval()
            valid_loss = 0.0
            with torch.no_grad():
                for inputs, labels in valid_loader:
                    inputs = inputs.to(device)
                    labels = labels.to(device)

                    outputs = model(inputs)
                    labels = slice_with_margin(labels, margin)
                    outputs = slice_with_margin(outputs, margin)

                    loss = my_loss(outputs, labels)
                    valid_loss += loss.item()

            valid_loss /= len(valid_loader)
            logger.info(
                f"EPOCH: {loop}/{epoch}-Valid Loss: {valid_loss:.4f}   "
                f"used time/epoch: {time.time() - start_time:.2f}s"
            )

            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                torch.save(model.state_dict(), checkpoint_save_path)
                logger.info(f"Best model saved with validation loss: {best_valid_loss:.4f}")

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

    test_dataset = CustomDataset(
        torch.from_numpy(x).float().to(device),
        torch.from_numpy(y).float().to(device),
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    load_path = (
        checkpoint_save_path
        if checkpoint_save_path.exists() or not legacy_checkpoint_path.exists()
        else legacy_checkpoint_path
    )
    logger.info(f"Loading best model from {load_path}")
    model.load_state_dict(torch.load(load_path, weights_only=True, map_location=device))

    model.eval()
    all_p = []
    with torch.no_grad():
        for inputs, _ in test_loader:
            batch_p = model(inputs)
            all_p.append(batch_p.cpu().detach())

    p = torch.cat(all_p, dim=0)
    data_len = x.shape[0]

    x_test = x.reshape(data_len, 1001, 1)
    y_test = y.reshape(data_len, 1001, 1)
    p_test = p.numpy().reshape(data_len, 1001, 1)

    logger.info("MID BAND:")
    if margin < 0:
        return get_evm_func_for_mid(MID_INDICES[-margin:margin], p_test, x_test, y_test)
    if margin > 0:
        return get_evm_func_for_mid(MID_INDICES[margin:-margin], p_test, x_test, y_test)
    return get_evm_func_for_mid(MID_INDICES[:], p_test, x_test, y_test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or evaluate 1D DnCNN.")
    parser.add_argument("--mode", type=int, default=0, choices=[0, 1], help="0: train, 1: prediction")
    parser.add_argument("--margin", type=int, default=0, help="Edge subcarrier margin (paper default: 0)")
    parser.add_argument("--channels", nargs="+", default=["ChB", "ChD"], help="Channel models")
    parser.add_argument("--snrs", nargs="+", type=int, default=[40, 30, 20, 10, 0], help="SNR values in dB")
    parser.add_argument("--epochs", type=int, default=200, help="Training epochs (paper default: 200)")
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
                train_dncnn(
                    args.mode,
                    args.margin,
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
                train_dncnn(
                    args.mode,
                    args.margin,
                    snr_db,
                    ch_name,
                    epoch=args.epochs,
                    folder_name=args.data_dir,
                )
