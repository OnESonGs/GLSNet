import argparse
import logging
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

MODULE_DIR = Path(__file__).resolve().parent
SIM_DIR = MODULE_DIR.parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from common import (  # noqa: E402
    Attention1d,
    Conv1d_BN,
    CustomDataset,
    MID_INDICES,
    Residual,
    SKA1d,
    SkaFunction,
    get_evm_func_for_mid,
    load_channel_data,
    my_loss,
    set_seed,
    setup_logger,
    slice_with_margin,
)


class LKP1d(nn.Module):
    def __init__(self, dim: int, lks: int, sks: int, groups: int):
        super().__init__()
        self.cv1 = Conv1d_BN(dim, dim // 2)  # (B, dim/2, L)
        self.act = nn.ReLU()
        self.cv2 = Conv1d_BN(dim // 2, dim // 2, ks=lks, pad=(lks - 1) // 2, groups=dim // 2)
        self.cv3 = Conv1d_BN(dim // 2, dim // 2)

        self.residual = nn.Conv1d(dim // 2, dim // 2, kernel_size=1)

        self.cv4 = nn.Conv1d(dim // 2, sks * dim // groups, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=dim // groups, num_channels=sks * dim // groups)

        self.sks = sks
        self.groups = groups
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.cv1(x)
        x = self.act(self.cv3(self.cv2(self.act(residual))))
        x = x + self.residual(residual)

        w = self.norm(self.cv4(x))
        b, _, length = w.size()
        return w.view(b, self.dim // self.groups, self.sks, length)


class LSConv(nn.Module):
    def __init__(self, dim: int, ks: int):
        super(LSConv, self).__init__()
        # Note: Keep attribute instantiation order identical to published paper checkpoint/seed
        self.ska_cheap = SKA1d(dim)
        self.lkp_cheap = LKP1d(dim, lks=ks, sks=2 * (ks // 4) + 1, groups=8)

        self.ska_primary = SKA1d(dim)
        self.lkp_primary = LKP1d(dim, lks=7, sks=3, groups=8)
        self.bn = nn.BatchNorm1d(dim * 2)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.ska_primary(x, self.lkp_primary(x))
        x2 = self.ska_cheap(x1, self.lkp_cheap(x1))
        out = torch.cat([x1, x2], dim=1)
        return self.act(self.bn(out))


class LSGhostNet_1D(nn.Module):
    def __init__(self, input_length: int = 1001, ch: int = 64):
        super().__init__()
        self.name = "LSGhostNet-1D"

        self.stem = nn.Sequential(
            nn.Conv1d(1, ch, kernel_size=9, padding=(9 - 1) // 2),
            nn.BatchNorm1d(ch),
            nn.ReLU(inplace=True),
        )

        self.feaupsample1 = LSConv(ch, 5)  # ch -> 2*ch

        self.ffn3 = Residual(
            Attention1d(
                dim=ch * 2,
                key_dim=ch // 2,
                num_heads=8,
                attn_ratio=2,
                resolution=input_length,
            )
        )

        self.head = nn.Sequential(
            nn.Conv1d(2 * ch, ch, 3, padding=1),
            nn.BatchNorm1d(ch),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(ch, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.stem(x)  # [B, 64, L]
        x2 = self.feaupsample1(x1)  # [B, 128, L]
        y = self.ffn3(x2)
        return self.head(y)  # [B, 1, L]


def train_glsnet(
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
    Train and/or evaluate LSGhostNet-1D.

    Args:
        m: Running mode index (0: 'train' + test evaluation, 1: 'prediction' only).
        margin: Number of edge subcarriers handled separately by Baseline_MLP (paper default: 10).
        db_value: Channel SNR in dB (0, 10, 20, 30, 40).
        channel_name: WLAN standard channel model ('ChB' or 'ChD').
    """
    mode_list = ["train", "prediction"]
    mode = mode_list[m]
    channel_num = 64
    seed = 777777

    file_num = train_file_num + valid_file_num + test_file_num
    batch_size = 64
    lr = 0.001
    setting = "4x80"
    bk_ver = "GHOST_LSNET"

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LSGhostNet_1D(ch=channel_num)
    model_name = model.name

    log_file = MODULE_DIR / "logs" / f"{model_name}_{channel_name}_{db_value}dB_training.log"
    logger = setup_logger(f"{model_name}_{channel_name}_{db_value}", log_file)

    logger.info(f"used device is: {device}")
    model = model.to(device)

    checkpoint_save_path = (
        MODULE_DIR
        / "checkpoint"
        / channel_name
        / (
            f"{bk_ver}_margin{margin}_num{file_num}_epoch{epoch}"
            f"_model{model.name}_setting{setting}_dB{db_value}_channel{channel_name}.weights.pth"
        )
    )
    checkpoint_save_path.parent.mkdir(parents=True, exist_ok=True)

    if mode == "train":
        optimizer = Adam(model.parameters(), lr=lr)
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
                f"EPOCH: {loop}/{epoch}-Train Loss: {epoch_loss:.6f}   "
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
                f"EPOCH: {loop}/{epoch}-Valid Loss: {valid_loss:.6f}   "
                f"used time/epoch: {time.time() - start_time:.2f}s"
            )

            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                torch.save(model.state_dict(), checkpoint_save_path)
                logger.info(f"Best model saved with validation loss: {best_valid_loss:.6f}")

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

    logger.info(f"Loading best model from {checkpoint_save_path}")
    model.load_state_dict(torch.load(checkpoint_save_path, weights_only=True, map_location=device))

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
    parser = argparse.ArgumentParser(description="Train or evaluate Ghost-LSNet (LSGhostNet-1D).")
    parser.add_argument("--mode", type=int, default=0, choices=[0, 1], help="0: train, 1: prediction")
    parser.add_argument("--margin", type=int, default=10, help="Edge subcarrier margin (paper default: 10)")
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
                train_glsnet(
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
                train_glsnet(
                    args.mode,
                    args.margin,
                    snr_db,
                    ch_name,
                    epoch=args.epochs,
                    folder_name=args.data_dir,
                )