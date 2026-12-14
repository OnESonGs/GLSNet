# Ghost-LSNet: See Large Focus Small for WLANs

PyTorch simulation and evaluation codebase for **Ghost-LSNet (GLSNet)** — a lightweight 1D *"See Large, Focus Small"* deep channel denoising framework tailored for IEEE 802.11 WLAN OFDM signals across standard multipath channels (**ChB** and **ChD**).

## ✨ IMPORTANT NOTES
The **LSNet** and **GLSNet (Ghost-LSNet)** implemented in this repository are **adjusted, simplified, and preliminary experimental 1D versions** designed for WLAN (Wireless Local Area Network) signal processing tasks.  
These implementations are NOT a complete replication of the original 2D "See Large, Focus Small" LSNet vision architecture. For the official, full implementation of LSNet, please refer to:
- Official GitHub Repository: [https://github.com/THU-MIG/lsnet](https://github.com/THU-MIG/lsnet)
- Original LSNet Paper: [https://arxiv.org/abs/2503.23135](https://arxiv.org/abs/2503.23135)  
  *LSNet: See Large, Focus Small.* CVPR 2025.  
  Ao Wang, Hui Chen, Zijia Lin, Jungong Han, and Guiguang Ding.

---

## ✨ Overview & Architecture
All deep neural network models in this repository are implemented as **1D residual noise-learning variants** operating on `1001`-subcarrier WLAN OFDM channel estimates (`996` active subcarriers linearly interpolated across the `5` DC subcarriers `-2..2`):

- **Hybrid Mid-Band + Edge-Band Denoising (`GLSNet`)**:
  - **Mid-Band (`LSGhostNet-1D`)**: Combines Ghost-style primary & cheap **1D Large-Kernel Perception (`LKP1d`)** + **1D Small-Kernel Aggregation (`SKA1d`)** (`LSConv`) with **1D Multi-Head Attention (`Attention1d`)** using learnable relative subcarrier distance biases over mid-band subcarriers `[10:-10]`, cutting FLOPs and parameters by more than **52%** compared with 1D LSNet and DnCNN.
  - **Edge-Band (`Baseline_MLP`)**: Two dedicated lightweight MLPs (`20 -> 16 -> 10`) process the leading `10` (`margin = +10`) and trailing `10` (`margin = -10`) edge subcarriers to suppress boundary padding artifacts.
  - **Loss Objective**: Trained with residual noise learning ($\hat{n} = x_{\text{noisy}} - y_{\text{perfect}}$) under mean $L_\infty$ max-subcarrier absolute error loss (`my_loss`).

### Model Complexity (`input = (8, 1, 1001)`)

| Method | Module | GFLOPs | Params (M) | Subcarrier Scope |
| :--- | :--- | :---: | :---: | :--- |
| **GLSNet (Proposed)** | `LSGhostNet-1D` + `2 × Baseline_MLP` | **1.922945** (+ `0.000008`) | **0.237** (+ `0.001`) | Mid-band `[10:-10]` + Edge `[0:10]`, `[-10:]` |
| **LSNet-1D** | `LSNet_1D` | `4.049378` | `0.502` | Full band `[0:1001]` |
| **DnCNN-1D** | `DNCNN` (20-layer) | `4.045257` | `0.504` | Full band `[0:1001]` |
| **Wiener Filter** | Adaptive 1D Wiener (`mysize ∈ [3, 19]`) | — | — | Full band `[0:1001]` |

---

## 📁 Repository Structure
```text
GLSNet/
├── README.md                         # Project documentation & reproduction guide
├── CHANGELOG.md                      # Detailed project change history & optimization log
├── .gitignore                        # Git ignore rules
└── Ghost_LSNET_Simulation/
    ├── common.py                     # Shared 1D layers (SKA1d, Attention1d, Conv1d_BN), data loader & metrics
    ├── requirements.txt              # Python dependencies
    ├── dataset/
    │   ├── ChB/                      # WLAN Channel B .mat files (*40dB_1.mat sample bundled)
    │   └── ChD/                      # WLAN Channel D .mat files (*40dB_1.mat sample bundled)
    ├── GHOST_LSNET/
    │   ├── Ghost_LSNet.py            # LSGhostNet-1D mid-band denoiser training & evaluation
    │   └── MLP.py                    # Baseline_MLP edge-band denoiser (margins +10 and -10)
    ├── LSNET/
    │   └── LSNet.py                  # 1D LSNet baseline training & evaluation
    ├── DNCNN/
    │   └── DNCNN.py                  # 20-layer 1D DnCNN baseline training & evaluation
    └── PLOT/
        ├── utils.py                  # FLOPs/Params profiler, Wiener filter & 99% CI utilities
        ├── plot_MSE.py               # MSE vs. SNR curve plotting (EPS, 1000-loop 99% CI)
        └── plot_subcarriers_SNR.py   # Per-subcarrier SNR curve plotting (EPS, 1000-loop 99% CI)
```

---

## ✨ Prerequisites & Installation
- Python 3.8 or higher
- (Optional) CUDA 11.8+ for GPU acceleration (Windows / Linux)

```bash
# (Optional) Install CUDA-enabled PyTorch first (paper experiments used PyTorch 2.4.0 + CUDA 11.8):
# pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu118

pip install -r Ghost_LSNET_Simulation/requirements.txt
```

---

## 🚀 Usage

### 1. Profile Model FLOPs & Parameters
```bash
python Ghost_LSNET_Simulation/PLOT/utils.py
```

### 2. Quick Verification on Bundled `40dB_1.mat` Sample (`--demo`)
The repository includes `ChB` and `ChD` sample files at `40 dB` (`*ChannelCh{B,D}40dB_1.mat`). You can verify training, checkpointing, evaluation, and EPS plotting out-of-the-box via `--demo`:
```bash
python Ghost_LSNET_Simulation/GHOST_LSNET/Ghost_LSNet.py --demo --channels ChB --epochs 2
python Ghost_LSNET_Simulation/GHOST_LSNET/MLP.py --demo --channels ChB --epochs 10
python Ghost_LSNET_Simulation/LSNET/LSNet.py --demo --channels ChB --epochs 2
python Ghost_LSNET_Simulation/DNCNN/DNCNN.py --demo --channels ChB --epochs 2

python Ghost_LSNET_Simulation/PLOT/plot_MSE.py --demo --channels ChB --epochs 2 --mlp-epochs 10 --loop 50
python Ghost_LSNET_Simulation/PLOT/plot_subcarriers_SNR.py --demo --channels ChB --epochs 2 --mlp-epochs 10 --loop 50
```

### 3. Full Paper Reproduction (`ChB` & `ChD`, `0–40 dB`, `10` files per SNR)
Full experiments use `10` `.mat` files per channel and SNR (`0, 10, 20, 30, 40 dB`), each containing `8000` realizations (`files 1..8` train, `file 9` validation, `file 10` test). Place all `.mat` files under `Ghost_LSNET_Simulation/dataset/<ChB|ChD>/`, then run:
```bash
# Train all models with exact paper hyperparameters & random seed (777777)
python Ghost_LSNET_Simulation/GHOST_LSNET/Ghost_LSNet.py
python Ghost_LSNET_Simulation/GHOST_LSNET/MLP.py
python Ghost_LSNET_Simulation/LSNET/LSNet.py
python Ghost_LSNET_Simulation/DNCNN/DNCNN.py

# Generate MSE vs. SNR and per-subcarrier SNR EPS figures (1000 bootstrap resamples, 99% CI)
python Ghost_LSNET_Simulation/PLOT/plot_MSE.py
python Ghost_LSNET_Simulation/PLOT/plot_subcarriers_SNR.py
```

---

## 📝 Project Updates & Changelog
Recent codebase optimizations (`v1.1.0`) modularized shared 1D operators into `common.py`, fixed cross-directory path/checkpoint/fusion issues, and vectorized DC interpolation and 1,000-iteration bootstrap evaluation (**>100×–1000× speedup**) while preserving **bit-exact equivalence** (`0.0` weight, output, and gradient drift; identical FLOPs/Params and full compatibility with existing `.weights.pth` checkpoints) to the published paper.

See [CHANGELOG.md](./CHANGELOG.md) for the complete project change history.
