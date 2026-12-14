# Changelog

All notable changes to the **GLSNet (Ghost-LSNet for WLANs)** project are documented in this file.

---

## [1.1.0] - 2026-12-13

### Paper Reproducibility & Bit-Exact Guarantee
- **Zero Numerical Drift**: All refactorings and vectorizations were verified bit-for-bit against the published paper's implementation under `seed = 777777`:
  - Identical `state_dict` parameter/buffer keys, initial weights (`max_diff = 0.0`), forward outputs (`max_diff = 0.0`), backward gradients, and `Adam` optimizer weight updates (`max_diff = 0.0`) across `LSGhostNet_1D`, `LSNet_1D`, `DNCNN`, and `Baseline_MLP`.
  - Identical `thop` complexity profiles (`LSGhostNet-1D`: `1.922945 GFLOPs / 0.237 M`, `LSNet-1D`: `4.049378 GFLOPs / 0.502 M`, `DNCNN`: `4.045257 GFLOPs / 0.504 M`).
  - Existing trained `.weights.pth` checkpoints remain 100% load-compatible.

### Added
- **Shared Core Module (`Ghost_LSNET_Simulation/common.py`)**: Consolidated 1D operators (`SkaFunction`, `SKA1d`, `Conv1d_BN`, `Attention1d`, `Residual`, `Baseline_MLP`), data loading (`load_channel_data`), EVM/SNR metrics (`get_evm_func_for_mid`), vectorized 1D Wiener filtering (`wiener_filter_rows`), seed control, and non-leaking logging (`setup_logger`).
- **CLI & Single-File Demo Mode (`--demo`)**: Added `argparse` options (`--mode`, `--channels`, `--snrs`, `--epochs`, `--data-dir`, `--demo`) across all training and plotting scripts so users can run out-of-the-box verification on the bundled `40dB_1.mat` dataset while keeping full-dataset paper settings (`8/1/1` split, `0–40 dB`) as the default.
- **Repository Hygiene**: Added root `.gitignore`, `CHANGELOG.md`, and expanded `README.md` with architecture overview, complexity comparison table, directory structure, and reproduction workflows.

### Fixed
- **Missing Checkpoint Directory Creation**: Automatically create `checkpoint/<channel_name>/` parent directories before `torch.save` in `Ghost_LSNet.py`, `MLP.py`, `LSNet.py`, and `DNCNN.py`.
- **`LSNet.py` Dataset Split & Evaluation Reshape Crash**: Restored the paper's `train=8, valid=1, test=1` (`num10`) default split in `LSNet.py` to match `PLOT/` checkpoint naming, and fixed `data_len = x.shape[0]` so single-file evaluation (`test_file_num = 0`) no longer fails with `ValueError: cannot reshape array of size 8008000 into shape (0, 1001, 1)`.
- **`DNCNN.py` Checkpoint Path Alignment & Device Mapping**: Aligned `DNCNN.py` checkpoint path to `checkpoint/<channel_name>/DNCNN_...` to match `PLOT/plot_MSE.py` and `PLOT/plot_subcarriers_SNR.py` (with backward-compatible fallback to legacy flat `checkpoint/DNCNN_...`), and added `map_location=device` when loading weights.
- **Working-Directory Independence in `PLOT/`**: Resolved contradictory relative paths (`../dataset` vs. `./<MODEL>/checkpoint`) and `sys.path` imports in `PLOT/plot_MSE.py`, `PLOT/plot_subcarriers_SNR.py`, and `PLOT/utils.py` by anchoring paths to `Path(__file__).resolve()`.
- **Scope, Edge-Case & Operator Fusion Fixes**:
  - Fixed missing local `device` definition inside `GLSNET_EVALUATE` (`PLOT/plot_subcarriers_SNR.py`) and added `prediction` mode evaluation to `GHOST_LSNET/MLP.py`.
  - Added guard for `optsize == 0` in `WIENER_FILTER_LOAD` (`PLOT/plot_subcarriers_SNR.py`).
  - Fixed `Conv1d_BN.fuse()` (`tuple` `stride` attribute error) and `RepVGGDW.fuse()` (`[1, 1]` 1D kernel padding).
  - Updated `Attention1d` to automatically refresh its cached eval-mode relative bias tensor `ab` on `_load_from_state_dict` and `.to(device)` transfers, and avoided creating `ab` during `model.train(True)`.
- **Logger Handler Leak & Log Overwriting**: Fixed `setup_logger` singleton collision so multi-SNR and multi-channel (`ChB` / `ChD`) training runs write to distinct log files without leaking file descriptors.
- **Dependency Installation (`requirements.txt`)**: Replaced conflicting `numpy==1.25.2` + `scipy==1.17.1` pins and non-PyPI `torch==2.4.0+cu118` local specifier with cross-platform compatible bounds and CUDA 11.8 installation instructions.
- **PyTorch 2.4+ AMP Compatibility**: Migrated deprecated `torch.cuda.amp.custom_fwd` / `custom_bwd` decorators to `torch.amp.custom_fwd(..., device_type="cuda")` with fallback support for older PyTorch releases.

### Performance
- **>100x Faster DC Subcarrier Interpolation**: Replaced 16,000-call per-file Python `interp1d` loops with direct vectorized DC slice interpolation (`_interp_4x80`) and 2D vectorized `interp1d` (`float32` bit-exact).
- **Vectorized `Attention1d` Bias Table**: Replaced `1001 × 1001` nested Python loops during model initialization with tensor broadcasting.
- **>1000x Faster Bootstrap Evaluation & Plotting**: Precomputed deterministic `eval()` neural network predictions (`max_diff = 0.0`) and vectorized row-wise 1D Wiener filtering once per test file outside the `1000`-iteration bootstrap loops in `PLOT/plot_MSE.py`, `PLOT/plot_subcarriers_SNR.py`, and `PLOT/utils.py`, and removed 40,000 inner-loop `gc.collect()` calls.

---

## [1.0.1] - 2026-01 to 2026-03
- Separated edge-subcarrier `Baseline_MLP` training script (`Ghost_LSNET_Simulation/GHOST_LSNET/MLP.py`).
- Added 1,000-iteration bootstrap evaluation with 99% Student-$t$ confidence intervals for MSE vs. SNR (`PLOT/plot_MSE.py`) and per-subcarrier SNR (`PLOT/plot_subcarriers_SNR.py`) EPS figure generation.
- Simplified `Ghost_LSNET_Simulation/requirements.txt` to core dependencies.

---

## [1.0.0] - 2025-09
- Initial open-source release of 1D `Ghost-LSNet` (`LSGhostNet-1D`), `LSNet-1D`, `DNCNN`, and adaptive 1D Wiener filter simulation code for WLAN channel denoising, with sample `40 dB` `ChB` and `ChD` datasets.
