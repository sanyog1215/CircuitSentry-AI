# Phase 0B1 — Python Environment + PyTorch GPU Foundation

**Project:** CircuitSentry AI  
**Project Root:** `<PROJECT_ROOT>`  
**Execution Date:** 2026-12-27  
**Final Readiness Classification:** **READY (PyTorch GPU Foundation Verified; Ready for Phase 0B2 Approval)**

---

## 1. Environment & Installation Summary

| Component | Verified Value |
|---|---|
| **Base Python Interpreter** | `<USER_HOME>\AppData\Local\Python\pythoncore-3.12-64\python.exe` (`3.12.10`, 64-bit) |
| **Virtual Environment Path** | `<PROJECT_ROOT>\.venv` |
| **`.venv` Python Executable** | `<PROJECT_ROOT>\.venv\Scripts\python.exe` |
| **`.venv` Python Version** | `3.12.10 (tags/v3.12.10:0cc8128, Apr  8 2025, 12:21:36) [MSC v.1943 64 bit (AMD64)]` |
| **`.venv` pip Version** | `pip 25.0.1` (`CircuitSentry_AI\.venv\Lib\site-packages\pip`) |
| **Base System Python Status** | Untouched (`py -3.12 -m pip list --format=freeze` reports `pip==25.0.1` only) |
| **PyTorch Version** | `2.16.0+cu132` |
| **CUDA Runtime Version (`torch.version.cuda`)** | `13.2` (bundled via `cuda-toolkit==13.2.2`, `nvidia-cuda-runtime==13.2.86`, `nvidia-cudnn-cu13==9.28.1.4`, cuDNN `92801`) |
| **NVIDIA Driver Version** | `592.27` (`nvidia-smi`) |
| **NVIDIA GPU Model** | `NVIDIA GeForce RTX 5060 Laptop GPU` (`8,151 MiB` total VRAM) |
| **Device Compute Capability** | `(12, 0)` (Blackwell `sm_120`) |
| **Disk Space (Drive `C:`)** | Pre-install: `332.47 GB` free / Post-install: `328.31 GB` free (~`4.16 GB` used) |
| **RAM at Pre-Check** | `23.4 GB` usable physical RAM (`5.46 GB` free at pre-installation check) |

---

## 2. Official Wheel Availability & Installation Command

### Wheel Index Verification
- Verified `https://download.pytorch.org/whl/cu132/torch/` returned `HTTP 200 OK` and provides the Windows `cp312` wheel:
  - `torch-2.16.0+cu132-cp312-cp312-win_amd64.whl`
- Note: `https://pytorch.org/get-started/locally/` selector HTML lists legacy fallback references (e.g., `cu118`), while the official PyTorch wheel index hosts `cu126`, `cu128`, `cu129`, `cu130`, `cu132`, `cu134`, and `cu135`.

### Exact Commands Executed
```powershell
# 1. Create isolated Python 3.12.10 virtual environment
"<USER_HOME>\AppData\Local\Python\pythoncore-3.12-64\python.exe" -B -m venv "<PROJECT_ROOT>\.venv"

# 2. Install approved torch==2.16.0 CUDA 13.2 Windows build only
"<PROJECT_ROOT>\.venv\Scripts\python.exe" -B -m pip install --no-cache-dir --retries 10 --timeout 120 "torch==2.16.0" --index-url https://download.pytorch.org/whl/cu132
```

### Expected & Installed Packages in `.venv`
Only `torch==2.16.0+cu132` and its required runtime/CUDA dependencies were installed (`torchvision`, `anomalib`, `timm`, `opencv-python`, `numpy`, and other ML/CV packages were **not** installed):

- `torch==2.16.0+cu132`
- `cuda-toolkit==13.2.2`, `cuda-pathfinder==1.10.0`
- `nvidia-cublas==13.4.1.3`, `nvidia-cuda-cupti==13.2.86`, `nvidia-cuda-nvrtc==13.2.86`, `nvidia-cuda-runtime==13.2.86`, `nvidia-cudnn-cu13==9.28.1.4`, `nvidia-cufft==12.2.0.57`, `nvidia-curand==10.4.2.66`, `nvidia-cusolver==12.2.0.11`, `nvidia-cusparse==12.7.10.12`, `nvidia-cusparselt-cu13==0.8.1.post1`, `nvidia-nvjitlink==13.5.79`, `nvidia-nvtx==13.2.86`
- `filelock==4.6.1`, `fsspec==2026.9.0`, `Jinja2==3.1.6`, `MarkupSafe==3.0.3`, `mpmath==1.3.0`, `networkx==3.7`, `setuptools==78.1.0`, `sympy==1.14.0`, `typing_extensions==4.16.0` (plus `pip==25.0.1`)

---

## 3. Actual GPU Verification Results

All 12 verification checks passed in `.venv` using small synthetic tensors:

| Check # | Verification Item | Result | Measured Output |
|---:|---|---|---|
| 1 | `import torch` | **PASS** | Imported cleanly |
| 2 | `torch.__version__` | **PASS** | `2.16.0+cu132` |
| 3 | `torch.version.cuda` | **PASS** | `13.2` (cuDNN `92801`) |
| 4 | `torch.cuda.is_available()` | **PASS** | `True` (`device_count = 1`) |
| 5 | Detected GPU device | **PASS** | `NVIDIA GeForce RTX 5060 Laptop GPU` |
| 6 | Device compute capability | **PASS** | `(12, 0)` |
| 7 | CUDA tensor creation | **PASS** | `torch.arange(12)` on `cuda:0`, `isfinite = True` |
| 8 | Matrix multiplication on CUDA | **PASS** | `(32, 64) @ (64, 16) -> [32, 16]` on `cuda:0`, `isfinite = True`, max abs diff vs CPU = `5.7220458984375e-06` |
| 9 | 2D convolution on CUDA | **PASS** | `nn.Conv2d(3, 8, kernel_size=3, padding=1)` on `[2, 3, 32, 32] -> [2, 8, 32, 32]` on `cuda:0`, `isfinite = True`, max abs diff vs CPU = `4.76837158203125e-07` |
| 10 | `torch.cuda.synchronize()` | **PASS** | Completed with zero errors |
| 11 | GPU memory usage reported | **PASS** | Allocated: `69,632 B` (`0.066 MiB`), Max Allocated: `33,569,280 B` (`32.01 MiB`), Reserved: `35,651,584 B` (`34.00 MiB`), Max Reserved: `35,651,584 B` (`34.00 MiB`) |
| 12 | Numerical validity (`isfinite`) | **PASS** | All CUDA outputs finite and matched CPU float32 within `1e-5` |

---

## 4. Errors & Compatibility Warnings

1. **Expected `NumPy` Absence Warning on `import torch`:**
   - `UserWarning: Failed to initialize NumPy: No module named 'numpy' (Triggered internally at C:\actions-runner\_work\pytorch\pytorch\torch\csrc\utils\tensor_numpy.cpp:82.)`
   - **Explanation:** Expected and benign in Phase 0B1 because `numpy` is intentionally deferred until Phase 0B2 dependency installation.
2. **Pre-Install `--dry-run` Transient Network / Hash Failure (Resolved):**
   - During the initial Task 1 `pip install --dry-run` resolution check, a transient DNS disconnect (`[Errno 11001] getaddrinfo failed`) interrupted `nvidia_cudnn_cu13-9.28.1.4-py3-none-win_amd64.whl` at `361.0/407.1 MB`, resulting in a SHA-256 mismatch error before installation began.
   - **Resolution:** Task 3 installation into `.venv` ran cleanly with `--no-cache-dir --retries 10 --timeout 120` and exited with code `0`, passing all hash verifications.
3. **Driver / CUDA Minor-Version Compatibility Note:**
   - Although `nvidia-smi` reports Driver `592.27` (`CUDA Version: 13.1`), `torch==2.16.0+cu132` (`CUDA 13.2` runtime wheels) initialized and executed matmul and cuDNN `Conv2d` kernels on the RTX 5060 Laptop GPU (`(12, 0)`) without any compatibility errors.

---

## 5. Final Readiness Classification

### **READY (Phase 0B1 Complete — Awaiting Phase 0B2 Approval)**

- `.venv` is isolated on Python `3.12.10` with `torch==2.16.0+cu132` verified end-to-end on the `NVIDIA GeForce RTX 5060 Laptop GPU` (`compute_capability = (12, 0)`).
- No Git commits/staging, no dataset downloads, no extra ML/CV libraries, and no source-code implementations were performed.
- **Next Step:** Await architecture review and explicit approval before executing **Phase 0B2**.
