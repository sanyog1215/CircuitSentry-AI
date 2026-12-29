# CircuitSentry AI — Requirements & Environment Restoration Guide

## Target Environment

- **Operating System:** Windows (64-bit, `win_amd64`)
- **Python Version:** `3.12.10` (64-bit)
- **PyTorch & CUDA Build:** `torch==2.16.0+cu132` from `https://download.pytorch.org/whl/cu132` (bundles CUDA `13.2` runtime and cuDNN `9.28.1` wheels; verified on NVIDIA Blackwell `sm_120` hardware)

## Why PyTorch CUDA Is Installed Separately

1. **Separate Wheel Index:** CUDA-enabled PyTorch wheels (`+cu132`) are hosted on the official PyTorch index (`https://download.pytorch.org/whl/cu132`), whereas standard scientific-computing and computer-vision packages (`numpy`, `scipy`, `pandas`, `scikit-learn`, `opencv-python-headless`, etc.) are hosted on PyPI.
2. **Protection Against Accidental CPU Overwrites:** Installing PyTorch first from the dedicated CUDA index—and installing `vision-base.txt` separately without unrestricted `--upgrade` flags—prevents `pip` from accidentally resolving or replacing `torch` with a CPU-only PyPI build or altering verified CUDA runtime libraries.

## Safe Environment Restoration (Recommended Two-Step Procedure)

From the project root in PowerShell:

```powershell
# 1. Create an isolated Python 3.12 virtual environment
py -3.12 -m venv .venv

# 2. Install the verified CUDA-enabled PyTorch foundation first
.\.venv\Scripts\python.exe -m pip install "torch==2.16.0" --index-url https://download.pytorch.org/whl/cu132

# 3. Install pinned scientific-computing and computer-vision dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements/vision-base.txt

# 4. Verify dependency integrity and GPU availability
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

### Exact Full-Snapshot Restoration (Alternative)

To restore every direct and transitive package version recorded in `requirements/windows-py312-cu132.lock.txt`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/windows-py312-cu132.lock.txt --extra-index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe -m pip check
```

## Notes

- `opencv-python-headless` is used to avoid GUI backend conflicts; do not install `opencv-python` or `opencv-contrib-python` alongside it.
- Higher-level modeling, serving, and UI packages (`torchvision`, `timm`, `anomalib`, `faiss`, `onnxruntime`, `fastapi`, `streamlit`, `jupyter`) are intentionally excluded from this base environment layer.
