# CUDA Learning Notes

This repository contains CUDA C++ kernel exercises and a PyTorch distributed communication example.

| File | Topic |
| --- | --- |
| [transpose.cu](transpose.cu) | Matrix transpose with shared memory |
| [RMSNorm.cu](RMSNorm.cu) | RMS normalization and warp reductions |
| [BatchNorm.cu](BatchNorm.cu) | Batch normalization |
| [gemm_v1.cu](gemm_v1.cu) | Tiled matrix multiplication |
| [gemm_v2.cu](gemm_v2.cu) | Register tiling and vectorized memory access |
| [Alltoall.py](Alltoall.py) | PyTorch all-to-all communication |
