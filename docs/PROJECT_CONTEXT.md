# Quantized CUDA GEMV for LLM Token Generation

KLE Technological University, Computer Science and Engineering (Artificial Intelligence), Semester V, Parallel and GPU Computing, 26ECAC304.

The laboratory compares row-major y = Wx using sequential FP32, OpenMP FP32, basic CUDA, optimized CUDA and fused per-row INT8 CUDA. The inference experiment replaces the output projection during cached single-token decoding in SmolLM2-135M. It preserves the original tied weights for input embeddings and prefill.

Keep the effect on a single kernel separate from end-to-end inference. Use measured results and retain accuracy and storage trade-offs. This repository contains engineering evidence. Formal reports, presentations and viva materials are outside this implementation stage.
