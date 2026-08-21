# vLLM Server: Next Planned Changes & Experiments

This document lists the optimization ideas and hardware upgrades we plan to test next on the dual-GPU vLLM server to bypass the 15 tokens/second bottleneck while maintaining the critical 32,768 context window size.

---

## 1. Hardware Upgrade: GPU Symmetrization (Step 4)

- **Action:** Replace the RTX 4060 Ti (Ada Lovelace) with a second RTX 5060 Ti (Blackwell).
- **Goal:** Enable Peer-to-Peer (P2P) memory access over the PCIe 4.0 x8/x8 slots (`cudaDeviceCanAccessPeer` = `True`).
- **Expected Outcome:** Allow direct VRAM-to-VRAM transfers, completely bypassing the Host CPU RAM staging path for Tensor Parallel All-Reduce communication. This should immediately unlock 2x+ throughput (~30-35+ tok/s) even in Eager Mode.

## 2. Parameter Tuning: Hybrid CUDA-Graph Strategy

To benefit from CUDA Graph execution speeds without running out of VRAM (OOM) on 16GB cards, we will test the following argument configurations:

- **`--max-seq-len-to-capture`:** Test values of `1024` and `2048` (instead of compiling the entire 32K context window). This compiles short-to-medium sequences into hyper-fast CUDA Graphs while falling back to Eager Mode for longer agent contexts.
- **`--gpu-memory-utilization`:** Step-down from `0.90` to `0.80`, `0.82`, or `0.85` to allocate sufficient pre-compiled graph memory buffer without OOMing the GPU.
- **Remove `--enforce-eager`:** Once the memory budget is balanced, remove this flag to enable CUDA Graph execution within the compiled zone.

## 3. Monitoring & Verification

- **Test:** Run live benchmark scripts on the updated setup using the custom Node.js wrap-server to verify whether the latency drops and if P2P communication is active.
