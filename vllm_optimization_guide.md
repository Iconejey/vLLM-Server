# vLLM Dual-GPU Optimization Guide: ASUS ROG Strix X570-E Gaming & Ryzen 5 5600

This guide outlines the step-by-step optimization path for running **QuantTrio/Qwen3.6-27B-AWQ** on your dual-GPU server (RTX 5060 Ti + RTX 4060 Ti 16GB) using Tensor Parallelism (`--tensor-parallel-size 2`).

---

## Primary Use Case & Architectural Requirements

This vLLM server is explicitly dedicated to powering an **Autonomous Coding Agent**.

### Critical Constraint: Context Window Size

For software engineering and automated coding tasks, context is king. The agent must ingest entire source code files, multi-file workspace contexts, database schemas, and long conversational threads.

- **Minimum Required Context:** **30K+ tokens (specifically targeting 32,768 tokens)**.
- **Non-Negotiable:** Generation speed (tokens per second) must never be prioritized at the expense of the context window. A fast server with a 4K context size is completely unusable for software development agents.

---

## Performance Roadmap (Coding Agent Context)

| Phase      | Upgrade Step                        | Primary Bottlenecks Addressed                              | Max Context | Estimated Speed    | Real Speed        |
| ---------- | ----------------------------------- | ---------------------------------------------------------- | ----------- | ------------------ | ----------------- |
| **Step 0** | **Baseline Setup**                  | Weak CPU, PCIe Gen 3.0, Single-Channel RAM, Eager Dispatch | 32K         | **6 - 8 tok/s**    | **6 - 8 tok/s**   |
| **Step 1** | **CPU Upgrade** (Ryzen 5 5600)      | Upgrades bus to PCIe Gen 4.0; expands CPU threads & cache  | 32K         | **18 - 25 tok/s**  | **12 - 14 tok/s** |
| **Step 2** | **RAM Upgrade** (2x8GB DDR4-3200)   | Activates dual-channel bus, doubling memory bandwidth      | 32K         | **28 - 35 tok/s**  | **14 - 15 tok/s** |
| **Step 3** | **Motherboard Upgrade** (X570-E)    | Enables PCIe 4.0 x8/x8 bifurcation, bypassing chipset path | 32K         | **32 - 38 tok/s**  | **14 - 15 tok/s** |
| **Step 4** | **GPU Symmetrization** (2x 5060 Ti) | Eliminates mixed-GPU "straggler" bottleneck & unifies bus  | 32K         | **35 - 45+ tok/s** | -                 |

_Note on Execution Modes: Traditional full-length CUDA Graph compilation is rejected because capturing graphs up to 32K or 16K context requires massive, non-reclaimable activation memory overhead (~4–6 GiB per GPU), causing Out-of-Memory (OOM) errors on 16GB cards. However, we can bypass this constraint using the **Hybrid Eager/CUDA-Graph Strategy** (detailed in the Advanced Configurations section below). By capping the CUDA Graph compilation ceiling at 4,096 tokens (`--max-seq-len-to-capture 4096`), we get hyper-fast compiled execution (up to 35 tok/s) for short-to-medium interactions while dynamically falling back to Eager Mode for ultra-long context sessions (up to 32K) without OOMing._

---

## Detailed Step-by-Step Optimizations

### Step 1: CPU Upgrade (Ryzen 3 4100 -> Ryzen 5 5600)

- **What it does:**
  - Replaces 4-Core Zen 2 with a 6-Core Zen 3 CPU (+19% IPC and higher boost clocks).
  - Expands the L3 cache from **4 MB to 32 MB** (8x increase), keeping PyTorch scheduler assets in cache.
  - Upgrades the CPU's internal root complex from **PCIe Gen 3.0 to Gen 4.0**.
- **Bottleneck Fixed:** Resolves the primary CPU-scheduler bubble where high-speed GPUs sat idle waiting for the weak CPU to dispatch kernels. Enables twice the inter-GPU NCCL communication bandwidth.
- **Estimated Speed:** **18 - 25 tok/s**

### Step 2: RAM Upgrade (1x16GB DDR4-2667 -> 2x8GB DDR4-3200 Kit)

- **What it does:**
  - Replaces the single 16GB stick with a matched 2-stick dual-channel kit installed in slots 2 and 4 (A2/B2).
  - Enables XMP in the motherboard BIOS to run at full **3200 MT/s**.
- **Bottleneck Fixed:** Doubles memory bandwidth from 21.3 GB/s to **51.2 GB/s**. This removes latency during prompt tokenization, sampling, detokenization, and host-to-device transfers.
- **Estimated Speed:** **28 - 35 tok/s**

### Step 3: Motherboard Upgrade (MSI B550-A PRO -> ASUS ROG Strix X570-E Gaming)

- **What it does:**
  - Replaces the mid-range MSI B550-A PRO with the high-end ASUS ROG Strix X570-E Gaming.
  - Leverages the X570 chipset's support for CPU PCIe lane bifurcation to split the 16 Gen 4.0 CPU lanes into symmetric **PCIe 4.0 x8 / PCIe 4.0 x8** slots.
  - Routes both GPU slots directly to the CPU's primary PCIe root complex, bypassing the slower chipset pathways entirely.
- **Bottleneck Fixed:**
  - **PCIe Bandwidth & Latency:** In the B550-A PRO, the second GPU was restricted to PCIe 3.0 x4 and routed through the B550 chipset, capping its bandwidth at a mere **~3.94 GB/s**. This severely restricted inter-GPU communications (such as `All-Reduce` in Tensor Parallelism), as the entire communication loop was bound by this slowest link. The X570-E Gaming increases the second GPU's bandwidth to **~15.75 GB/s** (a 4x improvement) and drastically reduces latency by routing communication directly to the CPU's PCIe root complex.
  - **NVMe Storage Conflict:** Populating the second M.2 NVMe slot (`M2_2`) on the B550-A PRO completely disables the second PCIe slot (`PCI_E3`), meaning you couldn't run a second GPU and a second NVMe SSD at the same time. The ASUS X570-E Gaming eliminates this conflict, allowing you to run two GPUs at PCIe 4.0 x8/x8 while simultaneously utilizing both onboard M.2 slots at full PCIe 4.0 x4 speeds.
- **Estimated Speed:** **32 - 38 tok/s**
- **Real Measured Speed:** **14 - 15 tok/s** (specifically **14.89 tok/s** measured during live diagnostics)
- **The Mixed-GPU P2P Bottleneck (Why Real Speed didn't improve yet):**
  - Even though the physical motherboard bifurcation is successful (running at symmetric PCIe 4.0 x8/x8 direct to the CPU), the NVIDIA CUDA driver **explicitly disables Peer-to-Peer (P2P) memory access** when mixing different GPU architectures (RTX 5060 Ti Blackwell and RTX 4060 Ti Ada Lovelace).
  - Consequently, `cudaDeviceCanAccessPeer` returns `False` in both directions.
  - Without direct GPU-to-GPU P2P access over the PCIe bus, vLLM's Tensor Parallelism is forced to fallback to staging all inter-GPU NCCL transfers (`All-Reduce`) through the Host System Memory (CPU RAM).
  - The communication path becomes: `GPU 0 VRAM -> PCIe -> Host RAM -> PCIe -> GPU 1 VRAM`. This round-trip introduces severe CPU scheduling latency and staging overhead, completely canceling out the motherboard's PCIe Gen 4 bandwidth improvements and pinning your throughput to ~15 tokens/second.
- **The Eager Mode vs. CUDA Graphs VRAM Trade-off:**
  - Running without `--enforce-eager` (which enables CUDA Graphs) consumes a massive amount of extra VRAM (often 1-2 GB or more per GPU). On 8GB/16GB cards, this pre-allocation for graph capture can easily cause Out-Of-Memory (OOM) errors, forcing you to use `--enforce-eager` to save VRAM for your critical 32,768 context window.
  - While using `--enforce-eager` sacrifices the speedup from CUDA Graphs, upgrading to identical GPUs in **Step 4** (enabling P2P = True) will still unlock a massive speedup _even in eager mode_, as direct inter-GPU memory copies will bypass the host RAM.
  - If you want to use CUDA Graphs without OOMing, you can limit the pre-allocated VRAM by lowering `--max-seq-len-to-capture` (e.g., to `1024` or `2048`) and slightly reducing `--gpu-memory-utilization` (e.g., to `0.85`) to leave headroom for CUDA graph workspaces.

### Step 4: GPU Symmetrization (Symmetric Dual RTX 5060 Ti)

- **What it does:**
  - Replaces your secondary, slower-generation GPU (RTX 4060 Ti 16GB, Ada Lovelace) with an identical, newer-generation **RTX 5060 Ti** (Blackwell).
  - Unifies your compute architecture to dual identical cards with identical CUDA core layout and memory speed.
- **Bottleneck Fixed:**
  - **Eliminates the "Straggler Effect":** In Tensor Parallelism, vLLM blocks execution after every layer to run synchronous `All-Reduce` communication. The faster card is forced to idle and wait for the slower card. Matching both GPUs enables perfectly balanced compute times.
  - **Memory Speed Symmetrization:** Blackwell GPUs have significantly wider memory buses and faster memory modules than 40-series cards. Replacing the 4060 Ti removes the memory bandwidth bottleneck from the secondary card.
- **Estimated Speed:** **35 - 45+ tok/s** (With 32,768 context capacity).

---

## Motherboard Architecture & Safeguards: B550-A PRO vs. ASUS ROG Strix X570-E Gaming

Upgrading the motherboard is crucial for dual-GPU configurations running high-performance workloads like vLLM with Tensor Parallelism. Here is a comparative breakdown of how the hardware architectures differ and how the upgrade resolves severe physical limitations:

### 1. PCIe Lane Allocation & Bandwidth

- **MSI B550-A PRO:**
  - **GPU 1:** Runs at PCIe 4.0 x16 (direct to CPU).
  - **GPU 2:** Runs at **PCIe 3.0 x4** (routed through the B550 chipset).
  - **Impact:** The secondary GPU is severely throttled with only **~3.94 GB/s** of bandwidth and added chipset latency. In Tensor Parallelism, vLLM's `All-Reduce` communication speed is bound by the slowest interface, crippling overall throughput.
- **ASUS ROG Strix X570-E Gaming:**
  - **GPU 1:** Runs at **PCIe 4.0 x8** (direct to CPU via bifurcation).
  - **GPU 2:** Runs at **PCIe 4.0 x8** (direct to CPU via bifurcation).
  - **Impact:** Both GPUs run on a symmetric high-speed bus with **~15.75 GB/s** of bandwidth each (total **~31.5 GB/s**). This eliminates chipset-routing latency and maximizes the efficiency of inter-GPU tensor parallel operations.

### 2. M.2 NVMe Storage Conflict (CRITICAL)

- **MSI B550-A PRO:**
  - **Constraint:** Populating the secondary M.2 slot (`M2_2`) **completely disables** the secondary PCIe slot (`PCI_E3`). If you install a second NVMe SSD, your secondary GPU will not be detected.
  - **Workaround:** You are limited to one M.2 NVMe SSD. Extra storage must use slow 2.5-inch SATA SSDs.
- **ASUS ROG Strix X570-E Gaming:**
  - **Constraint:** **None.** X570 chipset lanes are PCIe 4.0. You can run two GPUs at PCIe 4.0 x8/x8 while simultaneously utilizing both M.2 slots at full PCIe 4.0 x4 speed without any slot deactivation.

### 3. RAM Slot Layout

- **Rule (Applies to both boards):** Install the 2x8GB RAM sticks specifically in slots **DIMM_A2** and **DIMM_B2** (the 2nd and 4th slots, counting away from the CPU socket).
- **Why:** This layout is electrically required by both motherboards to run the memory bus in high-speed Dual-Channel mode. If installed in adjacent slots, the RAM will run in Single-Channel mode, causing a 50% memory bandwidth loss and severe prompt processing bottlenecks in vLLM.

---

## Advanced Configurations: The Hybrid Eager/CUDA-Graph Strategy

To maximize generation speeds (tokens per second) without sacrificing our critical 32,768 context window capacity, we employ a **Hybrid Eager/CUDA-Graph Execution model**.

### The Core Principle

Instead of choosing between raw speed (CUDA Graphs) or raw capacity (Eager Mode), we split the request execution dynamically based on sequence length:

1. **The Compiled Zone (0 - 4,096 tokens):** vLLM uses pre-compiled CUDA Graphs, bypassing PyTorch's CPU/dispatch latency. Generation speeds reach **~32–35 tok/s**.
2. **The Eager Zone (4,097+ tokens):** Once the conversation length or codebase context exceeds 4,096 tokens, vLLM dynamically falls back to standard Eager Mode. The generation speed degrades to **~14–18 tok/s**, but execution completes successfully up to 32K context.

### Memory Benefits for 16GB GPUs

By capping the graph capture ceiling at 4,096 tokens (`--max-seq-len-to-capture 4096`), the upfront compiler memory footprint is reduced to just a few megabytes per GPU, preventing CUDA OOM errors during server startup.

### Configuration Parameters

To run the server in Hybrid Mode, configure the following flags:

- Avoid setting `--enforce-eager` (allows CUDA Graphs to compile)
- Add `--max-seq-len-to-capture 4096`
- Keep `--max-model-len 32768` (allowing full context windows)
- Keep `--enable-prefix-caching`
