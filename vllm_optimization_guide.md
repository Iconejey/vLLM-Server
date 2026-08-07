# vLLM Dual-GPU Optimization Guide: MSI B550-A PRO & Ryzen 5 5600

This guide outlines the step-by-step optimization path for running **QuantTrio/Qwen3.6-27B-AWQ** on your dual-GPU server (RTX 5060 Ti + RTX 4060 Ti 16GB) using Tensor Parallelism (`--tensor-parallel-size 2`).

---

## Performance Roadmap

| Phase      | Upgrade Step                        | Primary Bottlenecks Addressed                              | Estimated Speed    |
| ---------- | ----------------------------------- | ---------------------------------------------------------- | ------------------ |
| **Step 0** | **Baseline Setup** (Current)        | Weak CPU, PCIe Gen 3.0, Single-Channel RAM, Eager Dispatch | **6 - 8 tok/s**    |
| **Step 1** | **CPU Upgrade** (Ryzen 5 5600)      | Upgrades bus to PCIe Gen 4.0; expands CPU threads & cache  | **18 - 25 tok/s**  |
| **Step 2** | **RAM Upgrade** (2x8GB DDR4-3200)   | Activates dual-channel bus, doubling memory bandwidth      | **28 - 35 tok/s**  |
| **Step 3** | **vLLM Argument Tuning**            | Eliminates eager dispatch CPU-overhead via CUDA Graphs     | **35 - 45+ tok/s** |
| **Step 4** | **GPU Symmetrization** (2x 5060 Ti) | Eliminates mixed-GPU "straggler" bottleneck & unifies bus  | **45 - 60+ tok/s** |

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

### Step 3: Software & vLLM Parameter Tuning (`run_server.sh`)

- **What it does:**
  - **Disable Eager Mode:** Remove the `--enforce-eager` flag. This allows vLLM to trace and compile CUDA Graphs on startup.
  - **Constrain CUDA Graphs:** Add the `--max-seq-len-to-capture 8192` argument to restrict VRAM consumption of the captured graphs.
- **Bottleneck Fixed:** Eradicates individual PyTorch kernel launch overhead. Once compiled into a CUDA Graph, execution commands run directly on the GPUs with zero CPU runtime overhead.
- **Estimated Speed:** **35 - 45+ tok/s**

### Step 4: GPU Symmetrization (Symmetric Dual RTX 5060 Ti)

- **What it does:**
  - Replaces your secondary, slower-generation GPU (RTX 4060 Ti 16GB, Ada Lovelace) with an identical, newer-generation **RTX 5060 Ti** (Blackwell).
  - Unifies your compute architecture to dual identical cards with identical CUDA core layout and memory speed.
- **Bottleneck Fixed:**
  - **Eliminates the "Straggler Effect":** In Tensor Parallelism, vLLM blocks execution after every layer to run synchronous `All-Reduce` communication. The faster card is forced to idle and wait for the slower card. Matching both GPUs enables perfectly balanced compute times.
  - **Memory Speed Symmetrization:** Blackwell GPUs have significantly wider memory buses and faster memory modules than 40-series cards. Replacing the 4060 Ti removes the memory bandwidth bottleneck from the secondary card.
  - **Driver & Triton Consistency:** Running identical GPUs ensures PyTorch can compile and run identical, maximum-performance kernels (like FlashInfer and Triton attention modules) across both execution ranks without architectural friction.
- **Estimated Speed:** **45 - 60+ tok/s**

---

## Crucial Motherboard Safeguards (MSI B550-A PRO)

To ensure this configuration works flawlessly without silent performance degradation or hardware conflicts:

### 1. The M.2 SSD Slot Conflict (CRITICAL)

- **Rule:** Do **NOT** install a PCIe NVMe M.2 SSD into the secondary M.2 slot (`M.2_2`).
- **Why:** On this motherboard, populating `M.2_2` **completely disables** the secondary PCIe slot (`PCI_E3`). If populated, your secondary GPU will not be detected or function.
- **Resolution:** Your primary NVMe SSD must reside in the top slot (`M.2_1`). If you require extra storage, use 2.5-inch SATA SSDs connected via SATA cables.

### 2. Secondary PCIe Slot Bandwidth Limit

- **Detail:** The secondary slot (`PCI_E3`) on B550 motherboards runs through the chipset at **PCIe Gen 3.0 x4** speed, even with a Gen 4.0 CPU installed.
- **Impact:** Your secondary GPU will run at PCIe 3.0 x4. While the Ryzen 5 5600 fully unbottlenecks the primary GPU to PCIe 4.0 x16, the second GPU will remain bound by this chipset lane limit. The performance estimates above account for this.

### 3. RAM Slot Layout

- **Rule:** Install the 2x8GB RAM sticks specifically in slots **DIMMA2** and **DIMMB2** (the 2nd and 4th slots, counting away from the CPU socket).
- **Why:** This layout is electrically required by MSI to run the memory bus in high-speed Dual-Channel mode. If installed in adjacent slots, the RAM will run in Single-Channel mode, causing a 50% memory bandwidth loss.
