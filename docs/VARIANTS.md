# Variant tracker

Every way NFRUX can run its network, which GPUs use it, and how much we actually know about its speed there. How to run the
benchmark kit, read a report and optimise a variant: [OPTIMISING.md](OPTIMISING.md). Keep this file current: a change that tunes or
measures a variant updates its row in the same commit.

## Status words

| Status | Meaning |
|---|---|
| **tuned** | Its parameters were chosen by measuring on that hardware (evidence linked). |
| **measured** | A kit report from that hardware exists; nobody has tuned for it. |
| **inherited** | Runs with another family's tuning; never measured there. |
| **untested** | Never run on that hardware, not even for correctness. |
| **gap** | Measured, and slower than it should be: see [Open gaps](#open-gaps). |

Correctness is separate from speed: every variant must give the same bytes (DESIGN D2), and a kit report's correctness section is
the evidence that it does on that GPU.

## The variants

What can differ between two runs of the same frame. The ini and the environment can force each; the rung timing (DESIGN D3,
`core/rungs.cpp`) otherwise picks the fastest valid one per GPU, driver, build and resolution class on the first start.

| Axis | Values | Where | Force with |
|---|---|---|---|
| API | D3D12, Vulkan, vkd3d-proton Vulkan interop for a D3D12 caller | `frontend/ngx_exports.cpp` | `[D3D12] VulkanInterop` |
| Rung | cuda, coopmat, dot4, scalar | `rhi/rhi_nri.cpp` MakeNetwork | `NFRUX_ML` / ini `Network` |
| CUDA kernels | 0 tiled, 1 rows | `core/ml/cuda_network.cpp` (`kCudaVariants`) | `NFRUX_ML=cuda` + `NFRUX_TEST_CUDA_VARIANT` |
| CUDA instruction | m8n8k16 (sm_75), m16n8k32 (sm_80 up) | MakeCudaPlan, by compute capability | (the GPU) |
| Coopmat type | int8, fp16, bf16 (order per vendor) | `core/ml/vulkan_network.cpp` TuningFor `matOrder` | `NFRUX_ML=coopmat_int8` / `_fp16` / `_bf16` |
| Coopmat tile | M x N x K from the driver; subgroups, subgroup size, preferred M per vendor | TuningFor | (the driver) |
| Vulkan dot4 | tiled (acc, ocb, workgroup, k-split per vendor), untiled | TuningFor `dot4*` | `FFX_ML_DOT4_TILED`, `FFX_ML_DOT4_SUBGROUP` |
| D3D12 dot4 / scalar | per-layer HLSL kernels with a wave32 dot4 variant | `core/ml/d3d12_network.cpp`, `core/ml/conv2d.hlsl` | `NFRUX_ML=dot4` + `NFRUX_TEST_D3D12_DOT4=0\|1`, or `NFRUX_ML=scalar` |
| Passes | flow, warp, preprocess, inpaint, post-process (one build for all GPUs) | `core/interpolator.cpp`, `core/shaders`, `core/gpu` | - |

## By GPU family

The family is decided by PCI device ID (`kPriors` in `core/rungs.cpp`); "order" is the default before timing. Evidence: kit
reports in [bench/](bench/).

| Family | API | Order | Rung / variant | Status | Evidence, notes |
|---|---|---|---|---|---|
| NVIDIA RTX 40 (Ada, sm_89) | both | cuda, coopmat, dot4 | cuda/0 tiled | **tuned** | RTX 4070: tile shapes, the 100k-pixel threshold ([bench](bench/nfrux_bench_NVIDIA-GeForce-RTX-4070_20261128-0220.md), RESULTS "CUDA tiled kernels") |
| | | | cuda/1 rows | **tuned** | RTX 4070, earlier rounds ([bench](bench/nfrux_bench_NVIDIA-GeForce-RTX-4070_20261128-0220.md)) |
| | Vulkan | | coopmat fp16 | **tuned** | RTX 4070 (fp16 20% over int8), 4080 per TuningFor's comment ([bench](bench/nfrux_bench_NVIDIA-GeForce-RTX-4070_20261128-0220.md)) |
| | Vulkan | | dot4 tiled | **measured** | RTX 4070 with AMD's tuning (1080p 4x 5.0 -> 3.0 ms; 2.58 on 2026-11-28, [bench](bench/nfrux_bench_NVIDIA-GeForce-RTX-4070_20261128-0220.md)) |
| | D3D12 | | dot4, scalar | **measured** | RTX 4070 ([bench](bench/nfrux_bench_NVIDIA-GeForce-RTX-4070_20261128-0220.md)): since 2026-11-28 a batch's networks run layer by layer, side by side (1080p 6x 5.38 -> 3.57 ms, 4K 6x 7.24 -> 4.98 between the 2026-11-27 and 2026-11-28 reports) |
| | both | | passes | **gap** | Vulkan below 1080p: see gap 1. Measured and changed on the RTX 4070 for every GPU (no per-family setting): dispatch groups, the flow match, preprocess in 16 x 16 workgroups, from 3x a batch's timesteps in one dispatch a pass (RESULTS, "Passes, barriers and copies" and "Timesteps in one dispatch", 2026-11-28); the Steam Deck's shared warping and cached depth offsets on every GPU, the flow's warp inside its match, one descriptor set a frame for each flow pass (RESULTS, "Small sizes", 2026-11-29) |
| NVIDIA RTX 50 (Blackwell, sm_120) | both | cuda, coopmat, dot4 | cuda/0, cuda/1 | **inherited** | sm_80 PTX linked by the driver; tile shapes from sm_89 |
| NVIDIA RTX 30 (Ampere, sm_86) | both | cuda, coopmat, dot4 | cuda/0, cuda/1 | **inherited** | same instructions as Ada |
| NVIDIA RTX 20 (Turing, sm_75) | both | cuda, coopmat, dot4 | cuda/0 (m8n8k16) | **untested** | the only sm_75 instruction path; the timing falls back to cuda/1 if slower |
| NVIDIA GTX 16 / older | Vulkan | dot4, scalar | dot4 tiled | **inherited** | coopmat dropped (driver-emulated, quirk) |
| | D3D12 | dot4, scalar | dot4 | **untested** | |
| AMD RDNA4 (RX 9000) | Vulkan | coopmat, dot4 | coopmat int8 | **inherited** | RDNA3 settings, untuned |
| AMD RDNA3 (RX 7000, 780M/890M) | Vulkan | coopmat, dot4 | coopmat int8 (WMMA wave32 16x16x16) | **untested** | TuningFor says "untuned"; AMDVLK: coopmat ranked below dot4 (quirk) |
| | Vulkan | | dot4 tiled | **inherited** | RDNA2 APU tuning |
| | D3D12 | dot4 | dot4 | **untested** | no matrix path on D3D12 (gap 4) |
| AMD RDNA2 / RDNA1 / GCN (RX 6000/5000, Vega, Steam Deck) | Vulkan | dot4, coopmat | dot4 tiled | **tuned** | RDNA2 APUs (acc 32, ocb 40, 8x8 workgroups, k-split 4); report not yet in bench/ |
| | D3D12 | dot4 | dot4/0, dot4/1 wave32 (timed) | **tuned** (Steam Deck) / **untested** (others) | Where shader model 6.6 and 32-lane waves are available (Steam Deck, RDNA1/2) both D3D12 dot4 kernels are timed at first start and the faster is cached. Before that timing has run, the Steam Deck uses wave32 and every other GPU dot4/0. GCN (64-lane waves only) cannot run the wave32 kernel: dot4/0 only. Steam Deck OLED uses 8×4 workgroups, two pixels per lane, and a bounds-check-free path for interior tiles. The network writes blend and gate textures directly when typed UAV stores are available. [Measurements](RESULTS.md#steam-deck-oled-d3d12-2026-11-28). |
| Steam Deck | vkd3d-proton interop | dot4 | Vulkan dot4 wave32 | **measured** | Reuses the game’s Vulkan device, writes network outputs directly to textures, and records into the existing D3D12 list. [Measurements](RESULTS.md#steam-deck-oled-d3d12-2026-11-28). |
| Intel Arc B (Battlemage) | Vulkan | coopmat, dot4 | coopmat int8 (8xNxK, SIMD16) | **untested** | TuningFor says "untuned" |
| Intel Arc A (Alchemist) | Vulkan | dot4, coopmat | dot4 untiled | **untested** | coopmat below dot4 (quirk); Intel has no tiled-dot4 tuning (gap 3) |
| Intel integrated | Vulkan | dot4, coopmat | dot4 untiled | **untested** | gap 3 |
| any | D3D12 | dot4, scalar | dot4 | see family | the only D3D12 path off NVIDIA |

## Open gaps

Numbered so commits and reports can refer to them. Close one by linking the change and the report that shows it.

1. **Vulkan at 1080p and below (RTX 4070).** Closed at 1080p, narrowed below it. 1080p 2x / 6x is 0.86 / 2.13 ms (RESULTS, "Small sizes",
   2026-11-29; was 0.87 / 2.28 after Arm's 16-channel network, 0.92 / 2.59 at 0.0.2, 1.11 / 2.99 at 0.0.1) against the fastest competing
   frame generator we measure at 0.88 / 2.55. 720p-class (1280x701) 2x is 0.663 against 0.51 (0.698 before this round, 0.72 at 0.0.2): the fixed
   cost of a frame dominates there. At 1280x701 2x the GPU's 0.432 ms is network 0.174, preprocess 0.047, motion warp 0.037, optical flow
   0.076 (8 dispatches since the warp went into the match), composite 0.031, output copy 0.010, small passes the rest; about 0.24 ms of
   it is the same from 720p to 1080p (the lane is at most 540 rows). CPU of the evaluate 0.124 ms (D3D12 0.132). Against D3D12 (0.569): the
   CUDA kernels and their copies 0.045 more through VK_NVX_binary_import and vkCmdCopyBufferToImage, the output copy (D3D12 writes frame 1
   into the host's output; a Vulkan output's usage is not known), and vkCmdBindDescriptorSets at 1.2 us a call (0.1 on D3D12; push
   descriptors and descriptor buffers are not enabled on the game's device), now 16 binds for 26 dispatches a frame at 2x instead of 30 for 30. What is left to
   take: binds of the remaining one-dispatch passes (a set per pass), the CUDA network's 22 launches (1.6 us of CPU each on D3D12, about
   4 us of GPU each for its ten 68 x 124 layers), and the output copy.
2. **Per-timestep work at 4x-6x.** Narrowed (RESULTS, "Timesteps in one dispatch", 2026-11-28, and "Small sizes", 2026-11-29): from 3x each
   pass after the flow is one dispatch for all timesteps (z = timestep; 60 dispatches -> 12 at 6x), the D3D12 dot4 / integer networks of a
   batch run layer by layer side by side, and since 2026-11-29 the Steam Deck's shared warping (the warp's timestep-free work once a batch)
   and cached depth offsets (the preprocess's nearest-depth search once a depth image) run on every GPU and both APIs. 6x now: D3D12
   1280x720 / 1080p / 4K 1.670 / 2.076 / 3.452 ms (1.763 / 2.169 / 3.544 before; 2.40 at 1080p before the batched passes), Vulkan 1.708 /
   2.127 / 3.734 (1.812 / 2.207 / 3.863). Each timestep still costs its own scatter and its own work in the passes after the warp (they read
   the timestep; only a network that shares work across timesteps, i.e. retraining, removes that), the copies of each network's two outputs
   into the textures the composite filters, the composite's UI test (the same for every timestep), and the copy out of frames 2-n.
3. **Intel dot4.** No tiled-dot4 tuning for Intel (TuningFor uses the untiled kernel); Arc A and integrated GPUs run it first.
4. **No matrix path on D3D12 off NVIDIA.** AMD and Intel D3D12 games run dot4. D3D12 Cooperative Vectors were skipped while preview-only.
5. **CUDA tile shapes tuned on sm_89 only.** Turing, Ampere and Blackwell need reports; the timing protects against a loss, not
   against leaving speed unused.
6. **No reports outside the RTX 4070.** Every **untested** and **inherited** row above.
7. **Vulkan without the loader (OptiScaler routes).** Only Streamline's guarantees are known there (DESIGN, "Vulkan features"): CUDA
   kernels on NVIDIA RTX, and only the 32-bit integer network everywhere else, since cooperative matrices and dot4 need features nobody
   is known to have enabled. Installing the DLL as `dbghelp.dll` / `version.dll` as well would enable them; or OptiScaler could enable them.
