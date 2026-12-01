# Release notes

## 0.0.4

- **Optical flow as Arm's SDK configures it**: no camera-motion hint in the flow (the nfru-mfg branch's default,
  `FFX_API_FG_CONTEXT_FLAG_ENABLE_MV_HINTS` off). Compared directly with Arm's NFRU on its emulation layer, same inputs, Vulkan: final
  frames 39-55 dB -> 44-56 dB at 2x, flow texels off by more than 1 px 10-41% -> 4-28%. Against true in-between frames within 0.2 dB
  of before. The hints pass now runs only on a reset, and the match no longer writes its cost: on an RTX 4070, 1280x701 2x D3D12 0.572 /
  0.564 ms, Vulkan 0.669 / 0.657; 1080p 6x D3D12 1.598 / 1.584, Vulkan 1.710 / 1.683.
- **Half precision**, as Arm's SDK runs its fp16 shaders: every pass but the colour reductions and the hints in 16-bit floats on GPUs
  with native 16-bit arithmetic (D3D12 shader model 6.2; Vulkan shaderFloat16, which NFRUX's loader enables), full precision elsewhere.
  `NFRUX_HALF=0` turns it off; the benchmark kit times both. Meant for GPUs where 16-bit runs at twice the 32-bit rate (AMD, Intel,
  Steam Deck; not yet measured). On an RTX 4070 (the same rate) it costs a little at large sizes, fp32 / half: D3D12 1280x701 2x
  0.561 / 0.558 ms, 1080p 6x 1.584 / 1.595, 4K 6x 2.641 / 2.698; Vulkan 0.655 / 0.651, 1.679 / 1.711, 2.901 / 2.983.
- **The GPU's bilinear filter** for the optical flow's warps (as the emulation layer's shipped shaders sample) and the UI composition.
- **D3D12 and Vulkan may now differ** in the shipped build (half-precision rounding, fused products); each is checked against the true
  in-between frames instead (synthetic scenes, 1080p: D3D12 42.50 dB, Vulkan 42.55, full precision 42.56). The strict build still gives
  the same bytes on both. Held-out clips, mean PSNR 2x / 3x / 4x / 5x / 6x, 0.0.3 / now (D3D12; Vulkan within 0.02 dB): 38.17 / 38.12,
  38.64 / 38.66, 40.55 / 40.51, 33.83 / 33.88, 36.84 / 36.80; within 0.07 dB of the PyTorch pipeline (A3), LPIPS not above Arm's (A14).
- **Help wanted**: still only the RTX 4070 (and a Steam Deck OLED) has been measured, and half precision is aimed at the GPUs that have
  not. The benchmark kit (`NFRUX_bench_kit_0.0.4.zip`, docs/OPTIMISING.md) checks correctness and times every path on your GPU, with and
  without half precision, in about ten minutes. Please send the report.

## 0.0.3

- **Network: Arm's NFRU v2 weights**, as Arm released them, in place of the NFRU v15 fine-tune. v15 made visible artefacts on moving
  shadows and moving objects that Arm's weights do not. The timestep prior NFRUX applies in the composite stays, at every multiplier.
- **Smaller network input**: Arm's 16 channels a pixel instead of v15's 20, so the preprocess writes 20% fewer bytes and the first layer
  reads 20% fewer. With the Steam Deck changes, on an RTX 4070, ms per rendered frame, 0.0.2 / now: D3D12 1080p 2x 0.81 / 0.74,
  6x 2.43 / 2.20, 4K 6x 3.90 / 3.57; Vulkan 1080p 2x 0.93 / 0.87, 6x 2.75 / 2.28, 4K 6x 4.54 / 3.96 (docs/RESULTS.md).
- **Steam Deck**: a wave32 D3D12 kernel for the network (shader model 6.6), shared warping and depth dilation across a batch's frames,
  direct writes of the network's outputs into the textures the composite reads, cheaper recording, and optional recording into
  vkd3d-proton's Vulkan command list (`[D3D12] VulkanInterop=1`; native D3D12 is the default). Other GPUs with 32-lane waves time the
  wave32 kernel against the standard one at first start.
- **Cheaper fixed cost per frame**, which matters most at small sizes: the Steam Deck's shared warping and depth dilation now run on every
  GPU and both APIs from 3x; the optical flow's warp is computed inside its block match (four passes fewer a frame); the flow's passes take
  their level as a root constant and bind one descriptor set a frame each; fewer parameter reads and switch checks per call. On an RTX 4070,
  ms per rendered frame, before / after: D3D12 1280x701 2x 0.596 / 0.569, 1280x720 6x 1.763 / 1.670, 1080p 2x 0.773 / 0.758, 6x 2.169 /
  2.076, 4K 6x 3.544 / 3.452; Vulkan 1280x701 2x 0.698 / 0.663, 1280x720 6x 1.812 / 1.708, 1080p 2x 0.893 / 0.861, 6x 2.207 / 2.127, 4K 6x
  3.863 / 3.734 (docs/RESULTS.md, "Small sizes").
- `ngx_harness --time` prints three decimal places.
- Every path still gives the same image as every other.
- **Help wanted**: still only the RTX 4070 (and a Steam Deck OLED) has been measured. The benchmark kit (`NFRUX_bench_kit_0.0.3.zip`,
  docs/OPTIMISING.md) checks correctness and times every path on your GPU in about ten minutes. Please send the report.

## 0.0.2

- **Faster frames on both APIs**, the same image (every path still gives the same bytes). On an RTX 4070, ms per rendered frame, before / after:
  D3D12 1080p 2x 0.93 / 0.77, 6x 2.67 / 2.35, 4K 2x 1.49 / 1.17, 6x 4.37 / 3.81; Vulkan 1080p 2x 1.03 / 0.92, 6x 2.98 / 2.59,
  4K 2x 1.72 / 1.47, 6x 4.94 / 4.29.
- **What changed**: a faster optical-flow block match and one pass fewer a flow level; independent passes recorded without barriers between
  them; from 3x each pass after the optical flow makes all of a batch's frames in one dispatch; on D3D12 the first generated frame is written
  straight into the game's output; the history of the colour is written by the composite instead of copied; fewer barriers around the CUDA
  network on D3D12; cheaper loads in the warp, downsample and composite passes.
- **D3D12 without CUDA (AMD and Intel GPUs)**: the networks of a batch run side by side instead of one after another. On an RTX 4070 forced
  to that path, 1080p 4x 3.15 / 2.41 ms, 6x 5.05 / 3.56.
- **For testers and optimisers**: `NFRUX_TEST_TIMES` now works on D3D12 too, and `NFRUX_TEST_TIMES=2` lists every pass by its place in the
  frame (docs/OPTIMISING.md).
- **Help wanted**: still only the RTX 4070 has been measured. The benchmark kit (`NFRUX_bench_kit_0.0.2.zip`, docs/OPTIMISING.md) checks
  correctness and times every path on your GPU in about ten minutes. Please send the report.

## 0.0.1

The first release. Tuned for NVIDIA RTX 40; every other GPU runs through NFRUX's general paths (README, "Status").

- **Frame generation in place of DLSS-G**: 2x to 6x on D3D12 and Vulkan, through OptiScaler (`FGNvngxReplacement=NFRUX`, or the 0.9.5
  slot) or directly in DLSS-G games as `dbghelp.dll` / `version.dll`.
- **Network**: NFRU v15, an int8 network fine-tuned from Arm's NFRU v2.
- **Fastest path per GPU**: on its first start NFRUX times every way it can run on the GPU (CUDA kernels, Vulkan cooperative matrices,
  integer dot products, 32-bit integers) and keeps the fastest. Every path gives the same image.
- **RTX 40**: tiled CUDA kernels, tuned on an RTX 4070, on D3D12 and Vulkan. RTX 20/30/50 run the same kernels with RTX 40 settings,
  timed against the previous kernels.
- **Vulkan**: NFRUX uses only features that are enabled on the game's device. On OptiScaler's routes that means CUDA kernels on RTX, and
  the 32-bit integer network on other GPUs.
- **Cost on an RTX 4070**, ms per rendered frame, D3D12: 0.93 at 1080p 2x, 2.67 at 1080p 6x, 1.47 at 4K 2x, 4.38 at 4K 6x.
- **Help wanted**: only the RTX 4070 has been measured. The benchmark kit (`NFRUX_bench_kit_0.0.1.zip`, docs/OPTIMISING.md) checks
  correctness and times every path on your GPU in about ten minutes. Please send the report.

Known limits: no anti-cheat games; 8-bit and RGB10A2 back buffers only.
