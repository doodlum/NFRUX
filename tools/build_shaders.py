"""Compiles NFRUX's shaders once from GLSL: SPIR-V for Vulkan, and that SPIR-V through SPIRV-Cross and DXC to DXIL for
D3D12, so both APIs run the same code. Writes one C++ header with every pass, its DXIL and its D3D12 bindings.

    python build_shaders.py CORE_DIR OUT_DIR [STRICT]   STRICT 1: no compiler may fuse or reorder, full precision only (both
                                                         APIs give the same bytes: the proof build)
The shipped build also makes each pass in half precision (FFX_HALF, the source's 16-bit floats as they are), which NFRUX runs
where the GPU has native 16-bit arithmetic (Shader::half, rhi_nri.cpp).
SPDX-License-Identifier: MIT
"""
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys

core, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.makedirs(out, exist_ok=True)
sdk = os.environ.get("VULKAN_SDK", "")


def tool(name):
    p = os.path.join(sdk, "Bin", name + ".exe")
    return p if os.path.exists(p) else (shutil.which(name) or sys.exit(f"{name} not found (Vulkan SDK)"))


GLSLANG, XCROSS, DXC = tool("glslangValidator"), tool("spirv-cross"), tool("dxc")
OF = ["-DFFX_GPU=1", "-DFFX_GLSL=1", "-DMIN_SAD"]
P = "FFX_ARM_FRAMEINTERPOLATION_OPTION_"
FI = ["-DFFX_GPU=1", "-DFFX_GLSL=1", f"-D{P}JITTER_MOTION_VECTORS=1", f"-D{P}ENABLE_DATA_GRAPH_FI=1", f"-D{P}SUPPORT_TENSOR=0",
      f"-D{P}MANAGE_PREVIOUS_DEPTH=1"]
HIST, NOHIST = [f"-D{P}MANAGE_PREVIOUS_COLOR=1"], [f"-D{P}MANAGE_PREVIOUS_COLOR=0"]
fmt = lambda f: [f"-DOUTPUT_IMG_FORMAT={f}"]
of_ = "shaders/opticalflow/ffx_opticalflow"
fi_ = "shaders/frameinterpolation/ffx_frameinterpolation"
# name, source, defines, inversion define, D3D12 shader model
passes = []
passes.append(("kOfMvHints", of_ + "_mv_hints", OF, "DEPTH_INVERTED", 60))
for n, s in [("kOfArmPyramid", of_ + "_arm_pyramid"), ("kOfArmMatch", of_ + "_arm_match"), ("kOfArmBilateral", of_ + "_arm_bilateral")]:
    passes.append((n, s, OF + ["-DNFRUX_LEVEL_PUSH=1"], "DEPTH_INVERTED", 60))  # the level as a root constant
passes.append(("kOfArmUnorm8", of_ + "_arm_unorm8", [], "NFRUX_UNUSED", 60))
INV = P + "INVERTED_DEPTH"
D = FI + HIST
BATCH = ["-DNFRUX_BATCH=1"]  # the ...Batch variants: a batch's timesteps in one dispatch, z = timestep (ffx_frameinterpolation_callbacks_glsl.h)
# Full precision: the 16-bit float types are 32-bit (no pass may then declare 8- or 16-bit types). Half precision: FFX_HALF and the
# source's 16-bit floats as they are (Float16 and 16-bit storage buffers allowed: what NFRUX's loader enables with shaderFloat16).
F32 = ["-Dfloat16_t=float", "-Df16vec2=vec2", "-Df16vec3=vec3", "-Df16vec4=vec4", "-Dmediump=", "-Dlowp="]
F16 = ["-DFFX_HALF=1"]
BANNED = {9: "Float16", 22: "Int16", 39: "Int8", **{c: "a group operation" for c in (18, *range(61, 69), 4423, 4431)},
          **{c: "8/16-bit storage" for c in (4433, 4434, 4435, 4436, 4448, 4449, 4450)}}
BANNED_HALF = {c: v for c, v in BANNED.items() if c not in (9, 4433)}
for n, s, d in [("kFiInitWarp", fi_ + "_00_init_warp_pass", D + fmt("rgba16f")),
                ("kFiWarpFlow", fi_ + "_10_warp_flow_pass", D + fmt("rgba16f")),
                ("kFiWarpFlowTm1", fi_ + "_11_warp_flow_tm1_pass", D + fmt("rgba16f")),
                ("kFiFillHolesTm1", fi_ + "_21_fill_holes_tm1_pass", D + fmt("rgba16f")),
                ("kFiPreprocess", fi_ + "_30_preprocess_pass", D + fmt("rgba16f")),
                ("kFiInpaintSeed", fi_ + "_31_downsample_inpaint_seed_pass", D + fmt("rgba16f")),
                ("kFiInpaintMip", fi_ + "_31_downsample_inpaint_mip_pass", D + fmt("rgba16f")),
                ("kFiInpaint", fi_ + "_50_inpaint_pass", D + fmt("rgba16f"))]:
    passes.append((n, s, d, INV, 60))
    passes.append((n + "Batch", s, d + BATCH, INV, 60))
passes.append(("kFiWarpFlowShared", fi_ + "_10_warp_flow_pass", D + fmt("rgba16f") + BATCH +
               ["-DNFRUX_SHARE_WARP=1"], INV, 60))
passes.append(("kDepthWinners", "shaders/frameinterpolation/dilate_for_preprocess", [], INV, 60))
passes.append(("kFiPreprocessCachedBatch", fi_ + "_30_preprocess_pass",
               D + fmt("rgba16f") + BATCH + ["-DNFRUX_DEPTH_WINNERS=1"], INV, 60))
for suffix, f in [("Rgba16f", "rgba16f"), ("Rgb10a2", "rgb10_a2"), ("Rgba8", "rgba8")]:  # lanes in the colour's format
    for n, s in [("kFiDownsampleOf", "01_downsample_of_colour"), ("kFiDownsampleAll", "02_downsample_all_input"), ("kFiDownsampleColour", "03_downsample_colour")]:
        passes.append((n + suffix, fi_ + f"_{s}_pass", D + fmt(f), INV, 60))
for n, f in [("kCropR32f", "r32f"), ("kCropRg16f", "rg16f")]:
    passes.append((n, "shaders/frontend/crop", fmt(f), "NFRUX_UNUSED", 60))
passes += [("kPrepare", "shaders/frontend/prepare", [], "NFRUX_UNUSED", 60), ("kMenu", "shaders/frontend/menu", [], "NFRUX_UNUSED", 60),
           ("kCheck", "shaders/frontend/check", [], "NFRUX_UNUSED", 60)]
for suffix, f in [("Rgba16f", "rgba16f"), ("Rgb10a2", "rgb10_a2"), ("Rgba8", "rgba8")]:
    if suffix != "Rgba16f":  # the host's formats only
        passes.append((f"kCompose{suffix}", "shaders/frontend/compose", fmt(f), "NFRUX_UNUSED", 60))
for suffix, f in [("Rgba16f", "rgba16f"), ("Rgb10a2", "rgb10_a2"), ("Rgba8", "rgba8")]:
    passes.append((f"kFiPostprocessNoHistory{suffix}", fi_ + "_50_postprocess_pass", FI + NOHIST + fmt(f), INV, 60))
    passes.append((f"kFiPostprocessHistory{suffix}", fi_ + "_50_postprocess_pass", FI + HIST + fmt(f), INV, 60))  # also stores the colour's texel: the next frame's history
    passes.append((f"kFiPostprocessNoHistory{suffix}Batch", fi_ + "_50_postprocess_pass", FI + NOHIST + fmt(f) + BATCH, INV, 60))
    passes.append((f"kFiPostprocessHistory{suffix}Batch", fi_ + "_50_postprocess_pass", FI + HIST + fmt(f) + BATCH, INV, 60))


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(" ".join(cmd[:1] + cmd[-3:]) + "\n" + r.stdout[-2000:] + r.stderr[-2000:])


RELAXED = len(sys.argv) < 4 or sys.argv[3] not in ("1", "ON")
ALWAYS = ("kFiDownsample",)  # strict in every build: they round to a texel, often from an exact half, so a fused product picks another one
FLOAT_OPS = {127, 129, 131, 133, 136, 140, 141, 142, 143, 144, 145, 146, 147, 148}  # OpFNegate FAdd FSub FMul FDiv FRem and the vector/matrix products


def precise(path, name, half):
    """Strict passes: puts NoContraction on every float arithmetic result (as GLSL precise), so neither API's compiler fuses a * b + c."""
    w = list(memoryview(open(path, "rb").read()).cast("I"))
    strict = not RELAXED or name.startswith(ALWAYS)
    banned = BANNED_HALF if half else BANNED
    has, ops, first, i = set(), [], None, 5
    while i < len(w):
        op, n = w[i] & 0xffff, w[i] >> 16
        if op == 17 and w[i + 1] in banned:
            raise RuntimeError(f"{name}: declares {banned[w[i + 1]]}")
        # products, mix, fma, length, normalize: each API's compiler fuses them its own way (only the strict passes must match)
        if strict and (143 <= op <= 148 or (op == 12 and w[i + 4] in (46, 50, 66, 67, 69))):
            raise RuntimeError(f"{name}: opaque operation {op, w[i + 4] if op == 12 else 0}; write it out")
        if op == 71 and w[i + 2] == 42:
            has.add(w[i + 1])
        if first is None and 19 <= op <= 39:  # the first type declaration: annotations end here
            first = i
        if op in FLOAT_OPS:
            ops.append(w[i + 2])
        i += n
    add = [x for r in ops if r not in has for x in ((3 << 16) | 71, r, 42)] if strict else []
    w[first:first] = add
    import struct
    open(path, "wb").write(struct.pack(f"<{len(w)}I", *w))


def build(job):
    try:
        return build_one(job)
    except RuntimeError as e:
        if not job[-1]:
            raise
        HALF_FAILED.append((job[0] + ("Inv" if job[5] else ""), str(e).splitlines()[2:4]))
        return None  # that pass in full precision


HALF_FAILED = []


def build_one(job):
    name, src, defs, inv, sm, v, half = job
    n = name + ("Inv" if v else "") + ("H" if half else "")
    b = os.path.join(out, n)
    if half:
        sm = max(sm, 62)  # native 16-bit types
    run([GLSLANG, "-V", "--target-env", "vulkan1.1", "-S", "comp", *(F16 if half else F32), *defs, f"-D{inv}={v}", "-Igpu", "-Igpu/opticalflow",
         "-Igpu/frameinterpolation", "-Ishaders/opticalflow", "-o", b + ".spv", src + ".glsl"])
    run([tool("spirv-opt"), "--eliminate-dead-functions", b + ".spv", "-o", b + ".spv"])
    precise(b + ".spv", n, half)
    run([tool("spirv-val"), "--target-env", "vulkan1.1", b + ".spv"])
    if half and 9 not in caps(b + ".spv"):
        return None  # no 16-bit arithmetic in it: the full-precision pass is the same
    run([XCROSS, b + ".spv", "--hlsl", "--shader-model", "62" if sm >= 62 else "60", *(["--hlsl-enable-16bit-types"] if sm >= 62 else []),
         "--output", b + ".hlsl"])
    if True:
        h = open(b + ".hlsl").read()
        for k in ("float", "int", "uint"):  # min16 types (relaxed precision) as 32-bit: half precision is the H variants' explicit 16-bit types
            h = h.replace("min16" + k, k)
        if "uint64_t" in h:  # SPIRV-Cross emits the 32-bit intrinsic for 64-bit buffer atomics
            h = h.replace(".InterlockedMin(", ".InterlockedMin64(")
        # A push-constant block: the pipeline layout's root constant 0, register b0 in the root register space (1, rhi_nri.cpp CreatePass).
        h = h.replace("cbuffer NfruxLevelPush\n", "cbuffer NfruxLevelPush : register(b0, space1)\n")
        open(b + ".hlsl", "w").write(h)
    run([XCROSS, b + ".spv", "--reflect", "--output", b + ".json"])
    run([DXC, "-nologo", "-T", f"cs_6_{sm - 60}", "-E", "main", "-O3", "-Wno-conversion", "-Wno-ambig-lit-shift", *([] if RELAXED and not name.startswith(ALWAYS) else ["-Gis"]),
         *(["-enable-16bit-types"] if sm >= 62 else []), b + ".hlsl", "-Fo", b + ".dxil"])
    refl = json.load(open(b + ".json"))
    hl = open(b + ".hlsl").read()
    binds = []
    for kind in ("ubos", "ssbos", "textures", "images", "separate_images", "separate_samplers"):
        for r in refl.get(kind, []):
            if kind == "separate_samplers":
                binds.append((r["binding"], "Sampler"))
                continue
            k = {"ubos": "Cbv", "textures": "SrvTexture", "separate_images": "SrvTexture", "images": "UavTexture"}.get(kind)
            if kind == "ssbos":
                k = "SrvBuffer" if f": register(t{r['binding']}," in hl else "UavBuffer"
            if kind == "images" and f": register(t{r['binding']}," in hl:
                k = "SrvTexture"
            binds.append((r["binding"], k))
    for r in refl.get("push_constants", []):  # the root constant's size in bytes, as its "binding"
        binds.append((refl["types"][r["type"]]["members"][-1]["offset"] + 4, "Push"))
    if "NfruxLevelPush" in hl and "register(b0, space1)" not in hl:
        raise RuntimeError(f"{n}: the push-constant block was not given its register")
    return n, open(b + ".spv", "rb").read(), open(b + ".dxil", "rb").read(), sorted(set(binds)), sm


def caps(path):
    w = memoryview(open(path, "rb").read()).cast("I")
    found, i = set(), 5
    while i < len(w):
        op, n = w[i] & 0xffff, w[i] >> 16
        if op == 17:
            found.add(w[i + 1])
        elif 19 <= op <= 39:
            break
        i += n
    return found


# The shipped build: a half-precision variant of each pass (but the reductions, strict in every build).
# Full precision only: the reductions, and the hints (a reset's, once; their reprojected UVs need fp32).
HALVES = RELAXED and os.environ.get("NFRUX_NO_HALF_BUILD") is None
FULL = ALWAYS + ("kOfMvHints",)
jobs = [(n, s, d, i, sm, v, h) for n, s, d, i, sm in passes for v in (0, 1) for h in ((0, 1) if HALVES and not n.startswith(FULL) else (0,))]
os.chdir(core)
with cf.ThreadPoolExecutor() as ex:
    built = [b for b in ex.map(build, jobs) if b]
names = {b[0] for b in built}
for n, why in sorted(HALF_FAILED):
    print(f"{n}: no half variant: {' '.join(why)}")

# The network's D3D12 kernels, one per layer shape: K, stride, input words of both sources, output channels, resize, per-channel
# rescale, table, output into an image (model_layers prints each layer's).
LAYERS = [(3, 2, 4, 0, 16, 0, 0, 0, 0), (5, 1, 4, 0, 16, 0, 0, 0, 0), (3, 1, 4, 0, 16, 0, 0, 0, 0), (5, 2, 4, 0, 16, 0, 0, 0, 0),
          (7, 1, 4, 0, 16, 0, 0, 0, 0), (1, 1, 4, 0, 16, 0, 0, 0, 0), (1, 1, 4, 4, 32, 0, 0, 0, 0), (1, 1, 4, 8, 48, 0, 0, 0, 0),
          (1, 1, 4, 12, 16, 0, 0, 0, 0), (3, 1, 4, 0, 16, 1, 0, 0, 0), (3, 1, 4, 4, 16, 0, 0, 0, 0), (3, 1, 4, 0, 1, 0, 0, 1, 0),
          (5, 1, 4, 0, 4, 0, 0, 0, 0)]


def conv(job):
    l, dot4, wave32 = job
    k, s, i0, i1, oc, rs, pc, tb, im = l
    n = "kConv_" + "_".join(map(str, l)) + ("_dot4" if dot4 else "")
    px = 4 if s == 1 else 2
    ocb = min(16, (oc + 3) & ~3)
    gy = 4 if wave32 else 8
    if wave32:
        px, ocb = 2, min(32, (oc + 3) & ~3)
        n += "_wave32"
    d = dict(K=k, STRIDE=s, IC0=i0, IC1=i1, OC=oc, OCB=ocb, RESIZE=rs, PERCH=pc, TABLE=tb, IMAGE=im,
             DOT4=dot4, PX=px, GX=8, GY=gy, WAVE32=wave32)
    b = os.path.join(out, n + ".dxil")
    run([DXC, "-nologo", "-T", "cs_6_6" if wave32 else "cs_6_4" if dot4 else "cs_6_0", "-E", "main", "-O3", *[f"-D{a}={v}" for a, v in d.items()],
         os.path.join("ml", "conv2d.hlsl"), "-Fo", b])
    return l, dot4, wave32, px, ocb, gy, n, open(b, "rb").read()


conv_jobs = [(l, d, wave32) for l in LAYERS for d, wave32 in ((0, 0), (1, 0), (1, 1))]
# The 2× nearest resize with offset -1 is floor(x/2), after edge clamping.
conv_jobs.extend((l[:5] + (2,) + l[6:], 1, 1) for l in LAYERS if l[5] == 1)
# The blend and gate heads can write RGBA8_UINT views of the sampled textures on D3D12.
conv_jobs.extend((l[:-1] + (1,), 1, 1) for l in LAYERS if l[4] in (1, 4))
with cf.ThreadPoolExecutor() as ex:
    convs = list(ex.map(conv, conv_jobs))

def arr(b):
    b = b + b"\0" * (-len(b) % 4)
    return ",".join(str(int.from_bytes(b[i:i + 4], "little")) for i in range(0, len(b), 4))


tmp = os.path.join(out, "nfrux_shaders.h.tmp")
with open(tmp, "w") as f:
    f.write("// Generated by tools/build_shaders.py.\n#pragma once\n#include \"rhi.h\"\nnamespace nfrux::shaders {\n")
    for n, spv, dxil, binds, sm in sorted(built, key=lambda b: not b[0].endswith("H")):  # the half variants first: the passes point at them
        base = n[:-1] if n.endswith("H") and n[:-1] in names else n
        half = f"&{n}H" if n + "H" in names else "nullptr"
        f.write(f"inline constexpr uint32_t {n}_spv[]={{{arr(spv)}}};\ninline constexpr uint32_t {n}_dxil[]={{{arr(dxil)}}};\n")
        f.write(f"inline constexpr ShaderBinding {n}_b[]={{" + ",".join(f"{{{b},BindKind::{k}}}" for b, k in binds) + "};\n")
        f.write(f'inline constexpr Shader {n}{{"{base}",{n}_spv,{len(spv)},{n}_dxil,{len(dxil)},{n}_b,{len(binds)},{sm},{half}}};\n')
    f.write("struct ConvShader { int32_t key[9]; bool dot4, wave32; uint32_t px, ocb, gy; const uint32_t* dxil; size_t bytes; };\n")
    for l, d, wave32, px, ocb, gy, n, b in convs:
        f.write(f"inline constexpr uint32_t {n}[]={{{arr(b)}}};\n")
    f.write("inline constexpr ConvShader kConvs[]={" + ",".join(
        "{{" + ",".join(map(str, l)) + f"}},{'true' if d else 'false'},{'true' if wave32 else 'false'},{px},{ocb},{gy},{n},{len(b)}}}" for l, d, wave32, px, ocb, gy, n, b in convs) + "};\n")
    f.write("}\n")
os.replace(tmp, os.path.join(out, "nfrux_shaders.h"))
KERNELS = {"scalar": ["-DML_PATH_SCALAR=1"], "dot4": ["-DML_PATH_DOT4=1"], "dot4_tiled": ["-DML_PATH_DOT4=1", "-DML_DOT4_TILED=1"],
           "dot4_tiled_img": ["-DML_PATH_DOT4=1", "-DML_DOT4_TILED=1", "-DML_DST_IMAGE=1"], "dot4_chain": ["-DML_PATH_DOT4=1", "-DML_DOT4_CHAIN=1"],
           "coopmat_int8": ["-DML_PATH_COOPMAT=1", "-DML_MAT_INT8=1"], "coopmat_fp16": ["-DML_PATH_COOPMAT=1", "-DML_MAT_FP16=1"],
           "coopmat_bf16": ["-DML_PATH_COOPMAT=1", "-DML_MAT_BF16=1"]}
for n, d in KERNELS.items():
    run([GLSLANG, "-V", "--target-env", "vulkan1.2", "-S", "comp", *d, "--vn", "ffx_ml_conv2d_" + n,
         "-o", os.path.join(out, f"ffx_ml_conv2d_{n}_spv.h"), os.path.join("ml", "conv2d.comp")])
print(f"{len(built)} shaders ({sum(n.endswith('H') and n[:-1] in names for n in names)} in half precision),{os.path.getsize(os.path.join(out, 'nfrux_shaders.h')) >> 10} KB")
