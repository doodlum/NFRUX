// One int8 convolution layer of the network (CONV2D + RESCALE, + TABLE) for D3D12. It matches the integer Vulkan kernels.
// Compiled per layer shape (tools/build_shaders.py), with packed dot products (shader model 6.4) and without (6.0).
// SPDX-License-Identifier: MIT
// K, STRIDE, IC0 / IC1 (words per pixel of the two sources), OC, OCB (channels a thread makes), RESIZE (source 0 nearest
// resized, or 2 for exact floor(x/2)), PERCH, TABLE, IMAGE (the output stored as RGBA8_UINT texels), DOT4
cbuffer Layer : register(b0)
{
    int2 gIn;       // w, h of the convolution's input
    int2 gOut;
    int2 gS0;       // source 0's stored w, h
    int2 gPad;      // left, top
    int4 gScale;    // resize: y_n, y_d, x_n, x_d
    int2 gOffset;   // resize: y, x
    int  gOutZp;
    int  gInZp;
    uint gOutStrideWords;
    uint gOutRowWords;
};
ByteAddressBuffer   gSrc0 : register(t0);
ByteAddressBuffer   gSrc1 : register(t1);
ByteAddressBuffer   gWeights : register(t2);  // [ocBlock][tap][icWord][OCB] packed int8
ByteAddressBuffer   gParams : register(t3);   // [bias][multiplier][shift][table][FP32 factors]
#if IMAGE
RWTexture2D<uint4>  gDst : register(u0);
#else
RWByteAddressBuffer gDst : register(u0);
#endif

#define ICW (IC0 + IC1)
#define PSTRIDE ((OC + 3) & ~3)
#define COLS ((PX - 1) * STRIDE + K)
#define VECTOR_OUTPUT (WAVE32 && !IMAGE && OC % 16 == 0 && OCB % 16 == 0)

int Dot(uint a, uint b, int acc)
{
#if DOT4
    return dot4add_i8packed(a, b, acc);
#else
    const int4 x = int4(a << 24, a << 16, a << 8, a) >> 24, y = int4(b << 24, b << 16, b << 8, b) >> 24;
    return acc + x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
#endif
}

int Nearest(int v, int n, int d, int offset, int size)
{
#if WAVE32
    if (n == 4 && d == 2)
        return clamp((v * 2 + offset + 2) >> 2, 0, size - 1);
    if (n == 2 && d == 1)
        return clamp((v + offset + 1) >> 1, 0, size - 1);
#endif
    const int y = v * d + offset;
    int iy = y / n;
    if (iy * n > y)
        iy--;
    return 2 * (y - iy * n) >= n ? min(iy + 1, size - 1) : max(iy, 0);
}

// Signed 32 x 32 -> 64 from 16-bit halves (no Int64ShaderOps).
void MulWide(int a, int b, out uint hi, out uint lo)
{
    const uint ua = uint(a), ub = uint(b);
    const uint al = ua & 0xffff, ah = ua >> 16, bl = ub & 0xffff, bh = ub >> 16;
    const uint ll = al * bl, lh = al * bh, hl = ah * bl, hh = ah * bh;
    const uint mid = (ll >> 16) + (lh & 0xffff) + (hl & 0xffff);
    lo = (ll & 0xffff) | (mid << 16);
    hi = hh + (lh >> 16) + (hl >> 16) + (mid >> 16);
    if (a < 0) hi -= ub;
    if (b < 0) hi -= ua;
}

int RequantizeClamped(int acc, uint p)
{
    const int  mul = asint(gParams.Load((PSTRIDE + p) * 4));
    const int  shift = asint(gParams.Load((2 * PSTRIDE + p) * 4));
    uint hi, lo;
    MulWide(acc, mul, hi, lo);
    int r;
#if WAVE32
    // At shifts of 33 or more the rounding bit is in the high word.
    if (shift >= 33)
        r = int(hi + (1u << (shift - 33))) >> (shift - 32);
    else
#endif
    {
        const uint rlo = shift - 1 < 32 ? 1u << (shift - 1) : 0u, rhi = shift - 1 < 32 ? 0u : 1u << (shift - 33);
        const uint sum = lo + rlo;
        hi += rhi + (sum < lo ? 1u : 0u);
        r = shift >= 32 ? int(hi) >> (shift - 32) : int((sum >> shift) | (hi << (32 - shift)));
    }
    return clamp(r + gOutZp, -128, 127);
}

int Epilogue(int acc, uint oc)
{
    const uint p = PERCH ? oc : 0;
    int v;
#if WAVE32
    // For |biased| <= 257 the FP32 conversion, multiplication, and addition together
    // can move the rounding boundary by less than 2^-12. Use the integer path near it.
    // Larger values saturate if the exact result and its zero-point addition fit in int32.
    // Keep a 1024-unit margin below 2^31 for FP32 error and the zero point.
    const float factor = asfloat(gParams.Load((3 * PSTRIDE + 64 + p) * 4));
    const float biased = mad(float(acc), factor, 0.5);
    const float fraction = frac(biased);
    const float margin = 1.0 / 4096.0;
    const float magnitude = abs(biased);
    [branch] if (gOutZp >= -128 && gOutZp <= 127 &&
                ((magnitude > 257.0 && magnitude < 2147482624.0) ||
                 (fraction > margin && fraction < 1.0 - margin)))
        v = clamp(int(floor(clamp(biased, -257.0, 257.0))) + gOutZp, -128, 127);
    else
#endif
        v = RequantizeClamped(acc, p);
#if TABLE
    const uint i = uint(v + 128);
    v = int(gParams.Load((3 * PSTRIDE) * 4 + (i & ~3u)) << (24 - 8 * (i & 3))) >> 24;
#endif
    return v;
}

void Accumulate(uint x[COLS], uint weightBase, inout int acc[PX * OCB])
{
    [unroll] for (int kx = 0; kx < K; ++kx)
    {
        const uint wb = weightBase + kx * ICW * OCB * 4;
        [unroll] for (int q = 0; q < OCB; q += 4)
        {
            const uint4 wv = gWeights.Load4(wb + q * 4);
            [unroll] for (int p = 0; p < PX; ++p)
            {
                const uint xv = x[p * STRIDE + kx];
                acc[p * OCB + q + 0] = Dot(xv, wv.x, acc[p * OCB + q + 0]);
                acc[p * OCB + q + 1] = Dot(xv, wv.y, acc[p * OCB + q + 1]);
                acc[p * OCB + q + 2] = Dot(xv, wv.z, acc[p * OCB + q + 2]);
                acc[p * OCB + q + 3] = Dot(xv, wv.w, acc[p * OCB + q + 3]);
            }
        }
    }
}

void Convolve(int ox0, int oy, uint block, uint zp, bool padding, inout int acc[PX * OCB])
{
    [loop] for (int ky = 0; ky < K; ++ky)
    {
        const int vy = oy * STRIDE - gPad.y + ky;
        uint base0[COLS], base1[COLS];
        bool ok[COLS];
        [unroll] for (int j = 0; j < COLS; ++j)
        {
            const int vx = ox0 * STRIDE - gPad.x + j;
            ok[j] = !padding || (vx >= 0 && vx < gIn.x && vy >= 0 && vy < gIn.y);
            const int cx = padding ? clamp(vx, 0, gIn.x - 1) : vx, cy = padding ? clamp(vy, 0, gIn.y - 1) : vy;
#if RESIZE == 2
            const int sx = min(cx >> 1, gS0.x - 1), sy = min(cy >> 1, gS0.y - 1);
#elif RESIZE
            const int sx = Nearest(cx, gScale.z, gScale.w, gOffset.y, gS0.x), sy = Nearest(cy, gScale.x, gScale.y, gOffset.x, gS0.y);
#else
            const int sx = cx, sy = cy;
#endif
            base0[j] = uint(sy * gS0.x + sx) * IC0 * 4;
            base1[j] = uint(cy * gIn.x + cx) * IC1 * 4;
        }
#if WAVE32 && IC1 == 0 && (IC0 == 4 || IC0 == 5)
        // The channels of one pixel are contiguous. Load four packed words together.
        uint4 plane[COLS];
        [unroll] for (int j = 0; j < COLS; ++j)
            plane[j] = ok[j] ? gSrc0.Load4(base0[j]) : zp.xxxx;
        const uint rowWeights = ((block * K * K + ky * K) * ICW) * OCB * 4;
        [unroll] for (int w = 0; w < 4; ++w)
        {
            uint x[COLS];
            [unroll] for (int j = 0; j < COLS; ++j)
                x[j] = plane[j][w];
            Accumulate(x, rowWeights + w * OCB * 4, acc);
        }
#if IC0 == 5
        uint tail[COLS];
        [unroll] for (int j = 0; j < COLS; ++j)
            tail[j] = ok[j] ? gSrc0.Load(base0[j] + 16) : zp;
        Accumulate(tail, rowWeights + 16 * OCB, acc);
#endif
#elif WAVE32
        // Unroll the source choice for concatenated tensors. Issue the next word's loads before the current dot products.
        [unroll] for (int src = 0; src < (IC1 > 0 ? 2 : 1); ++src)
        {
            const int words = src == 0 ? IC0 : IC1;
            const int start = src == 0 ? 0 : IC0;
            uint next[COLS];
            [unroll] for (int j = 0; j < COLS; ++j)
                next[j] = src == 0 ? gSrc0.Load(base0[j]) : gSrc1.Load(base1[j]);
            [loop] for (int w = 0; w < words; ++w)
            {
                uint x[COLS];
                const int offset = min(w + 1, words - 1) * 4;
                [unroll] for (int j = 0; j < COLS; ++j)
                {
                    x[j] = ok[j] ? next[j] : zp;
                    next[j] = src == 0 ? gSrc0.Load(base0[j] + offset) : gSrc1.Load(base1[j] + offset);
                }
                const uint weightBase = ((block * K * K + ky * K) * ICW + start + w) * OCB * 4;
                Accumulate(x, weightBase, acc);
            }
        }
#else
        [loop] for (int w = 0; w < ICW; ++w)
        {
            uint x[COLS];
            [unroll] for (int j = 0; j < COLS; ++j)
            {
#if IC1 > 0
                [branch] if (w < IC0) x[j] = gSrc0.Load(base0[j] + w * 4);
                else x[j] = gSrc1.Load(base1[j] + (w - IC0) * 4);
#else
                x[j] = gSrc0.Load(base0[j] + w * 4);
#endif
                x[j] = ok[j] ? x[j] : zp;
            }
            const uint weightBase = ((block * K * K + ky * K) * ICW + w) * OCB * 4;
            Accumulate(x, weightBase, acc);
        }
#endif
    }
}

#if WAVE32
[WaveSize(32)]
#endif
[numthreads(GX, GY, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID)
{
    const int ox0 = int(id.x) * PX, oy = int(id.y);
    if (oy >= gOut.y || ox0 >= gOut.x)
        return;
    const uint block = group.z;
    const uint zp    = uint(gInZp & 0xff) * 0x01010101u;
    int acc[PX * OCB];
#if WAVE32
    [unroll] for (int i = 0; i < PX * OCB; ++i)
        acc[i] = 0;
#else
    {
        [unroll] for (int p = 0; p < PX; ++p)
            [unroll] for (int o = 0; o < OCB; ++o)
            {
                const uint oc  = block * OCB + o;
                acc[p * OCB + o] = oc < OC ? asint(gParams.Load(oc * 4)) : 0;
            }
    }
#endif
#if WAVE32 && K > 1
    // The full workgroup takes the same path. Interior tiles need no per-tap
    // bounds checks or padding values, including in the last lane of the wave.
    const int2 firstTap = int2(group.xy) * int2(GX * PX, GY) * STRIDE - gPad;
    const int2 lastTap = firstTap + int2(GX * PX - 1, GY - 1) * STRIDE + K - 1;
    [branch] if (all(firstTap >= 0) && all(lastTap < gIn))
        Convolve(ox0, oy, block, zp, false, acc);
    else
#endif
        Convolve(ox0, oy, block, zp, true, acc);

    [unroll] for (int p = 0; p < PX; ++p)
    {
        const int ox = ox0 + p;
        if (ox >= gOut.x)
            break;
#if VECTOR_OUTPUT
        uint packedChannels[OCB / 4];
#endif
        [unroll] for (int q = 0; q < OCB; q += 4)
        {
#if IMAGE
            uint4 pixel = 0;
#else
            uint packed = 0;
#endif
            [unroll] for (int j = 0; j < 4; ++j)
            {
                const uint oc = block * OCB + q + j;
                if (oc < OC)
                {
                    int sum = acc[p * OCB + q + j];
#if WAVE32
                    sum += asint(gParams.Load(oc * 4));
#endif
                    const uint component = uint(Epilogue(sum, oc) & 0xff);
#if IMAGE
                    pixel[j] = component;
#else
                    packed |= component << (8 * j);
#endif
                }
            }
#if VECTOR_OUTPUT
            packedChannels[q / 4] = packed;
#elif IMAGE
            gDst[uint2(ox, oy)] = pixel;
#else
#if PSTRIDE % OCB != 0
            if (block * OCB + q >= PSTRIDE) continue;
#endif
            gDst.Store((oy * gOutRowWords + ox * gOutStrideWords + (block * OCB + q) / 4) * 4, packed);
#endif
        }
#if VECTOR_OUTPUT
        [unroll] for (int i = 0; i < OCB / 4; i += 4)
            if (block * OCB + i * 4 < OC)
                gDst.Store4((oy * gOutRowWords + ox * gOutStrideWords + block * (OCB / 4) + i) * 4,
                            uint4(packedChannels[i], packedChannels[i + 1], packedChannels[i + 2], packedChannels[i + 3]));
#endif
    }
}
