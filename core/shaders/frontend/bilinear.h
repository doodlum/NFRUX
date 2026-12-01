// Bilinear filtering inside a region of an image, its edges clamped, by the GPU's filter: the position is clamped to the region's
// texel centres, so the region's neighbours never leak in. SPDX-License-Identifier: MIT
layout(set = 0, binding = 1001) uniform sampler s_BilinearClamp;  // the device's linear, clamp-to-edge sampler (rhi_nri.cpp)
vec4 Bilinear(texture2D t, ivec2 base, ivec2 size, vec2 uv)
{
    const vec2 p = clamp(uv * vec2(size), vec2(0.5), vec2(size) - 0.5) + vec2(base);
    return textureLod(sampler2D(t, s_BilinearClamp), p / vec2(textureSize(t, 0)), 0.0);
}
