// SPDX-License-Identifier: MIT
#version 450
#extension GL_EXT_samplerless_texture_functions : require

layout(set = 0, binding = 0) uniform texture2D depthLane;
layout(set = 0, binding = 1, r8) uniform writeonly image2D offsets;
layout(set = 0, binding = 1000) uniform sampler pointClamp;
// Centre first, then the neighbours in preprocess's strict tie-breaking order.
const ivec2 neighbours[8] = {ivec2(1, 0), ivec2(0, 1), ivec2(0, -1), ivec2(-1, 0),
                            ivec2(-1, 1), ivec2(1, 1), ivec2(-1, -1), ivec2(1, -1)};

layout(local_size_x = 16, local_size_y = 8) in;
void main()
{
    const ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    const ivec2 size = textureSize(depthLane, 0);
    if (any(greaterThanEqual(p, size))) return;
    const ivec2 lo = max(p - 1, ivec2(0));
    const ivec2 hi = min(p + 1, size - 1);
    const vec4 a = textureGather(sampler2D(depthLane, pointClamp), vec2(p) / vec2(size));
    const vec4 b = textureGather(sampler2D(depthLane, pointClamp), vec2(p + 1) / vec2(size));
    const float d[8] = {b.z, b.x, a.z, a.x, texelFetch(depthLane, ivec2(lo.x, hi.y), 0).x,
                        b.y, a.w, texelFetch(depthLane, ivec2(hi.x, lo.y), 0).x};
    float best = texelFetch(depthLane, p, 0).x;
    int offsetCode = 5;  // (0, 0), with an offset of one in each 2-bit component
    for (int i = 0; i < 8; ++i)
    {
        const ivec2 offset = neighbours[i];
        const ivec2 q = p + offset;
#if FFX_ARM_FRAMEINTERPOLATION_OPTION_INVERTED_DEPTH
        const bool closer = d[i] > best;
#else
        const bool closer = d[i] < best;
#endif
        if (closer && all(greaterThanEqual(q, ivec2(0))) && all(lessThan(q, size)))
        {
            best = d[i];
            offsetCode = (offset.x + 1) | ((offset.y + 1) << 2);
        }
    }
    imageStore(offsets, p, vec4(float(offsetCode) / 255.0));
}
