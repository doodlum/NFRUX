// Byte q at texel q of a 256 x 1 R8 image, stored as the flow's warp stored its texels (before 2026-11-29 a pass of its own that
// wrote an R8 image, now inside ffx_opticalflow_arm_match.glsl): the match reads each warped byte here, as it read that image.
// SPDX-License-Identifier: MIT
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0, r8) uniform writeonly image2D unorm8;
void main()
{
    const uint q = gl_GlobalInvocationID.x;
    imageStore(unorm8, ivec2(q, 0), vec4(float(q) / 255.0f, 0.0f, 0.0f, 0.0f));
}
