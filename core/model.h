// The embedded network and its description for a size. SPDX-License-Identifier: MIT
#pragma once
#include "ml/vulkan_network.h"
namespace nfrux
{
constexpr uint32_t kInputChannels = 16;  // Arm's NFRU v2: 16 int8 channels a pixel (core/model)
struct ModelBindings { uint32_t input, params, gate; };
ModelBindings     GetModelBindings();
ffx_ml::GraphDesc DescribeModel(uint32_t width, uint32_t height);
}