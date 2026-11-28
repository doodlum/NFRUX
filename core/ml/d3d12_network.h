// The network on D3D12 compute (conv2d.hlsl), exact integer results. SPDX-License-Identifier: MIT
#pragma once
#include "tosa_graph.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace nfrux
{
class D3D12Graph
{
public:
    // One cache per D3D12 device. Graphs keep their own references to the objects they record.
    class Pipelines
    {
        friend class D3D12Graph;
        Microsoft::WRL::ComPtr<ID3D12RootSignature> bufferRoot, imageRoot;
        std::map<const uint32_t*, Microsoft::WRL::ComPtr<ID3D12PipelineState>> states;
    };

    // dot4: packed dot products (shader model 6.4), else shader model 6.0 integers. Null (and error) when a layer is
    // outside what the kernels implement.
    static std::unique_ptr<D3D12Graph> Create(ID3D12Device* device, const ffx_ml::GraphDesc& desc, bool dot4, std::string* error,
                                              bool wave32 = false, Pipelines* shared = nullptr);
    static bool SupportsWave32(ID3D12Device* device);

    // Tight NHWC int8 input and four-channel buffer outputs. The input is in a shader-readable state.
    // Buffer outputs are in UNORDERED_ACCESS before and after.
    void Record(ID3D12GraphicsCommandList* list, D3D12_GPU_VIRTUAL_ADDRESS input, ID3D12Resource* const* outputs, uint32_t outputPitch = 0) const;  // outputPitch: bytes a row of the outputs (0: tight)
    // Several graphs of the same network (a batch's timesteps), layer by layer: each layer's barriers for all of them at once, then
    // their dispatches side by side. Image outputs use an RGBA8_UINT table in the caller's bound heap
    // for the graph's external outputs. The images must be in UNORDERED_ACCESS.
    static void RecordBatch(ID3D12GraphicsCommandList* list, const D3D12Graph* const* graphs, const D3D12_GPU_VIRTUAL_ADDRESS* inputs,
                            ID3D12Resource* const* const* outputs, uint32_t count, uint32_t outputPitch = 0,
                            const std::array<D3D12_GPU_DESCRIPTOR_HANDLE, 2>* imageOutputs = nullptr);
    // Weights: uploaded by the first recording (the upload buffer lives as long as the graph).
    uint32_t                      outputCount() const { return uint32_t(m_outputBindings.size()); }
    uint32_t                      outputBinding(uint32_t i) const { return m_outputBindings[i]; }

private:
    struct Layer
    {
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
        uint32_t constants[20];
        uint64_t weights, params;
        int32_t  src[2], dst;  // internal tensor index; -1 the input; -(2 + i) output i
        uint32_t groups[3];
        bool image;
    };
    Microsoft::WRL::ComPtr<ID3D12RootSignature>         m_root, m_imageRoot;
    Microsoft::WRL::ComPtr<ID3D12Resource>              m_constants, m_upload;
    std::vector<Microsoft::WRL::ComPtr<ID3D12Resource>> m_tensors;
    std::vector<Layer>                                  m_layers;
    std::vector<uint32_t>                               m_outputBindings;
    mutable bool                                        m_uploaded = false;
};
}  // namespace nfrux
