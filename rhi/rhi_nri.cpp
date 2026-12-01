// NFRUX's rhi on NVIDIA's NRI: one implementation for D3D12 and Vulkan, on the host's device and command buffer. Barriers,
// descriptor recycling and completion tokens are here; the network goes through native handles. SPDX-License-Identifier: MIT
#include "rhi_nri.h"

#include "cuda_vulkan.h"
#include "d3d12_network.h"
#include "log.h"
#include "marker.h"
#include "model.h"
#include "rungs.h"

#include <d3d12.h>
#include <dxgi1_4.h>
#include <vulkan/vulkan.h>

#include <NRI.h>
#include <Extensions/NRIHelper.h>
#include <Extensions/NRIWrapperD3D12.h>
#include <Extensions/NRIWrapperVK.h>

#include <algorithm>
#include <cassert>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>

namespace nfrux
{
namespace
{
thread_local bool t_recording = false;
}  // namespace
void LogBarriers(ID3D12GraphicsCommandList* list);
namespace
{
constexpr uint32_t kSlots = 32, kSets = 160, kConstants = 512, kConstantStride = 512;
#define NRI_OK(x) ((x) == nri::Result::SUCCESS)

nri::Format ToNri(Format f)
{
    switch (f)
    {
    case Format::R8Unorm: return nri::Format::R8_UNORM;
    case Format::RG16Float: return nri::Format::RG16_SFLOAT;
    case Format::R32Float: return nri::Format::R32_SFLOAT;
    case Format::R32Uint: return nri::Format::R32_UINT;
    case Format::RGBA8Unorm: return nri::Format::RGBA8_UNORM;
    case Format::RGBA8Snorm: return nri::Format::RGBA8_SNORM;
    case Format::BGRA8Unorm: return nri::Format::BGRA8_UNORM;
    case Format::RGBA16Float: return nri::Format::RGBA16_SFLOAT;
    case Format::RGB10A2Unorm: return nri::Format::R10_G10_B10_A2_UNORM;
    case Format::RG11B10Float: return nri::Format::R11_G11_B10_UFLOAT;
    default: return nri::Format::UNKNOWN;
    }
}
bool IsDepth(nri::Format f)
{
    return f == nri::Format::D16_UNORM || f == nri::Format::D24_UNORM_S8_UINT || f == nri::Format::D32_SFLOAT || f == nri::Format::D32_SFLOAT_S8_UINT;
}

const nri::AccessLayoutStage kSrv = {nri::AccessBits::SHADER_RESOURCE, nri::Layout::SHADER_RESOURCE, nri::StageBits::COMPUTE_SHADER};
const nri::AccessLayoutStage kUav = {nri::AccessBits::SHADER_RESOURCE_STORAGE, nri::Layout::SHADER_RESOURCE_STORAGE, nri::StageBits::COMPUTE_SHADER};
const nri::AccessLayoutStage kSrc = {nri::AccessBits::COPY_SOURCE, nri::Layout::COPY_SOURCE, nri::StageBits::COPY};
const nri::AccessLayoutStage kDst = {nri::AccessBits::COPY_DESTINATION, nri::Layout::COPY_DESTINATION, nri::StageBits::COPY};
// The host's images, in and out (DLSS-FG Programming Guide, section 6): D3D12 inputs NON_PIXEL_SHADER_RESOURCE, outputs UNORDERED_ACCESS. Vulkan GENERAL, or
// SHADER_READ_ONLY_OPTIMAL for an input the host declares not read-write.
const nri::AccessLayoutStage kHostVkRead = {nri::AccessBits::SHADER_RESOURCE, nri::Layout::SHADER_RESOURCE, nri::StageBits::ALL};
const nri::AccessLayoutStage kHostVk = {nri::AccessBits::SHADER_RESOURCE | nri::AccessBits::SHADER_RESOURCE_STORAGE | nri::AccessBits::COPY_SOURCE | nri::AccessBits::COPY_DESTINATION,
                                        nri::Layout::GENERAL, nri::StageBits::ALL};
bool Same(const nri::AccessLayoutStage& a, const nri::AccessLayoutStage& b) { return a.access == b.access && a.layout == b.layout; }

class DevN;
struct TexN : Texture
{
    DevN*           dev = nullptr;
    nri::Texture*   tex = nullptr;
    nri::Descriptor *srv = nullptr, *uav = nullptr;
    nri::PlaneBits  planes = nri::PlaneBits::ALL;
    uint64_t        native = 0;
    mutable nri::AccessLayoutStage state = {nri::AccessBits::NONE, nri::Layout::UNDEFINED, nri::StageBits::ALL};
    mutable uint32_t group = 0, dispatch = 0;  // the dispatch group and the dispatch that last bound it (DevN::Drain)
    mutable bool     groupWrite = false;      // bound for writing in that group
    ~TexN() override;
};
struct BufN : Buffer
{
    DevN*            dev = nullptr;
    nri::Buffer*     buf = nullptr;
    nri::Descriptor *srv = nullptr, *uav = nullptr;
    mutable nri::AccessStage state = {nri::AccessBits::NONE, nri::StageBits::NONE};
    mutable uint32_t group = 0, dispatch = 0;
    mutable bool     groupWrite = false;
    ~BufN() override;
};
// A pipeline layout and the passes that use it (DevN::CreatePasses), with the descriptor set the last of their dispatches made.
struct LayoutN
{
    DevN*                      dev = nullptr;
    nri::PipelineLayout*       layout = nullptr;
    std::vector<ShaderBinding> all;       // the union of the passes' bindings (no push constants), in the set's range order
    uint32_t                   pushBytes = 0;
    nri::DescriptorSet*        set = nullptr;  // the last set made, in recording `value`
    uint32_t                   value = 0;
    struct Saved { uint32_t binding; const void* resource; bool asUint; size_t size; };
    std::vector<Saved>         binds;     // what it was made from (constants: their bytes in `data`)
    std::vector<uint8_t>       data;
    ~LayoutN();
};
struct PassN : Pass
{
    DevN*                      dev = nullptr;
    std::string                name;
    std::vector<ShaderBinding> bindings;  // its own (barriers and dispatch groups)
    std::shared_ptr<LayoutN>   shared;
    nri::PipelineLayout*       layout = nullptr;
    nri::Pipeline*             pipeline = nullptr;
    ~PassN() override;
    bool Dispatch(const Bind* binds, uint32_t count, uint32_t gx, uint32_t gy, uint32_t gz) override;
};
struct NetN : Network
{
    std::unique_ptr<CudaVulkanGraph> cudaVk;
    CudaVulkanGraph::Buffer          cudaBuf[3];  // input, outputs: with addresses
    ~NetN() override
    {
        if (!cudaVk) return;
        in.reset(), out[0].reset(), out[1].reset();
        for (auto& b : cudaBuf) cudaVk->Destroy(b);
    }
    std::unique_ptr<D3D12Graph>    d3d;
    std::unique_ptr<CudaGraph>     cuda;
    std::unique_ptr<ffx_ml::Graph> vk;
    std::unique_ptr<BufN>          in, out[2];  // params, gate
    std::unique_ptr<TexN>          tex[2];
    bool                           directParams = false;  // the Vulkan graph writes both output textures
    uint32_t                       width = 0;  // the input's; the self-check's is 64
    uint32_t                       pitch = 0, order[2] = {0, 1};  // D3D12: which of out[] the graph's output i is
    Rung                           rung = Rung::Scalar;           // what it runs on
};

class DevN : public Device
{
public:
    nri::Device*            dev = nullptr;
    nri::CoreInterface      n = {};
    nri::WrapperVKInterface nvk = {};
    nri::WrapperD3D12Interface nd3 = {};
    ID3D12Device*           d3d = nullptr;
    VulkanHost              vk;
    bool                    isVk = false;
    Caps                    c;
    nri::Descriptor*        samplers[4] = {};
    nri::DescriptorPool*    pools[kSlots] = {};
    // Two output views per network. Slot ownership also covers the descriptors
    // copied for startup self-checks and the rung trials.
    static constexpr uint32_t kImageDescriptors = 2 * kConstants;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> imageHeap;
    uint32_t imageDescriptorsUsed = 0, imageDescriptorSize = 0;
    bool descriptorPoolReady = false;
    nri::Buffer *           constants = nullptr, *tokenUp = nullptr, *tokenBack = nullptr, *ones = nullptr;
    uint64_t                onesSize = 0;
    std::vector<nri::Buffer*> old;
    std::vector<nri::Descriptor*> cbv;
    uint8_t*                map = nullptr;
    uint32_t*               tokenUpMap = nullptr;
    volatile uint32_t*      tokens = nullptr;
    uint32_t                slotValue[kSlots] = {}, next = 0, slot = 0, usedConstants = 0;
    nri::CommandBuffer*     cmd = nullptr;
    void*                   nativeCmd = nullptr;
    bool                    stalled = false;
    std::vector<std::unique_ptr<TexN>> wrapped;
    std::vector<nri::AccessLayoutStage> wrappedHome;
    std::vector<D3D12_RESOURCE_BARRIER> hostBack;  // host inputs that arrived in another state than the guide's: back to it at the end
    std::vector<nri::TextureBarrierDesc> tb;
    std::vector<nri::BufferBarrierDesc>  bb;
    std::vector<const BufN*>             used;  // buffers touched by this recording
    struct Retired { std::vector<std::unique_ptr<TexN>> t; nri::CommandBuffer* cmd; uint32_t slot, value; };
    std::vector<Retired>    retired;
    struct Read { nri::Buffer* buf; std::shared_ptr<std::vector<uint8_t>> out; uint32_t pitch, row, rows, slot, value; uint64_t size; };
    std::vector<Read>       reads;
    std::vector<std::pair<uint64_t, nri::Buffer*>> freeReads;  // small ones, kept
    std::vector<std::pair<uint32_t, nri::Buffer*>> dying;      // the recording they were finished in; destroyed 16 later

    ~DevN() override
    {
        for (auto& [name, t] : times) std::sort(t.begin(), t.end()), Log("gpu %-44s %.4f ms median, %.4f 10th percentile, of %zu", name.c_str(), t[t.size() / 2], t[t.size() / 10], t.size());
        if (marks) n.DestroyQueryPool(marks);
        if (markBack) n.DestroyBuffer(markBack);
        for (auto& r : retired) if (r.cmd) n.DestroyCommandBuffer(r.cmd);
        wrapped.clear(), retired.clear(), scratch.clear();
        if (trial && !Lost()) for (auto& m : trial->markers) MarkerOk(m);
        trial.reset(), trialOld.clear();
        if (timerPool) n.DestroyQueryPool(timerPool);
        if (timerBack) n.DestroyBuffer(timerBack);
        if (cudaState == 1 && !Lost()) MarkerOk(isVk ? cudaMarker : CudaRung());
        if (!matMarker.empty() && !Lost()) MarkerOk(matMarker);
        for (auto* x : cbv) n.DestroyDescriptor(x);
        for (auto* x : samplers) if (x) n.DestroyDescriptor(x);
        for (auto* x : pools) if (x) n.DestroyDescriptorPool(x);
        for (auto* x : {constants, tokenUp, tokenBack, ones}) if (x) n.DestroyBuffer(x);
        for (auto* x : old) n.DestroyBuffer(x);
        for (auto& x : reads) n.DestroyBuffer(x.buf);
        for (auto& x : freeReads) n.DestroyBuffer(x.second);
        for (auto& x : dying) n.DestroyBuffer(x.second);
        imageHeap.Reset();
        if (dev) nri::nriDestroyDevice(dev);
    }
    const Caps& caps() const override { return c; }
    static void NRI_CALL Message(nri::Message type, const char* file, uint32_t line, const char* message, void*)
    {
        if (type != nri::Message::INFO) Log("NRI: %s (%s:%u)", message, file, line);
    }

    nri::Buffer* Committed(uint64_t size, nri::MemoryLocation where, nri::BufferUsageBits usage, bool raw = false)
    {
        nri::BufferDesc d = {};
        d.size = (size + 255) & ~255ull, d.usage = usage, d.byteAddress = raw;
        nri::Buffer* b = nullptr;
        if (!NRI_OK(n.CreateCommittedBuffer(*dev, where, 0.0f, d, b))) return nullptr;
        if (Env("NFRUX_TEST_NAMES")) n.SetDebugName(b, "NFRUX buffer");
        return b;
    }
    bool Init()
    {
        if (!NRI_OK(nri::nriGetInterface(*dev, NRI_INTERFACE(nri::CoreInterface), &n))) return false;
        if (!(isVk ? NRI_OK(nri::nriGetInterface(*dev, NRI_INTERFACE(nri::WrapperVKInterface), &nvk))
                   : NRI_OK(nri::nriGetInterface(*dev, NRI_INTERFACE(nri::WrapperD3D12Interface), &nd3)))) return false;
        const nri::DeviceDesc& dd = n.GetDeviceDesc(*dev);
        c.name = dd.adapterDesc.name, c.vendorId = uint32_t(dd.adapterDesc.vendor), c.deviceId = dd.adapterDesc.deviceId;
        for (uint32_t i = 0; i < 4; ++i)
        {
            nri::SamplerDesc s = {};
            s.filters.min = s.filters.mag = i & 1 ? nri::Filter::LINEAR : nri::Filter::NEAREST;
            s.filters.mip = nri::Filter::NEAREST, s.mipMax = 1000.0f;
            s.addressModes.u = s.addressModes.v = s.addressModes.w = i < 2 ? nri::AddressMode::CLAMP_TO_EDGE : nri::AddressMode::CLAMP_TO_BORDER;
            if (!NRI_OK(n.CreateSampler(*dev, s, samplers[i]))) return false;
        }
        nri::DescriptorPoolDesc pd = {};
        pd.descriptorSetMaxNum = kSets, pd.samplerMaxNum = kSets * 4, pd.constantBufferMaxNum = kSets, pd.textureMaxNum = kSets * 8;
        pd.storageTextureMaxNum = kSets * 4, pd.structuredBufferMaxNum = kSets, pd.storageStructuredBufferMaxNum = kSets;
        for (auto& p : pools) if (!NRI_OK(n.CreateDescriptorPool(*dev, pd, p))) return false;
        constants = Committed(uint64_t(kSlots) * kConstants * kConstantStride, nri::MemoryLocation::HOST_UPLOAD, nri::BufferUsageBits::CONSTANT);
        tokenUp   = Committed(256, nri::MemoryLocation::HOST_UPLOAD, nri::BufferUsageBits::NONE);
        tokenBack = Committed(256, nri::MemoryLocation::HOST_READBACK, nri::BufferUsageBits::NONE);
        if (!constants || !tokenUp || !tokenBack) return false;
        map        = static_cast<uint8_t*>(n.MapBuffer(*constants, 0, nri::WHOLE_SIZE));
        tokenUpMap = static_cast<uint32_t*>(n.MapBuffer(*tokenUp, 0, nri::WHOLE_SIZE));
        tokens     = static_cast<uint32_t*>(n.MapBuffer(*tokenBack, 0, nri::WHOLE_SIZE));
        if (!map || !tokenUpMap || !tokens) return false;
        for (uint32_t i = 0; i < kSlots * kConstants; ++i)
        {
            nri::BufferViewDesc v = {};
            v.buffer = constants, v.type = nri::BufferView::CONSTANT_BUFFER, v.offset = uint64_t(i) * kConstantStride, v.size = kConstantStride;
            nri::Descriptor* d = nullptr;
            if (!NRI_OK(n.CreateBufferView(v, d))) return false;
            cbv.push_back(d);
        }
        return true;
    }
    bool d3dWave32 = false;
    D3D12Graph::Pipelines d3dPipelines;
    bool SteamDeck() const { return IsSteamDeckGpu(c.vendorId == uint32_t(nri::Vendor::AMD) ? c.deviceId : 0, c.name); }
    bool InitD3D12(ID3D12Device* device)
    {
        d3d = device;
        nri::DeviceCreationD3D12Desc d = {};
        d.d3d12Device = device, d.disableD3D12EnhancedBarriers = true, d.disableNVAPIInitialization = true;
        d.callbackInterface.MessageCallback = Message;
        d.enableNRIValidation = EnvFlag("NFRUX_VALIDATE", false);
        if (!NRI_OK(nri::nriCreateDeviceFromD3D12Device(d, dev)) || !Init()) return false;
        for (int m : {0x69, 0x68, 0x66, 0x64, 0x62, 0x60})
        {
            D3D12_FEATURE_DATA_SHADER_MODEL sm = {D3D_SHADER_MODEL(m)};
            if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)))) { c.shaderModel = uint32_t(sm.HighestShaderModel); break; }
        }
        LogD3D12Messages(device);
        D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4 = {};
        // Not on WARP (the software adapter, no game's GPU): Windows Server 2022's gives different frames from run to run in the half
        // passes (CI, 2026-12-01; a current WARP does not).
        c.native16Bit = c.shaderModel >= 0x62 && SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof(o4))) &&
                        o4.Native16BitShaderOpsSupported && c.name.find("Microsoft Basic Render") == std::string::npos;
        c.dot4 = c.shaderModel >= 0x64;
        d3dWave32 = c.dot4 && D3D12Graph::SupportsWave32(device);
        if (d3dWave32 && SteamDeck() && !EnvFlag("NFRUX_D3D12_PARAMS_COPY", false))
        {
            const D3D12_DESCRIPTOR_HEAP_DESC desc = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSlots * kImageDescriptors,
                                                    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
            if (SUCCEEDED(d3d->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&imageHeap))))
                imageDescriptorSize = d3d->GetDescriptorHandleIncrementSize(desc.Type);
        }
        c.cuda  = c.vendorId == uint32_t(nri::Vendor::NVIDIA) && GetModuleHandleA("nvapi64.dll");
        IDXGIFactory4* factory = nullptr;
        if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))))
        {
            IDXGIAdapter* adapter = nullptr;
            LARGE_INTEGER umd = {};
            if (SUCCEEDED(factory->EnumAdapterByLuid(device->GetAdapterLuid(), __uuidof(IDXGIAdapter), reinterpret_cast<void**>(&adapter))))
                adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd), adapter->Release();
            factory->Release();
            c.driverVersion = uint64_t(umd.QuadPart);
        }
        Log("D3D12 (NRI): %s, shader model %x, dot4 %d, 16-bit %d", c.name.c_str(), c.shaderModel, c.dot4, c.native16Bit);
        MakePlan();
        return c.shaderModel >= 0x60;
    }
    bool InitVulkan(const VulkanHost& h)
    {
        vk = h, isVk = true;
        // NFRUX's own storage images: each format must support storage on this GPU (the optional shaderStorageImageExtendedFormats only
        // guarantees the whole group; the formats themselves are allowed in shaders whatever it says). The host's outputs are its own.
        auto formatProps = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(h.gipa(h.instance, "vkGetPhysicalDeviceFormatProperties"));
        for (VkFormat f : {VK_FORMAT_R8_UNORM, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_UINT, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT})
        {
            VkFormatProperties p = {};
            if (formatProps) formatProps(h.physicalDevice, f, &p);
            if (!(p.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) return Log("Vulkan: format %d cannot be a storage image on this GPU", int(f)), false;
        }
        nri::DeviceCreationVKDesc d = {};
        d.vkInstance = h.instance, d.vkDevice = h.device, d.vkPhysicalDevice = h.physicalDevice, d.minorVersion = uint8_t(h.minorVersion);
        
        d.unknownFeatures = true;  // only what Vulkan 1.0 reports: the host's enabled set is not ours to assume
        d.vkExtensions.deviceExtensions = h.deviceExtensions, d.vkExtensions.deviceExtensionNum = h.deviceExtensionCount;
        d.callbackInterface.MessageCallback = Message;
        d.enableNRIValidation = EnvFlag("NFRUX_VALIDATE", false);
        if (!NRI_OK(nri::nriCreateDeviceFromVKDevice(d, dev)) || !Init()) return false;
        
        c.dot4 = (h.mlFeatures & ffx_ml::FEATURE_INTEGER_DOT_PRODUCT) != 0, c.cooperativeMatrix = (h.mlFeatures & ffx_ml::FEATURE_COOPERATIVE_MATRIX) != 0;
        const uint32_t f16 = ffx_ml::FEATURE_SHADER_FLOAT16 | ffx_ml::FEATURE_STORAGE_BUFFER_16BIT;  // what the half passes may declare
        c.native16Bit = (h.mlFeatures & f16) == f16;
        {
            VkPhysicalDeviceDriverProperties dp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
            VkPhysicalDeviceProperties2      p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &dp};
            if (auto get = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(h.gipa(h.instance, "vkGetPhysicalDeviceProperties2"))) get(h.physicalDevice, &p2);
            c.driverId = uint32_t(dp.driverID), c.driverVersion = p2.properties.driverVersion;
        }
        Log("Vulkan (NRI): %s, dot4 %d, cooperative matrix %d, 16-bit %d", c.name.c_str(), c.dot4, c.cooperativeMatrix, c.native16Bit);
        MakePlan();
        return true;
    }
    // The rung order for this GPU (rungs.h) and its key in the rung cache.
    RungPlan    plan;
    std::string cachePrefix;
    void MakePlan()
    {
        const Gpu g = GpuOf(c, isVk);
        plan = PlanFor(g), cachePrefix = CachePrefix(d3dWave32 ? "nfru-wave32" : "nfru", g, c.driverVersion);
        std::string o;
        for (Rung r : plan.order) o += std::string(o.empty() ? "" : ", ") + RungName(r);
        Log("rungs: %s, order %s%s%s", plan.arch, o.c_str(), plan.quirk ? "; quirk: " : "", plan.quirk ? plan.quirk : "");
    }

    // storeAs: the storage view's format, one of f's size (Vulkan images are made format-mutable by NRI); f when unknown.
    std::unique_ptr<TexN> MakeTex(nri::Format f, uint32_t w, uint32_t h, bool storage, nri::Format storeAs = nri::Format::UNKNOWN)
    {
        if (storeAs == nri::Format::UNKNOWN) storeAs = f;
        auto t = std::make_unique<TexN>();
        t->dev = this, t->width = w, t->height = h;
        nri::TextureDesc d = {};
        d.type = nri::TextureType::TEXTURE_2D, d.format = f, d.width = nri::Dim_t(w), d.height = nri::Dim_t(h), d.depth = d.mipNum = d.layerNum = 1, d.sampleNum = 1;
        d.usage = nri::TextureUsageBits::SHADER_RESOURCE;
        const bool uav = storage && (uint32_t(n.GetFormatSupport(*dev, storeAs)) & uint32_t(nri::FormatSupportBits::STORAGE_TEXTURE)) != 0;
        if (uav) d.usage |= nri::TextureUsageBits::SHADER_RESOURCE_STORAGE;
        if (!NRI_OK(n.CreateCommittedTexture(*dev, nri::MemoryLocation::DEVICE, 0.0f, d, t->tex))) return nullptr;
        if (Env("NFRUX_TEST_NAMES")) n.SetDebugName(t->tex, "NFRUX texture");
        return Views(*t, f, uav, storeAs) ? std::move(t) : nullptr;
    }
    bool Views(TexN& t, nri::Format f, bool storage, nri::Format storeAs = nri::Format::UNKNOWN)
    {
        nri::TextureViewDesc v = {};
        v.texture = t.tex, v.type = nri::TextureView::TEXTURE, v.format = f, v.mipNum = v.layerNum = 1, v.planes = t.planes;
        if (!NRI_OK(n.CreateTextureView(v, t.srv))) return false;
        v.type = nri::TextureView::STORAGE_TEXTURE;
        if (storeAs != nri::Format::UNKNOWN) v.format = storeAs;
        return !storage || NRI_OK(n.CreateTextureView(v, t.uav));
    }
    std::unique_ptr<BufN> MakeBuf(uint64_t size)
    {
        auto b = std::make_unique<BufN>();
        b->dev = this, b->size = (size + 15) & ~15ull;
        b->buf = Committed(b->size, nri::MemoryLocation::DEVICE, nri::BufferUsageBits::SHADER_RESOURCE | nri::BufferUsageBits::SHADER_RESOURCE_STORAGE, true);
        nri::BufferViewDesc v = {};
        v.buffer = b->buf, v.type = nri::BufferView::BYTE_ADDRESS_BUFFER, v.size = b->size;
        if (!b->buf || !NRI_OK(n.CreateBufferView(v, b->srv))) return nullptr;
        v.type = nri::BufferView::STORAGE_BYTE_ADDRESS_BUFFER;
        return NRI_OK(n.CreateBufferView(v, b->uav)) ? std::move(b) : nullptr;
    }
    std::unique_ptr<BufN> WrapBuf(const CudaVulkanGraph::Buffer& x, uint64_t size)
    {
        auto b = std::make_unique<BufN>();
        b->dev = this, b->size = (size + 15) & ~15ull;
        nri::BufferVKDesc d = {};
        d.vkBuffer = uint64_t(x.buffer), d.size = b->size, d.structureStride = 4;
        if (!x.buffer || !NRI_OK(nvk.CreateBufferVK(*dev, d, b->buf))) return nullptr;
        nri::BufferViewDesc v = {};
        v.buffer = b->buf, v.type = nri::BufferView::BYTE_ADDRESS_BUFFER, v.size = b->size;
        if (!NRI_OK(n.CreateBufferView(v, b->srv))) return nullptr;
        v.type = nri::BufferView::STORAGE_BYTE_ADDRESS_BUFFER;
        return NRI_OK(n.CreateBufferView(v, b->uav)) ? std::move(b) : nullptr;
    }
    std::unique_ptr<Texture> CreateTexture(Format f, uint32_t w, uint32_t h, bool) override
    {
        auto t = MakeTex(ToNri(f), w, h, true);
        if (t) t->format = f;
        return t;
    }
    uint32_t Code(const ExternalImage& e) const { return e.format || isVk ? e.format : uint32_t(static_cast<ID3D12Resource*>(e.handle)->GetDesc().Format); }
    bool IsSrgb(const ExternalImage& e) const
    {
        const uint32_t f = Code(e);
        return isVk ? f == VK_FORMAT_R8G8B8A8_SRGB || f == VK_FORMAT_B8G8R8A8_SRGB : f == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || f == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
    }
    // Values as stored: sRGB and typeless as their UNORM / FLOAT sibling.
    nri::Format HostFormat(const ExternalImage& e)
    {
        const uint32_t f = Code(e);
        if (isVk)
            return f == VK_FORMAT_R8G8B8A8_SRGB ? nri::Format::RGBA8_UNORM : f == VK_FORMAT_B8G8R8A8_SRGB ? nri::Format::BGRA8_UNORM : nri::nriConvertVKFormatToNRI(f);
        switch (f)
        {
        case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: case DXGI_FORMAT_R8G8B8A8_TYPELESS: return nri::Format::RGBA8_UNORM;
        case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: case DXGI_FORMAT_B8G8R8A8_TYPELESS: return nri::Format::BGRA8_UNORM;
        case DXGI_FORMAT_R10G10B10A2_TYPELESS: return nri::Format::R10_G10_B10_A2_UNORM;
        case DXGI_FORMAT_R16G16B16A16_TYPELESS: return nri::Format::RGBA16_SFLOAT;
        default: return nri::nriConvertDXGIFormatToNRI(f);
        }
    }
    // sRGB images cannot always be viewed as UNORM (typed on D3D12, not MUTABLE on Vulkan): copied raw into one that is.
    struct Scratch { std::unique_ptr<TexN> t; nri::Format f; uint32_t last; uint64_t of; };
    std::vector<Scratch> scratch;
    Texture* Stored(const ExternalImage& e)
    {
        for (auto& s : scratch) if (s.last == next && s.of == uint64_t(e.handle)) return s.t.get();
        TexN* src = static_cast<TexN*>(WrapRaw(e, false));
        if (!src) return nullptr;
        const nri::Format f = HostFormat(e);
        Scratch* use = nullptr;
        for (auto& s : scratch) if (s.last != next && s.f == f && s.t->width == src->width && s.t->height == src->height) { use = &s; break; }
        if (!use)
        {
            for (size_t i = 0; i < scratch.size();)  // not used for longer than anything can be in flight
                if (next - scratch[i].last > 256) scratch.erase(scratch.begin() + i); else ++i;
            auto t = MakeTex(f, src->width, src->height, false);
            if (!t) return nullptr;
            t->format = Format::Native;
            scratch.push_back({std::move(t), f, 0, 0});
            use = &scratch.back();
        }
        use->last = next, use->of = uint64_t(e.handle);
        Copy(*src, 0, 0, *use->t, 0, 0, src->width, src->height);
        return use->t.get();
    }
    static Format StoreClass(nri::Format f)  // the composite's formats
    {
        return f == nri::Format::RGBA8_UNORM ? Format::RGBA8Unorm : f == nri::Format::BGRA8_UNORM ? Format::BGRA8Unorm : f == nri::Format::R10_G10_B10_A2_UNORM ? Format::RGB10A2Unorm
             : f == nri::Format::RGBA16_SFLOAT ? Format::RGBA16Float : Format::Unknown;
    }
    std::unique_ptr<Texture> CreateTextureLike(const ExternalImage& e, uint32_t w, uint32_t h, bool storage) override
    {
        const nri::Format f = HostFormat(e);
        // Vulkan BGRA8: written through an RGBA8 view (the composite stores blue first there, as for its BGRA8 outputs).
        const nri::Format as = isVk && f == nri::Format::BGRA8_UNORM ? nri::Format::RGBA8_UNORM : f;
        auto t = MakeTex(f, w, h, storage && StoreClass(as) != Format::Unknown, as);
        if (t) t->format = Format::Native, t->storeFormat = t->uav ? StoreClass(as) : Format::Unknown;
        return t;
    }
    std::unique_ptr<Buffer> CreateBuffer(uint64_t size) override { return MakeBuf(size); }

    std::unique_ptr<Pass> CreatePass(const Shader& s) override
    {
        const Shader* one = &s;
        std::unique_ptr<Pass> p;
        return CreatePasses(&one, 1, &p) ? std::move(p) : nullptr;
    }
    bool CreatePasses(const Shader* const* given, uint32_t count, std::unique_ptr<Pass>* out) override
    {
        // Every pass in half precision where the GPU does 16-bit arithmetic natively (NFRUX_HALF=0: full precision everywhere).
        static const bool allowHalf = EnvFlag("NFRUX_HALF", true);
        std::vector<const Shader*> use(given, given + count);
        if (c.native16Bit && allowHalf)
            for (auto& s : use) if (s->half) s = s->half;
        const Shader* const* shaders = use.data();
        auto shared = std::make_shared<LayoutN>();
        shared->dev = this;
        for (uint32_t i = 0; i < count; ++i)
            for (const ShaderBinding& b : std::vector<ShaderBinding>(shaders[i]->bindings, shaders[i]->bindings + shaders[i]->bindingCount))
            {
                if (b.kind == BindKind::Push) { shared->pushBytes = std::max(shared->pushBytes, b.binding); continue; }
                auto same = std::find_if(shared->all.begin(), shared->all.end(), [&](const ShaderBinding& x) { return x.binding == b.binding; });
                if (same == shared->all.end()) shared->all.push_back(b);
                else if (same->kind != b.kind) return Log("%s: binding %u is another kind in a pass of its layout", shaders[i]->name, b.binding), false;
            }
        std::sort(shared->all.begin(), shared->all.end(), [](const ShaderBinding& a, const ShaderBinding& b) { return a.binding < b.binding; });
        std::vector<nri::DescriptorRangeDesc> ranges;
        for (const ShaderBinding& b : shared->all)
        {
            nri::DescriptorRangeDesc r = {};
            r.baseRegisterIndex = b.binding, r.descriptorNum = 1, r.shaderStages = nri::StageBits::COMPUTE_SHADER;
            switch (b.kind)
            {
            case BindKind::Cbv: r.descriptorType = nri::DescriptorType::CONSTANT_BUFFER; break;
            case BindKind::SrvTexture: r.descriptorType = nri::DescriptorType::TEXTURE; break;
            case BindKind::UavTexture: r.descriptorType = nri::DescriptorType::STORAGE_TEXTURE; break;
            case BindKind::SrvBuffer: r.descriptorType = nri::DescriptorType::STRUCTURED_BUFFER; break;
            case BindKind::UavBuffer: r.descriptorType = nri::DescriptorType::STORAGE_STRUCTURED_BUFFER; break;
            case BindKind::Sampler: r.descriptorType = nri::DescriptorType::SAMPLER; break;
            case BindKind::Push: break;
            }
            ranges.push_back(r);
        }
        nri::DescriptorSetDesc sd = {0, ranges.data(), uint32_t(ranges.size())};
        nri::RootConstantDesc rc = {0, shared->pushBytes, nri::StageBits::COMPUTE_SHADER};  // register b0 in space 1 (tools/build_shaders.py)
        nri::PipelineLayoutDesc ld = {};
        ld.rootRegisterSpace = 1, ld.descriptorSets = &sd, ld.descriptorSetNum = 1, ld.shaderStages = nri::StageBits::COMPUTE_SHADER;
        if (shared->pushBytes) ld.rootConstants = &rc, ld.rootConstantNum = 1;
        if (!NRI_OK(n.CreatePipelineLayout(*dev, ld, shared->layout))) return Log("%s: layout failed", shaders[0]->name), false;
        for (uint32_t i = 0; i < count; ++i)
        {
            const Shader& s = *shaders[i];
            auto p = std::make_unique<PassN>();
            p->dev = this, p->name = s.name, p->shared = shared, p->layout = shared->layout;
            p->bindings.assign(s.bindings, s.bindings + s.bindingCount);
            nri::ComputePipelineDesc cd = {};
            cd.shader.stage = nri::StageBits::COMPUTE_SHADER, cd.shader.entryPointName = "main";
            cd.shader.bytecode = isVk ? s.spirv : s.dxil, cd.shader.size = isVk ? s.spirvBytes : s.dxilBytes;
            cd.pipelineLayout = shared->layout;
            if (!NRI_OK(n.CreateComputePipeline(*dev, cd, p->pipeline))) return Log("%s: pipeline failed", s.name), false;
            if (Env("NFRUX_TEST_NAMES")) n.SetDebugName(p->pipeline, "NFRUX pipeline");
            out[i] = std::move(p);
        }
        return true;
    }

    std::mutex making;
    bool        vkCuda = false;  // Vulkan: the last network made runs CUDA kernels
    std::string cudaMarker;
    std::string matMarker;  // cooperative matrices off NVIDIA (untested there): begun, cleared like the others
    bool lastFloat = false, noFloats = false;  // float cooperative matrices: the last made, refused
    int rung = -1, topRung = 0;  // 0 cooperative matrices / CUDA, 1 dot4, 2 integers: the last made, the highest allowed
    bool DropRung() override
    {
        std::lock_guard<std::mutex> lock(making);
        if (rung < 0 || rung >= 2) return false;
        if (rung == 0 && !isVk) cudaState = -1;  // its marker stays: not "ok"
        if (isVk && rung == 0 && vkCuda) { cudaState = -1, vkCuda = false, cudaMarker.clear(); return true; }  // its marker stays; cooperative matrices next
        if (isVk) matMarker.clear();  // a failed self-check keeps the marker
        if (isVk && rung == 0 && lastFloat && !noFloats) { noFloats = true; return true; }  // the int8 matrices next, if there are any
        topRung = rung + 1;
        return true;
    }
    bool iniRefused = false;  // what nfrux.ini asks for cannot be made here
    bool cacheRefused = false;  // the cached rung could not be made, or a self-check failed: the plan's ladder from here on
    const int cudaDefault = Env("NFRUX_TEST_CUDA_VARIANT") ? atoi(Env("NFRUX_TEST_CUDA_VARIANT")) : 0;  // kernel variant without a timed choice
    int       cudaVariant = cudaDefault;  // the CUDA kernels' variant (cuda_network.h) for the networks made next
    int VariantCount(Rung r) const
    {
        if (r == Rung::Cuda) return kCudaVariants;
        return r == Rung::Dot4 && d3dWave32 ? 2 : 1;
    }
    std::unique_ptr<Network> CreateNetwork(uint32_t w, uint32_t h, std::string* error) override
    {
        std::lock_guard<std::mutex> lock(making);  // worker threads
        if (const char* ml = Env("NFRUX_ML")) {
            const char* v = !isVk && !strcmp(ml, "dot4") ? Env("NFRUX_TEST_D3D12_DOT4") : nullptr;
            return MakeNetwork(w, h, error, ml, false, v ? atoi(v) : -1);  // tests: strict
        }
        if (const char* ml = iniRefused ? nullptr : Option(isVk ? "vulkan" : "d3d12", "network"))
        {
            std::string why;
            if (auto net = MakeNetwork(w, h, &why, ml, true)) return net;
            Log("nfrux.ini: network=%s cannot be used (%s): the automatic choice instead", ml, why.c_str());
            iniRefused = true;
        }
        // Automatic: the rung timed for this size class (the self-check's small network: the latest timed), with crash markers;
        // else the plan, and the rungs are timed at this size if nothing is cached for it.
        const bool check = w < 128 && h < 128;
        if (topRung || noFloats) cacheRefused = true;
        Rung r;
        int  v = 0;
        cudaVariant = cudaDefault;
        if (!cacheRefused && CachedRung(cachePrefix, check ? -1 : int(ResolutionClass(w, h)), &r, &v))
        {
            std::string why = "unknown variant";
            if (v >= 0 && v < VariantCount(r))
            {
                cudaVariant = v;
                if (auto net = MakeNetwork(w, h, &why, RungName(r), true, v)) return net;
            }
            Log("cached rung %s cannot be used (%s): the automatic choice", RungLabel(r, v).c_str(), why.c_str());
            cudaVariant = cudaDefault, cacheRefused = true;
        }
        auto net = MakeNetwork(w, h, error, nullptr, false);
        if (net && !check && !trialTried && !cacheRefused) StartTrial(w, h);
        return net;
    }

    // Rung timing (rungs.h): every rung valid here, made at the real size, run beside the frames' own network for kTrialFrames
    // recordings, each run between timestamps; the fastest median is cached. Outputs are not used (all rungs give the same bytes, D2).
    static constexpr uint32_t kTrialFrames = 6;
    struct Trial
    {
        uint32_t w = 0, frames = 0, value = 0, cls = 0;
        struct Candidate { Rung rung; int variant; std::unique_ptr<Network> net; };
        std::vector<Candidate>   nets;
        RungTimes                times;
        std::vector<std::string> markers;  // crash markers the candidates began: cleared when their runs have come back
    };
    std::mutex             trialLock;  // the worker makes it, the recording thread runs it
    std::unique_ptr<Trial> trial;
    std::vector<std::pair<uint32_t, std::unique_ptr<Network>>> trialOld;  // freed 16 recordings after the trial
    bool trialTried = false, quiet = false;
    void StartTrial(uint32_t w, uint32_t h)
    {
        trialTried = true;
        auto t = std::make_unique<Trial>();
        t->w = w, t->cls = ResolutionClass(w, h);
        for (Rung r : plan.order)
        for (int variant = 0; variant < VariantCount(r); ++variant)
        {
            // The floor is not timed: never faster than dot4, and many times slower at 4K.
            if (r == Rung::Scalar || (r == Rung::Cuda && cudaState != 1) || (r == Rung::CoopMat && !c.cooperativeMatrix) || (r == Rung::Dot4 && !c.dot4)) continue;
            // MakeNetwork keeps the ladder's state: the candidate's is put back, only its new crash marker is kept.
            const int sr = rung, st = topRung, cs = cudaState;
            const bool lf = lastFloat, vc = vkCuda;
            const std::string mm = matMarker;
            std::string why;
            matMarker.clear(), quiet = true, cudaVariant = variant;
            auto net = MakeNetwork(w, h, &why, RungName(r), true, variant);
            cudaVariant = cudaDefault;
            if (!matMarker.empty() && matMarker != mm) { if (net) t->markers.push_back(matMarker); else MarkerOk(matMarker); }
            rung = sr, topRung = st, cudaState = cs, lastFloat = lf, vkCuda = vc, matMarker = mm, quiet = false;
            if (net && static_cast<NetN&>(*net).rung == r) t->nets.push_back({r, variant, std::move(net)});
        }
        if (t->nets.size() < 2) { for (auto& m : t->markers) MarkerOk(m); return; }  // nothing to choose from
        Log("rung timing at %ux%u: %zu rungs, %u recordings", w, h, t->nets.size(), kTrialFrames);
        std::lock_guard<std::mutex> lock(trialLock);
        trial = std::move(t);
    }
    void RunNetworks(Network* const* nets, uint32_t count) override
    {
        Run(nets, count);
        std::lock_guard<std::mutex> lock(trialLock);
        if (!trial || !count || trial->frames >= kTrialFrames || trial->value == slotValue[slot] || static_cast<NetN&>(*nets[0]).width != trial->w) return;
        trial->value = slotValue[slot];  // once a recording
        for (auto& [r, variant, net] : trial->nets)
        {
            if (!trial->frames) Fill(*static_cast<NetN&>(*net).in, 0);  // defined input
            Network* p = net.get();
            const int t = TimerBegin();
            Run(&p, 1);
            TimerEnd(t);
            trial->times.Add(r, t, variant);
        }
        ++trial->frames;
    }
    void FinishTrial()  // at BeginFrame
    {
        for (auto it = trialOld.begin(); it != trialOld.end();) if (next - it->first >= 16) it = trialOld.erase(it); else ++it;
        std::lock_guard<std::mutex> lock(trialLock);
        if (!trial || trial->frames < kTrialFrames) return;
        Rung best = Rung::Scalar;
        int bestVariant = 0;
        bool usable = false;
        std::string text;
        if (!trial->times.Result(*this, &best, &usable, &text, &bestVariant)) return;
        if (usable) CacheRung(cachePrefix, trial->cls, best, bestVariant);
        Log("rung timing: %s: %s%s", text.c_str(), usable ? RungLabel(best, bestVariant).c_str() : "timers unavailable, nothing", " cached for the next start");
        for (auto& m : trial->markers) MarkerOk(m);
        for (auto& x : trial->nets) trialOld.push_back({next, std::move(x.net)});
        trial.reset();
    }
    // Timestamp pairs for the rung timing: one pool, tickets never reused (a trial takes a few dozen).
    static constexpr int kTimers = 64;
    nri::QueryPool* timerPool = nullptr;
    nri::Buffer*    timerBack = nullptr;
    int             timerNext = 0;
    std::pair<uint32_t, uint32_t> timerAt[kTimers] = {};  // the recording's slot and value
    // Ticks a second of this device's timestamps (a wrapped D3D12 device has no queue NRI can ask: a compute queue made for it).
    double timestampHz = 0;
    double TimestampHz()
    {
        if (timestampHz == 0) timestampHz = double(n.GetDeviceDesc(*dev).other.timestampFrequencyHz);
        if (timestampHz == 0 && d3d)
        {
            ID3D12CommandQueue*      q  = nullptr;
            D3D12_COMMAND_QUEUE_DESC qd = {D3D12_COMMAND_LIST_TYPE_COMPUTE};
            uint64_t                 f  = 0;
            if (SUCCEEDED(d3d->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(&q)))) q->GetTimestampFrequency(&f), q->Release();
            timestampHz = double(f);
        }
        return timestampHz;
    }
    int TimerBegin() override
    {
        if (!cmd || timerNext >= kTimers) return -1;
        if (!timerPool)
        {
            nri::QueryPoolDesc q = {};
            q.queryType = nri::QueryType::TIMESTAMP, q.capacity = kTimers * 2;
            if (!NRI_OK(n.CreateQueryPool(*dev, q, timerPool)) || !(timerBack = Committed(kTimers * 16, nri::MemoryLocation::HOST_READBACK, nri::BufferUsageBits::NONE)))
                return timerNext = kTimers, -1;
        }
        const int t = timerNext++;
        Drain();
        n.CmdResetQueries(*cmd, *timerPool, 2 * t, 2);
        n.CmdEndQuery(*cmd, *timerPool, 2 * t);
        return t;
    }
    void TimerEnd(int t) override
    {
        if (t < 0 || !cmd) return;
        Drain();
        n.CmdEndQuery(*cmd, *timerPool, 2 * t + 1);
        n.CmdCopyQueries(*cmd, *timerPool, 2 * t, 2, *timerBack, uint64_t(t) * 16);
        timerAt[t] = {slot, slotValue[slot]};
    }
    double TimerMs(int t) override
    {
        if (t < 0 || t >= timerNext || !timerAt[t].second) return -2;
        if (!Done(timerAt[t].first, timerAt[t].second)) return -1;
        double ms = -2;
        if (const auto* q = static_cast<const uint64_t*>(n.MapBuffer(*timerBack, 0, nri::WHOLE_SIZE)))
        {
            const double hz = TimestampHz();
            if (hz > 0 && q[2 * t + 1] >= q[2 * t]) ms = double(q[2 * t + 1] - q[2 * t]) * 1000.0 / hz;
            n.UnmapBuffer(*timerBack);
        }
        return ms;
    }
    std::unique_ptr<Network> MakeNetwork(uint32_t w, uint32_t h, std::string* error, const char* ml, bool guarded, int variant = -1)  // guarded: crash markers count for a forced CUDA too
    {
        auto net = std::make_unique<NetN>();
        const ModelBindings mb = GetModelBindings();
        std::string what;
        if (isVk)
        {
            const ffx_ml::DeviceContext dc = {vk.instance, vk.physicalDevice, vk.device, vk.gipa, vk.gdpa, vk.mlFeatures};
            ffx_ml::Path path = ffx_ml::Path::Auto;
            // Cooperative matrices: fp16 first on NVIDIA, int8 first elsewhere (Intel XMX, AMD WMMA); fp16 and bf16 are those whose sums are the same
            // integers while below 2^24 (bound computed here from the weights; tested at the extremes; and the self-check compares).
            ffx_ml::MatType type = ffx_ml::MatType::None;
            if (ml)
            {
                const std::string m = ml;
                if (m == "coopmat") path = ffx_ml::Path::CoopMat;
                else if (m == "coopmat_int8") path = ffx_ml::Path::CoopMat, type = ffx_ml::MatType::Int8;
                else if (m == "coopmat_fp16") path = ffx_ml::Path::CoopMat, type = ffx_ml::MatType::Fp16;
                else if (m == "coopmat_bf16") path = ffx_ml::Path::CoopMat, type = ffx_ml::MatType::Bf16;
                else if (m == "dot4") path = ffx_ml::Path::Dot4;
                else if (m == "scalar") path = ffx_ml::Path::Scalar;
                else if (m == "cuda") {}
                else { if (error) *error = "NFRUX_ML: unknown path"; return nullptr; }
            }
            // CUDA kernels first where they can be launched (NVIDIA tensor cores): the same as on D3D12. Only with VK_NVX_binary_import and
            // bufferDeviceAddress known to be enabled on the game's device (kFeatureCudaLaunch), forced or not.
            const bool forced = ml && !strcmp(ml, "cuda") && !topRung && cudaState >= 0;
            if (forced && !(vk.mlFeatures & kFeatureCudaLaunch)) { if (error) *error = "NFRUX_ML=cuda: the launch extension or buffer addresses are not enabled on this device"; return nullptr; }
            if (forced || (!ml && !topRung && !noFloats && cudaState >= 0 && Has(plan, Rung::Cuda) && (vk.mlFeatures & kFeatureCudaLaunch)))
            {
                std::string why;
                if (cudaState == 0)
                {
                    char b[48];
                    snprintf(b, sizeof(b), "vulkan_cuda_%04x", c.deviceId);
                    cudaMarker = b, cudaState = (forced && !guarded) || MarkerBegin(cudaMarker) ? 1 : -1;
                }
                if (cudaState > 0) net->cudaVk = CudaVulkanGraph::Create(dc, DescribeModel(w, h), &why, cudaVariant);
                if (!net->cudaVk && cudaState > 0) Log("CUDA network not used: %s", why.c_str()), MarkerOk(cudaMarker), cudaState = -1;
                if (forced && !net->cudaVk) { if (error) *error = "NFRUX_ML=cuda: " + why; return nullptr; }
            }
            if (ml && !strcmp(ml, "cuda") && !net->cudaVk && cudaState < 0 && !topRung && rung < 0) { if (error) *error = "NFRUX_ML=cuda: unavailable"; return nullptr; }
            ffx_ml::Selection sel = ffx_ml::SelectPath(dc, path, type);
            if (topRung == 1) sel = ffx_ml::SelectPath(dc, ffx_ml::Path::Dot4, ffx_ml::MatType::None);
            if (topRung == 2 || (topRung == 1 && sel.path != ffx_ml::Path::Dot4)) sel = ffx_ml::SelectPath(dc, ffx_ml::Path::Scalar, ffx_ml::MatType::None);
            if (sel.path == ffx_ml::Path::CoopMat && sel.matType != ffx_ml::MatType::Int8 && ffx_ml::AccumulatorBound(DescribeModel(w, h)) >= (1 << 24))
                sel = ffx_ml::SelectPath(dc, ffx_ml::Path::Auto, ffx_ml::MatType::Int8);
            if (noFloats && topRung == 0 && sel.path == ffx_ml::Path::CoopMat && sel.matType != ffx_ml::MatType::Int8)
                sel = ffx_ml::SelectPath(dc, ffx_ml::Path::Auto, ffx_ml::MatType::Int8);
            if (sel.path == ffx_ml::Path::CoopMat) lastFloat = sel.matType != ffx_ml::MatType::Int8;
            else lastFloat = false;
            rung = sel.path == ffx_ml::Path::CoopMat ? 0 : sel.path == ffx_ml::Path::Dot4 ? 1 : 2;
            sel.rescaleFloat = false;  // exact
            if (path != ffx_ml::Path::Auto && !topRung && sel.path != path) { if (error) *error = "forced network path unavailable"; return nullptr; }
            if (net->cudaVk)
            {
                lastFloat = false, rung = 0, net->rung = Rung::Cuda, what = "CUDA kernels, int8 tensor cores (Vulkan)";
                for (uint32_t i = 0; i < 2; ++i) net->order[i] = net->cudaVk->outputBinding(i) == mb.params ? 0 : 1;
            }
            else
            {
                // Off NVIDIA cooperative matrices are untested (no such GPU here): a driver that hangs creating or running them would hang every
                // start, which the self-check cannot see. A marker of their own, as CUDA has; refused: dot4. NFRUX_ML (tests) is not guarded.
                if (sel.path == ffx_ml::Path::CoopMat && (c.vendorId != uint32_t(nri::Vendor::NVIDIA) || EnvFlag("NFRUX_TEST_MAT_MARKER", false)) && (!ml || guarded) && matMarker.empty())
                {
                    char b[48];
                    snprintf(b, sizeof(b), "vulkan_coopmat_%04x_%04x", c.vendorId, c.deviceId);
                    if (MarkerBegin(b)) matMarker = b;
                    else
                    {
                        if (ml) { if (error) *error = "cooperative matrices: crash marker"; return nullptr; }
                        topRung = 1, lastFloat = false;
                        sel = ffx_ml::SelectPath(dc, ffx_ml::Path::Dot4, ffx_ml::MatType::None);
                        if (sel.path != ffx_ml::Path::Dot4) topRung = 2, sel = ffx_ml::SelectPath(dc, ffx_ml::Path::Scalar, ffx_ml::MatType::None);
                        sel.rescaleFloat = false, rung = sel.path == ffx_ml::Path::Dot4 ? 1 : 2;
                    }
                }
                auto desc = DescribeModel(w, h);
                if (sel.path == ffx_ml::Path::Dot4 && sel.dot4Tiled && SteamDeck() &&
                    !EnvFlag("NFRUX_VULKAN_PARAMS_COPY", false))
                {
                    for (auto& t : net->tex) t = MakeTex(nri::Format::RGBA8_SNORM, w / 2, h / 2, true, nri::Format::R32_UINT);
                    if (net->tex[0] && net->tex[0]->uav && net->tex[1] && net->tex[1]->uav)
                    {
                        desc.imageOutputs = {mb.params, mb.gate};
                        net->vk = ffx_ml::Graph::Create(dc, sel, desc, nullptr);
                        net->directParams = net->vk && net->vk->WritesImages();
                        desc.imageOutputs.clear();
                    }
                    if (!net->directParams) net->tex[0].reset(), net->tex[1].reset();
                }
                if (!net->directParams) net->vk = ffx_ml::Graph::Create(dc, sel, desc, error);
                if (!net->vk) return nullptr;
                what = sel.Describe();
                if (net->directParams) what += ", direct params";
                net->rung = sel.path == ffx_ml::Path::CoopMat ? Rung::CoopMat : sel.path == ffx_ml::Path::Dot4 ? Rung::Dot4 : Rung::Scalar;
            }
            vkCuda = net->cudaVk != nullptr;
        }
        else
        {
            if (ml && strcmp(ml, "scalar") && strcmp(ml, "cuda") && (strcmp(ml, "dot4") || !c.dot4)) { if (error) *error = "NFRUX_ML: path unavailable on D3D12"; return nullptr; }
            const bool forced = ml && !strcmp(ml, "cuda") && !topRung;
            if (forced || (!ml && !topRung && Has(plan, Rung::Cuda)))
            {
                std::string why;
                if (cudaState == 0) cudaState = (forced && !guarded) || MarkerBegin(CudaRung()) ? 1 : -1;
                if (cudaState > 0) net->cuda = CudaGraph::Create(d3d, DescribeModel(w, h), &why, cudaVariant);
                if (!net->cuda && cudaState > 0) Log("CUDA network not used: %s", why.c_str()), MarkerOk(CudaRung()), cudaState = -1;
                if (forced && !net->cuda) { if (error) *error = "NFRUX_ML=cuda: " + why; return nullptr; }
            }
            const bool dot4 = c.dot4 && topRung < 2 && !(ml && !strcmp(ml, "scalar"));
            bool wave32 = false;
            if (!net->cuda)
            {
                if (dot4 && variant > 0 && (!d3dWave32 || variant != 1))
                {
                    if (error) *error = "D3D12 wave32 dot4 is unavailable";
                    return nullptr;
                }
                const bool deck = SteamDeck();
                wave32 = dot4 && d3dWave32 && (variant == 1 || (variant < 0 && deck));
                auto desc = DescribeModel(w, h);
                if (wave32 && imageHeap)
                {
                    for (auto& t : net->tex)
                        t = MakeTex(nri::Format::RGBA8_SNORM, w / 2, h / 2, true, nri::Format::RGBA8_UINT);
                    if (net->tex[0] && net->tex[0]->uav && net->tex[1] && net->tex[1]->uav)
                    {
                        desc.imageOutputs = {mb.params, mb.gate};
                        net->d3d = D3D12Graph::Create(d3d, desc, dot4, nullptr, wave32, &d3dPipelines);
                        net->directParams = bool(net->d3d);
                        desc.imageOutputs.clear();
                    }
                    if (!net->directParams)
                        net->tex[0].reset(), net->tex[1].reset();
                }
                if (!net->d3d)
                    net->d3d = D3D12Graph::Create(d3d, desc, dot4, error, wave32, &d3dPipelines);
                if (!net->d3d && wave32 && variant < 0)
                {
                    wave32 = false;
                    net->d3d = D3D12Graph::Create(d3d, desc, dot4, error, false, &d3dPipelines);
                }
            }
            if (!net->d3d && !net->cuda) return nullptr;
            rung = net->cuda ? 0 : dot4 ? 1 : 2;
            net->rung = net->cuda ? Rung::Cuda : dot4 ? Rung::Dot4 : Rung::Scalar;
            what = net->cuda ? "CUDA kernels, int8 tensor cores" : wave32 ? "shader model 6.6 wave32 packed dot product" : dot4 ? "shader model 6.4 packed dot product" : "shader model 6.0 integers";
            if (net->directParams) what += ", direct params";
            for (uint32_t i = 0; i < 2; ++i) net->order[i] = (net->cuda ? net->cuda->outputBinding(i) : net->d3d->outputBinding(i)) == mb.params ? 0 : 1;
        }
        net->width = w;
        net->pitch = isVk ? w / 2 * 4 : (w / 2 * 4 + 255) & ~255u;
        auto make = [&](uint32_t i, uint64_t size) {
            if (!net->cudaVk) return MakeBuf(size);
            net->cudaBuf[i] = net->cudaVk->MakeBuffer(size, false);
            return WrapBuf(net->cudaBuf[i], size);
        };
        net->in    = make(0, uint64_t(w) * h * kInputChannels);
        bool ok = net->in != nullptr;
        for (uint32_t i = 0; i < 2; ++i)
        {
            if (!net->directParams)
            {
                net->out[i] = make(1 + i, uint64_t(net->pitch) * (h / 2));
                net->tex[i] = MakeTex(nri::Format::RGBA8_SNORM, w / 2, h / 2, false);
            }
            ok = ok && net->tex[i] && (net->directParams || net->out[i]);
            if (ok) net->tex[i]->format = Format::RGBA8Snorm;
        }
        if (!ok) { if (error) *error = "out of memory"; return nullptr; }
        net->input = net->in.get(), net->params = net->tex[0].get(), net->gate = net->tex[1].get();
        static std::mutex logMutex;
        static std::string logged;
        std::lock_guard<std::mutex> logLock(logMutex);
        if (net->rung == Rung::Cuda) what += cudaVariant ? ", row kernels" : ", tiled kernels";
        if (logged != what && !quiet) Log("network %ux%u: %s", w, h, what.c_str()), logged = what;
        return net;
    }

    // --- recording
    bool Done(uint32_t s, uint32_t v) const { return tokens[s] == v || (slotValue[s] != v); }  // a slot is only taken again once its recording finished
    void Poll()
    {
        for (auto it = retired.begin(); it != retired.end();)
            // Our work in the host's command buffer has finished, but the buffer may still count as pending (its tail, its fence): kept 16 recordings more.
            if (next - it->value >= 16 && Done(it->slot, it->value)) { if (it->cmd) n.DestroyCommandBuffer(it->cmd); ++finished, it = retired.erase(it); } else ++it;
        for (auto it = dying.begin(); it != dying.end();)
            if (next - it->first >= 16) n.DestroyBuffer(it->second), it = dying.erase(it); else ++it;
        for (auto it = reads.begin(); it != reads.end();)
            if (Done(it->slot, it->value)) { Finish(*it); it = reads.erase(it); } else ++it;
    }
    void Finish(Read& r)
    {
        if (auto* p = static_cast<uint8_t*>(n.MapBuffer(*r.buf, 0, nri::WHOLE_SIZE)))
        {
            r.out->resize(size_t(r.row) * r.rows);
            for (uint32_t y = 0; y < r.rows; ++y) memcpy(r.out->data() + size_t(y) * r.row, p + size_t(y) * r.pitch, r.row);
            n.UnmapBuffer(*r.buf);
        }
        if (r.size <= 4096 && freeReads.size() < 16) freeReads.push_back({r.size, r.buf});
        else dying.push_back({next, r.buf});  // the token is written before the host's list ends: not free yet
    }
    std::atomic<int> cudaState = 0;  // 0 not tried, 1 in use, -1 not
    const void* boundPass = nullptr;    // the pass whose pipeline is set on the list (PassN::Dispatch)
    const void* boundLayout = nullptr;  // ... the pipeline layout, and the descriptor set bound with it
    const void* boundSet = nullptr;
    uint32_t    finished = 0;
    bool        marked = false, ran = false;
    uint32_t    firstRun = 0;  // finished when the network first ran at its real size
    std::string CudaRung() const { char b[64]; snprintf(b, sizeof(b), "cuda_%04x_%08lx%08lx", c.deviceId, (unsigned long)d3d->GetAdapterLuid().HighPart, (unsigned long)d3d->GetAdapterLuid().LowPart); return b; }
    bool Lost() const { return d3d && FAILED(d3d->GetDeviceRemovedReason()); }
    // A slot whose last recording has finished (its own value in its own token). Full of unfinished ones: wait once, 2 s, for any.
    bool TakeSlot()
    {
        for (int ms = 0; ms < (stalled ? 1 : 2000) && !Lost(); ++ms)
        {
            for (uint32_t i = 0; i < kSlots; ++i)
            {
                const uint32_t s = (next + i) % kSlots;
                if (slotValue[s] && tokens[s] != slotValue[s]) continue;
                slot = s, stalled = false;
                slotValue[s] = tokenUpMap[s] = ++next;
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!stalled) Log("no recording finished in 2 s: frame not generated");
        stalled = true;  // no waiting again until one does
        return false;
    }
    bool BeginFrame(void* commands) override
    {
        Poll();
        FinishTrial();
        // Recordings from well after the network first ran have completed (those before it say nothing).
        if (cudaState == 1 && ran && finished >= firstRun + 40 && !marked) marked = true, MarkerOk(isVk ? cudaMarker : CudaRung());
        if (!matMarker.empty() && ran && finished >= firstRun + 40) MarkerOk(matMarker), matMarker.clear();
        nativeCmd = commands, t_recording = true;
        if (!isVk) LogBarriers(static_cast<ID3D12GraphicsCommandList*>(commands));
        if (isVk)
        {
            nri::CommandBufferVKDesc d = {};
            d.vkCommandBuffer = commands, d.queueType = nri::QueueType::COMPUTE;
            if (!NRI_OK(nvk.CreateCommandBufferVK(*dev, d, cmd))) return false;
        }
        else
        {
            nri::CommandBufferD3D12Desc d = {};
            d.d3d12CommandList = static_cast<ID3D12GraphicsCommandList*>(commands);
            if (!NRI_OK(nd3.CreateCommandBufferD3D12(*dev, d, cmd))) return false;
        }
        if (!TakeSlot()) { n.DestroyCommandBuffer(cmd), cmd = nullptr; return false; }
        pending.clear(), ++group;
        usedConstants = imageDescriptorsUsed = 0;
        descriptorPoolReady = false;
        boundPass = boundLayout = boundSet = nullptr;  // the host's list: nothing of ours is bound
        return true;
    }
    void PrepareDescriptorPool()
    {
        if (descriptorPoolReady) return;
        n.ResetDescriptorPool(*pools[slot]);
        n.CmdSetDescriptorPool(*cmd, *pools[slot]);
        descriptorPoolReady = true;
    }
    void EndFrame() override
    {
        Drain();
        for (size_t i = 0; i < wrapped.size(); ++i) To(*wrapped[i], wrappedHome[i]);
        Flush();
        if (timed && markCount) { MarkRaw("end"); n.CmdCopyQueries(*cmd, *marks, slot * kMarks, markCount, *markBack, uint64_t(slot) * kMarks * 8); }
        markCount = 0;
        if (!hostBack.empty()) static_cast<ID3D12GraphicsCommandList*>(nativeCmd)->ResourceBarrier(UINT(hostBack.size()), hostBack.data()), hostBack.clear();
        // Everything recorded before finished: then this recording's own value into its own slot, visible to the host.
        if (isVk)
        {
            auto* vc = static_cast<VkCommandBuffer>(nativeCmd);
            const auto barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(vk.gdpa(vk.device, "vkCmdPipelineBarrier"));
            const auto fill    = reinterpret_cast<PFN_vkCmdFillBuffer>(vk.gdpa(vk.device, "vkCmdFillBuffer"));
            VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT};
            barrier(vc, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
            fill(vc, VkBuffer(n.GetBufferNativeObject(tokenBack)), slot * 4, 4, slotValue[slot]);
            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, b.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            barrier(vc, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
        }
        else
        {
            ID3D12GraphicsCommandList2* l2 = nullptr;
            auto* r = reinterpret_cast<ID3D12Resource*>(n.GetBufferNativeObject(tokenBack));
            if (SUCCEEDED(static_cast<ID3D12GraphicsCommandList*>(nativeCmd)->QueryInterface(__uuidof(ID3D12GraphicsCommandList2), reinterpret_cast<void**>(&l2))))
            {
                const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER p = {r->GetGPUVirtualAddress() + slot * 4, slotValue[slot]};
                const D3D12_WRITEBUFFERIMMEDIATE_MODE      m = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
                l2->WriteBufferImmediate(1, &p, &m);
                l2->Release();
            }
            for (const BufN* b : used) b->state = {nri::AccessBits::NONE, nri::StageBits::ALL};  // buffers decay to COMMON after the list
        }
        used.clear();
        retired.push_back({std::move(wrapped), cmd, slot, slotValue[slot]});
        wrapped.clear(), wrappedHome.clear();
        cmd = nullptr, t_recording = false;
    }
    Texture* Wrap(const ExternalImage& e, bool output, bool copyOnly) override
    {
        if (!copyOnly && !output && IsSrgb(e)) return Stored(e);
        return WrapRaw(e, output, copyOnly);
    }
    Texture* WrapRaw(const ExternalImage& e, bool output, bool copyOnly = false)
    {
        for (auto& t : wrapped) if (t->native == uint64_t(e.handle)) return t.get();
        auto t = std::make_unique<TexN>();
        t->dev = this, t->native = uint64_t(e.handle), t->width = e.width, t->height = e.height, t->format = Format::Native;
        const nri::Format f = HostFormat(e);
        D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE;
        if (isVk)
        {
            nri::TextureVKDesc d = {};
            d.vkImage = uint64_t(e.handle), d.vkFormat = int32_t(e.format), d.vkImageType = VK_IMAGE_TYPE_2D;
            d.vkImageUsageFlags = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            d.width = nri::Dim_t(e.width), d.height = nri::Dim_t(e.height), d.depth = d.mipNum = d.layerNum = 1, d.sampleNum = 1;
            if (!NRI_OK(nvk.CreateTextureVK(*dev, d, t->tex))) return nullptr;
        }
        else
        {
            auto* r = static_cast<ID3D12Resource*>(e.handle);
            const D3D12_RESOURCE_DESC ds = r->GetDesc();
            t->width = uint32_t(ds.Width), t->height = ds.Height, flags = ds.Flags;
            nri::TextureD3D12Desc d = {r, int32_t(nri::nriConvertNRIFormatToDXGI(f))};
            if (!NRI_OK(nd3.CreateTextureD3D12(*dev, d, t->tex))) return nullptr;
        }
        if (IsDepth(f)) t->planes = nri::PlaneBits::DEPTH;
        // A D3D12 output with unordered access in one of the composite's formats: the composite can write it (Texture::storeFormat).
        const Format store = StoreClass(f);
        const bool storage = !copyOnly && output && !isVk && !IsSrgb(e) && store != Format::Unknown && (flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) &&
                             (uint32_t(n.GetFormatSupport(*dev, f)) & uint32_t(nri::FormatSupportBits::STORAGE_TEXTURE)) != 0;
        if (!copyOnly && !IsSrgb(e) && !Views(*t, f, storage)) return nullptr;
        if (storage) t->storeFormat = store;
        nri::AccessLayoutStage home = output ? kUav : e.state == D3D12_RESOURCE_STATE_COPY_DEST ? kDst : kSrv;
        if (isVk)
        {
            home = kHostVk;
            switch (e.state)
            {
            case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: home = kHostVkRead; break;
            case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
                home = {nri::AccessBits::SHADER_RESOURCE | nri::AccessBits::DEPTH_STENCIL_ATTACHMENT_READ, nri::Layout::DEPTH_STENCIL_READONLY, nri::StageBits::ALL}; break;
            case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: home = kSrc; break;
            case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: home = kDst; break;
            case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
                home = {nri::AccessBits::COLOR_ATTACHMENT, nri::Layout::COLOR_ATTACHMENT, nri::StageBits::ALL}; break;
            }
        }
        if (!isVk && !output && e.state != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE && e.state != D3D12_RESOURCE_STATE_COPY_DEST)
        {
            // Another state: to the guide's and back, where this list can. A COMPUTE list cannot name states with pixel or attachment bits; one that has NON_PIXEL is readable as it is.
            auto* list = static_cast<ID3D12GraphicsCommandList*>(nativeCmd);
            const uint32_t compute = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_UNORDERED_ACCESS | D3D12_RESOURCE_STATE_COPY_DEST | D3D12_RESOURCE_STATE_COPY_SOURCE;
            if (list->GetType() == D3D12_COMMAND_LIST_TYPE_DIRECT || (e.state & ~compute) == 0)
            {
                Drain();  // recorded now: after what is pending
                D3D12_RESOURCE_BARRIER b = {};
                b.Transition = {static_cast<ID3D12Resource*>(e.handle), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATES(e.state), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
                list->ResourceBarrier(1, &b);
                std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
                hostBack.push_back(b);
            }
        }
        t->state = home;
        wrapped.push_back(std::move(t)), wrappedHome.push_back(home);
        return wrapped.back().get();
    }
    void To(const TexN& t, const nri::AccessLayoutStage& s)
    {
        if (Same(t.state, s) && !Same(s, kUav)) return;
        nri::TextureBarrierDesc b = {};
        b.texture = t.tex, b.before = t.state, b.after = s, b.mipNum = nri::REMAINING, b.layerNum = nri::REMAINING;
        tb.push_back(b);
        t.state = s;
    }
    void To(const BufN& t, nri::AccessBits a, nri::StageBits s)
    {
        if (t.state.access == a && a != nri::AccessBits::SHADER_RESOURCE_STORAGE) return;
        if (std::find(used.begin(), used.end(), &t) == used.end()) used.push_back(&t);
        nri::BufferBarrierDesc b = {};
        b.buffer = t.buf, b.before = t.state, b.after = {a, s};
        bb.push_back(b);
        t.state = b.after;
    }
    void Flush()
    {
        if (tb.empty() && bb.empty()) return;
        nri::BarrierDesc b = {};
        static const bool full = EnvFlag("NFRUX_FULL_BARRIERS", false);  // diagnosis
        nri::GlobalBarrierDesc g = {{nri::AccessBits::SHADER_RESOURCE_STORAGE | nri::AccessBits::COPY_DESTINATION, nri::StageBits::ALL}, {nri::AccessBits::SHADER_RESOURCE_STORAGE | nri::AccessBits::SHADER_RESOURCE | nri::AccessBits::COPY_SOURCE | nri::AccessBits::COPY_DESTINATION, nri::StageBits::ALL}};
        if (full) b.globals = &g, b.globalNum = 1;
        b.textures = tb.data(), b.textureNum = uint32_t(tb.size()), b.buffers = bb.data(), b.bufferNum = uint32_t(bb.size());
        n.CmdBarrier(*cmd, b);
        tb.clear(), bb.clear();
    }
    // Dispatches are recorded in groups (PassN::Dispatch): one that binds nothing another of the group writes, and writes nothing
    // another binds, joins it; the group's barriers are recorded together before its dispatches. Anything else drains it first.
    struct Pending { PassN* pass; nri::DescriptorSet* set; uint32_t gx, gy, gz, pushBytes; uint32_t push[4]; };
    std::vector<Pending> pending;
    uint32_t group = 1, dispatchSerial = 0;
    const bool grouping = !EnvFlag("NFRUX_FULL_BARRIERS", false) && !EnvFlag("NFRUX_TEST_NO_GROUPS", false);
    void Drain()
    {
        if (pending.empty()) return;
        Flush();
        for (const Pending& p : pending)
        {
            if (boundLayout != p.pass->layout)  // passes that share a layout keep its descriptor set bound across their pipelines
            {
                n.CmdSetPipelineLayout(*cmd, nri::BindPoint::COMPUTE, *p.pass->layout);
                boundLayout = p.pass->layout, boundSet = nullptr;
            }
            if (boundPass != p.pass)  // the passes of a frame repeat back to back, one a timestep
            {
                n.CmdSetPipeline(*cmd, *p.pass->pipeline);
                boundPass = p.pass;
            }
            if (boundSet != p.set)
            {
                nri::SetDescriptorSetDesc sd = {0, p.set, nri::BindPoint::COMPUTE};
                n.CmdSetDescriptorSet(*cmd, sd);
                boundSet = p.set;
            }
            if (p.pushBytes)
            {
                nri::SetRootConstantsDesc rc = {0, p.push, p.pushBytes, 0, nri::BindPoint::COMPUTE};
                n.CmdSetRootConstants(*cmd, rc);
            }
            if (timed && !markCount) MarkRaw("begin");
            n.CmdDispatch(*cmd, {p.gx, p.gy, p.gz});
            if (timed) MarkRaw(p.pass->name.c_str());
        }
        pending.clear();
        ++group;
    }
    void Copy(const Texture& s, uint32_t sx, uint32_t sy, const Texture& d, uint32_t dx, uint32_t dy, uint32_t w, uint32_t h)
    {
        auto &a = static_cast<const TexN&>(s), &b = static_cast<const TexN&>(d);
        Drain();
        To(a, kSrc), To(b, kDst), Flush();
        nri::TextureRegionDesc rs = {}, rd = {};
        rs.x = nri::Dim_t(sx), rs.y = nri::Dim_t(sy), rd.x = nri::Dim_t(dx), rd.y = nri::Dim_t(dy);
        rs.width = rd.width = nri::Dim_t(w), rs.height = rd.height = nri::Dim_t(h), rs.depth = rd.depth = 1;
        n.CmdCopyTexture(*cmd, *b.tex, &rd, *a.tex, &rs);
    }
    void CopyTexture(const Texture& s, const Texture& d, uint32_t x, uint32_t y) override
    {
        Copy(s, 0, 0, d, x, y, std::min(s.width, d.width - x), std::min(s.height, d.height - y));
    }
    void CopyRect(const Texture& s, uint32_t sx, uint32_t sy, const Texture& d, uint32_t dx, uint32_t dy, uint32_t w, uint32_t h) override
    {
        if (sx >= s.width || sy >= s.height || dx >= d.width || dy >= d.height) return;
        Copy(s, sx, sy, d, dx, dy, std::min({w, s.width - sx, d.width - dx}), std::min({h, s.height - sy, d.height - dy}));
    }
    // A word into one of the host's buffers (D3D12: in COPY_DEST, as Streamline gives it).
    void WriteWord(void* buffer, uint32_t value, uint64_t offset) override
    {
        Drain();
        if (isVk)
        {
            const auto vc = static_cast<VkCommandBuffer>(nativeCmd);
            const auto barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(vk.gdpa(vk.device, "vkCmdPipelineBarrier"));
            const auto fill = reinterpret_cast<PFN_vkCmdFillBuffer>(vk.gdpa(vk.device, "vkCmdFillBuffer"));
            VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
            barrier(vc, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
            fill(vc, reinterpret_cast<VkBuffer>(buffer), offset, 4, value);
            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            barrier(vc, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
            return;
        }
        auto* list = static_cast<ID3D12GraphicsCommandList*>(nativeCmd);
        auto* res = static_cast<ID3D12Resource*>(buffer);
        ID3D12GraphicsCommandList2* l2 = nullptr;
        if (FAILED(list->QueryInterface(__uuidof(ID3D12GraphicsCommandList2), reinterpret_cast<void**>(&l2)))) return;
        const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER p = {res->GetGPUVirtualAddress() + offset, value};
        l2->WriteBufferImmediate(1, &p, nullptr);
        l2->Release();
    }
    void CopyRegion(const Texture& s, uint32_t x, uint32_t y, const Texture& d) override { Copy(s, x, y, d, 0, 0, d.width, d.height); }
    // A host buffer of 0xff bytes: 1.0 in R8, ~0 in the scatter keys.
    bool Ones(uint64_t size)
    {
        if (ones && onesSize >= size) return true;
        if (ones) old.push_back(ones);  // maybe in flight: freed with the device
        ones = Committed(size, nri::MemoryLocation::HOST_UPLOAD, nri::BufferUsageBits::NONE);  // an older, smaller one is in flight: kept
        if (!ones) return false;
        onesSize = size;
        if (void* p = n.MapBuffer(*ones, 0, nri::WHOLE_SIZE)) memset(p, 0xff, size), n.UnmapBuffer(*ones);
        return true;
    }
    void Clear(const Texture& t, float) override
    {
        auto& a = static_cast<const TexN&>(t);
        const uint32_t pitch = (t.width * TexelSize(t.format) + 255) & ~255u;
        if (!Ones(uint64_t(pitch) * t.height)) return;
        Drain();
        To(a, kDst), Flush();
        nri::TextureDataLayoutDesc l = {0, pitch, pitch * t.height};
        nri::TextureRegionDesc r = {};
        r.width = nri::WHOLE_SIZE, r.height = nri::WHOLE_SIZE, r.depth = 1;
        n.CmdUploadBufferToTexture(*cmd, *a.tex, r, *ones, l);
    }
    void Fill(const Buffer& b, uint32_t) override
    {
        auto& a = static_cast<const BufN&>(b);
        if (!Ones(a.size)) return;
        Drain();
        To(a, nri::AccessBits::COPY_DESTINATION, nri::StageBits::COPY), Flush();
        n.CmdCopyBuffer(*cmd, *a.buf, 0, *ones, 0, a.size);
    }
    void Run(Network* const* nets, uint32_t count)
    {
        // The markers wait for the real size: the self-check's network is 64 wide, and a driver may take that and not the other.
        bool real = false;
        for (uint32_t i = 0; i < count; ++i) real = real || static_cast<NetN&>(*nets[i]).width > 64;
        if (real && !ran) ran = true, firstRun = finished;
        static const bool die = Env("NFRUX_TEST_DIE_AT_RUN") != nullptr;  // tests: set before the process starts
        if (real && die) TerminateProcess(GetCurrentProcess(), 99);  // as a driver crash would
        Drain();
        for (uint32_t i = 0; i < count; ++i)
        {
            auto& x = static_cast<NetN&>(*nets[i]);
            To(*x.in, x.cuda ? nri::AccessBits::SHADER_RESOURCE_STORAGE : nri::AccessBits::SHADER_RESOURCE, nri::StageBits::COMPUTE_SHADER);
            if (x.directParams)
                for (auto& t : x.tex) To(*t, kUav);
            else
                for (auto& o : x.out) To(*o, nri::AccessBits::SHADER_RESOURCE_STORAGE, nri::StageBits::COMPUTE_SHADER);
        }
        Flush();
        if (isVk)
        {
            std::vector<CudaVulkanGraph*> cg;
            std::vector<uint64_t>         ci;
            std::vector<std::array<uint64_t, 2>> co;
            uint32_t pitch = 0;
            for (uint32_t i = 0; i < count; ++i)
            {
                auto& x = static_cast<NetN&>(*nets[i]);
                if (!x.cudaVk) continue;
                cg.push_back(x.cudaVk.get()), ci.push_back(x.cudaBuf[0].address), co.push_back({x.cudaBuf[1 + x.order[0]].address, x.cudaBuf[1 + x.order[1]].address}), pitch = x.pitch;
            }
            if (!cg.empty()) CudaVulkanGraph::Record(static_cast<VkCommandBuffer>(nativeCmd), cg.data(), ci.data(), reinterpret_cast<const uint64_t(*)[2]>(co.data()), uint32_t(cg.size()), pitch);
            std::vector<Network*> rest;
            for (uint32_t i = 0; i < count; ++i) if (!static_cast<NetN&>(*nets[i]).cudaVk) rest.push_back(nets[i]);
            const uint32_t all = count;
            Network* const* allNets = nets;
            nets = rest.data(), count = uint32_t(rest.size());
            if (count)
            {
            const ModelBindings mb = GetModelBindings();
            std::vector<std::array<ffx_ml::ExternalTensor, 3>> t(count);
            std::vector<ffx_ml::Graph*> g(count);
            std::vector<const ffx_ml::ExternalTensor*> sets(count);
            std::vector<uint32_t> counts(count, 3);
            for (uint32_t i = 0; i < count; ++i)
            {
                auto& x = static_cast<NetN&>(*nets[i]);
                auto  b = [&](const BufN& f) { return VkBuffer(n.GetBufferNativeObject(f.buf)); };
                t[i][0] = {mb.input, b(*x.in), 0};
                for (uint32_t k = 0; k < 2; ++k)
                {
                    auto& out = t[i][k + 1];
                    // The image shader ignores the buffer slot, but the descriptor still needs a valid buffer.
                    out = {k == 0 ? mb.params : mb.gate, x.directParams ? t[i][0].buffer : b(*x.out[k]), 0};
                    if (x.directParams) out.image = VkImageView(n.GetDescriptorNativeObject(x.tex[k]->uav));
                }
                g[i] = x.vk.get(), sets[i] = t[i].data();
            }
            if (count == 1) g[0]->Record(static_cast<VkCommandBuffer>(nativeCmd), sets[0], 3);
            else ffx_ml::Graph::RecordInterleaved(static_cast<VkCommandBuffer>(nativeCmd), g.data(), sets.data(), counts.data(), count);
            }
            nets = allNets, count = all;
        }
        else
        {
            std::vector<CudaGraph*> cg;
            std::vector<D3D12_GPU_VIRTUAL_ADDRESS> ci;
            std::vector<std::array<ID3D12Resource*, 2>> co;
            uint32_t pitch = 0;
            for (uint32_t i = 0; i < count; ++i)
            {
                auto& x = static_cast<NetN&>(*nets[i]);
                if (!x.cuda) continue;
                auto r = [&](const BufN& f) { return reinterpret_cast<ID3D12Resource*>(n.GetBufferNativeObject(f.buf)); };
                cg.push_back(x.cuda.get()), ci.push_back(r(*x.in)->GetGPUVirtualAddress()), co.push_back({r(*x.out[x.order[0]]), r(*x.out[x.order[1]])}), pitch = x.pitch;
            }
            std::vector<ID3D12Resource* const*> op;
            for (auto& o : co) op.push_back(o.data());
            if (!cg.empty()) CudaGraph::Record(static_cast<ID3D12GraphicsCommandList*>(nativeCmd), cg.data(), ci.data(), op.data(), uint32_t(cg.size()), pitch);
            // The dot4 / integer kernels: the batch's networks layer by layer (one barrier batch a layer, their dispatches side by side).
            std::vector<const D3D12Graph*> dg;
            std::vector<D3D12_GPU_VIRTUAL_ADDRESS> di;
            std::vector<std::array<ID3D12Resource*, 2>> dout;
            std::vector<std::array<D3D12_GPU_DESCRIPTOR_HANDLE, 2>> imageOutputs;
            if (imageHeap) imageOutputs.resize(count);
            bool images = false;
            auto* const list = static_cast<ID3D12GraphicsCommandList*>(nativeCmd);
            for (uint32_t i = 0; i < count; ++i)
            {
                auto& x = static_cast<NetN&>(*nets[i]);
                if (x.cuda) continue;
                auto  r = [&](const BufN& f) { return reinterpret_cast<ID3D12Resource*>(n.GetBufferNativeObject(f.buf)); };
                dg.push_back(x.d3d.get());
                di.push_back(r(*x.in)->GetGPUVirtualAddress());
                if (!x.directParams)
                    dout.push_back({r(*x.out[x.order[0]]), r(*x.out[x.order[1]])});
                else
                {
                    assert(imageDescriptorsUsed + 2 <= kImageDescriptors);
                    auto& descriptors = imageOutputs[dg.size() - 1];
                    const auto host = imageHeap->GetCPUDescriptorHandleForHeapStart();
                    const auto gpu = imageHeap->GetGPUDescriptorHandleForHeapStart();
                    for (uint32_t j = 0; j < 2; ++j)
                    {
                        const SIZE_T offset = (slot * kImageDescriptors + imageDescriptorsUsed++) * imageDescriptorSize;
                        d3d->CopyDescriptorsSimple(1, {host.ptr + offset}, {SIZE_T(n.GetDescriptorNativeObject(x.tex[x.order[j]]->uav))},
                                                   D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                        descriptors[j] = {gpu.ptr + offset};
                    }
                    dout.emplace_back();
                    images = true;
                }
                pitch = x.pitch;
            }
            std::vector<ID3D12Resource* const*> dp;
            for (auto& o : dout) dp.push_back(o.data());
            if (images)
            {
                ID3D12DescriptorHeap* heap = imageHeap.Get();
                list->SetDescriptorHeaps(1, &heap);
            }
            if (!dg.empty())
                D3D12Graph::RecordBatch(list, dg.data(), di.data(), dp.data(), uint32_t(dg.size()), pitch, images ? imageOutputs.data() : nullptr);
            if (images && descriptorPoolReady)
                n.CmdSetDescriptorPool(*cmd, *pools[slot]);
        }
        boundPass = boundLayout = boundSet = nullptr;  // the networks set their own pipelines (and D3D12 descriptor heaps) on the native list
        for (uint32_t i = 0; i < count; ++i)
            for (uint32_t k = 0; k < 2; ++k)
            {
                auto& x = static_cast<NetN&>(*nets[i]);
                if (x.directParams) continue;
                To(*x.out[k], nri::AccessBits::COPY_SOURCE, nri::StageBits::COPY), To(*x.tex[k], kDst);
            }
        Flush();
        for (uint32_t i = 0; i < count; ++i)
            for (uint32_t k = 0; k < 2; ++k)
            {
                auto& x = static_cast<NetN&>(*nets[i]);
                if (x.directParams) continue;
                nri::TextureDataLayoutDesc l = {0, x.pitch, x.pitch * x.tex[k]->height};
                nri::TextureRegionDesc r = {};
                r.width = nri::WHOLE_SIZE, r.height = nri::WHOLE_SIZE, r.depth = 1;
                n.CmdUploadBufferToTexture(*cmd, *x.tex[k]->tex, r, *x.out[k]->buf, l);
            }
    }
    void ReadBack(const Texture& t, std::shared_ptr<std::vector<uint8_t>> out) override
    {
        auto& a = static_cast<const TexN&>(t);
        const uint32_t row = t.width * TexelSize(t.format), pitch = (row + 255) & ~255u;
        Read r = {nullptr, out, pitch, row, t.height, slot, slotValue[slot], uint64_t(pitch) * t.height};
        for (auto it = freeReads.begin(); it != freeReads.end(); ++it)
            if (it->first == r.size) { r.buf = it->second, freeReads.erase(it); break; }
        if (!r.buf) r.buf = Committed(r.size, nri::MemoryLocation::HOST_READBACK, nri::BufferUsageBits::NONE);
        if (!r.buf) return;
        Drain();
        To(a, kSrc), Flush();
        nri::TextureDataLayoutDesc l = {0, pitch, pitch * t.height};
        nri::TextureRegionDesc rg = {};
        rg.width = nri::WHOLE_SIZE, rg.height = nri::WHOLE_SIZE, rg.depth = 1;
        n.CmdReadbackTextureToBuffer(*cmd, *r.buf, l, *a.tex, rg);
        reads.push_back(r);
    }
    // NFRUX_TEST_TIMES: the GPU's time after each pass; means by pass when the device ends.
    static constexpr uint32_t kMarks = 256;
    nri::QueryPool* marks = nullptr;
    nri::Buffer*    markBack = nullptr;
    bool            timed = EnvFlag("NFRUX_TEST_TIMES", false);
    uint32_t        markCount = 0;
    std::vector<std::string> markNames[kSlots];
    uint32_t        markValue[kSlots] = {};
    std::map<std::string, std::vector<float>> times;
    uint32_t        timedFrames = 0;
    void Mark(const char* label) override
    {
        if (!timed) return;
        Drain();
        MarkRaw(label);
    }
    void MarkRaw(const char* label)
    {
        if (!timed || markCount >= kMarks) return;
        if (!marks)
        {
            nri::QueryPoolDesc q = {};
            q.queryType = nri::QueryType::TIMESTAMP, q.capacity = kMarks * kSlots;
            if (!NRI_OK(n.CreateQueryPool(*dev, q, marks))) { timed = false; return; }
            markBack = Committed(uint64_t(kMarks) * kSlots * 8, nri::MemoryLocation::HOST_READBACK, nri::BufferUsageBits::NONE);
        }
        if (!markCount)
        {
            if (!markNames[slot].empty() && markBack)  // the slot's last recording has finished
                if (auto* v = static_cast<const uint64_t*>(n.MapBuffer(*markBack, 0, nri::WHOLE_SIZE)))
                {
                    const uint64_t* q = v + size_t(slot) * kMarks;
                    const double hz = TimestampHz(), ms = hz > 0 ? 1000.0 / hz : 0;  // (a wrapped D3D12 device: asked of a compute queue made for it)
                    if (markNames[slot].size() > 8 && ++timedFrames > 60)
                    {
                        static const bool byPlace = Env("NFRUX_TEST_TIMES") && atoi(Env("NFRUX_TEST_TIMES")) == 2;  // each pass by its place in the recording
                        for (size_t i = 1; i < markNames[slot].size(); ++i)
                            times[byPlace ? (i < 10 ? "0" : "") + std::to_string(i) + " " + markNames[slot][i] : markNames[slot][i]].push_back(float(double(q[i] - q[i - 1]) * ms));
                        times["(recording)"].push_back(float(double(q[markNames[slot].size() - 1] - q[0]) * ms));  // first mark to last
                    }
                    n.UnmapBuffer(*markBack);
                }
            markNames[slot].clear();
            n.CmdResetQueries(*cmd, *marks, slot * kMarks, kMarks);
        }
        markNames[slot].push_back(label);
        n.CmdEndQuery(*cmd, *marks, slot * kMarks + markCount++);
    }
    bool WaitIdle() override
    {
        bool busy = true;
        for (int ms = 0; ms < 2000 && busy && !Lost(); ++ms)
        {
            busy = false;
            for (uint32_t s = 0; s < kSlots; ++s) busy = busy || (slotValue[s] && tokens[s] != slotValue[s]);
            if (busy) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (busy) Log("work still in flight after 2 s%s", Lost() ? " (device removed)" : "");
        Poll();
        return !busy;
    }
};

TexN::~TexN() { if (srv) dev->n.DestroyDescriptor(srv); if (uav) dev->n.DestroyDescriptor(uav); if (tex) dev->n.DestroyTexture(tex); }
BufN::~BufN() { if (srv) dev->n.DestroyDescriptor(srv); if (uav) dev->n.DestroyDescriptor(uav); if (buf) dev->n.DestroyBuffer(buf); }
PassN::~PassN() { if (pipeline) dev->n.DestroyPipeline(pipeline); }
LayoutN::~LayoutN() { if (layout) dev->n.DestroyPipelineLayout(layout); }

bool PassN::Dispatch(const Bind* binds, uint32_t count, uint32_t gx, uint32_t gy, uint32_t gz)
{
    DevN& d = *dev;
    LayoutN& L = *shared;
    d.PrepareDescriptorPool();
    constexpr size_t kMaxBindings = 96;  // a batched pass binds its per-timestep resources once a timestep
    if (L.all.size() > kMaxBindings) return Log("%s: %zu bindings", name.c_str(), L.all.size()), false;
    const Bind* supplied[kMaxBindings] = {};
    const Bind* push = nullptr;
    for (uint32_t i = 0; i < count; ++i)
    {
        const uint32_t binding = binds[i].binding;
        if (binds[i].push) push = &binds[i];
        else if (binding < kMaxBindings && !supplied[binding]) supplied[binding] = &binds[i];
    }
    const auto find = [&](uint32_t binding) -> const Bind* {
        if (binding < kMaxBindings) return supplied[binding];
        for (uint32_t i = 0; i < count; ++i)
            if (!binds[i].push && binds[i].binding == binding) return &binds[i];
        return nullptr;
    };
    if (L.pushBytes && (!push || push->size != L.pushBytes || push->size > 16)) return Log("%s: root constants", name.c_str()), false;
    // Join the group unless a binding conflicts with an earlier dispatch.
    const uint32_t serial = ++d.dispatchSerial;
    bool conflict = !d.grouping;
    for (size_t i = 0; i < bindings.size() && !conflict; ++i)
    {
        const ShaderBinding& b = bindings[i];
        if (b.kind == BindKind::Sampler || b.kind == BindKind::Cbv || b.kind == BindKind::Push) continue;
        const Bind* f = find(b.binding);
        if (!f) continue;
        const bool w = b.kind == BindKind::UavTexture || b.kind == BindKind::UavBuffer;
        if (f->texture) { auto& x = static_cast<const TexN&>(*f->texture); conflict = x.group == d.group && x.dispatch != serial && (x.groupWrite || w); }
        else if (f->buffer) { auto& x = static_cast<const BufN&>(*f->buffer); conflict = x.group == d.group && x.dispatch != serial && (x.groupWrite || w); }
    }
    if (conflict) d.Drain();
    auto mark = [&](uint32_t& g, uint32_t& disp, bool& gw, bool w) {
        if (g != d.group) g = d.group, gw = false;
        gw = gw || w, disp = serial;
    };
    // Its own bindings' states (the layout's other passes' bindings are in the set, not used here).
    for (const ShaderBinding& b : bindings)
    {
        if (b.kind == BindKind::Sampler || b.kind == BindKind::Cbv || b.kind == BindKind::Push) continue;
        const Bind* f = find(b.binding);
        if (!f) return Log("%s: binding %u unbound", name.c_str(), b.binding), false;
        const bool w = b.kind == BindKind::UavTexture || b.kind == BindKind::UavBuffer;
        if (f->buffer)
        {
            auto& x = static_cast<const BufN&>(*f->buffer);
            d.To(x, w ? nri::AccessBits::SHADER_RESOURCE_STORAGE : nri::AccessBits::SHADER_RESOURCE, nri::StageBits::COMPUTE_SHADER);
            mark(x.group, x.dispatch, x.groupWrite, w);
        }
        else if (f->texture)
        {
            auto& x = static_cast<const TexN&>(*f->texture);
            d.To(x, w ? kUav : kSrv);
            mark(x.group, x.dispatch, x.groupWrite, w);
        }
    }
    // The descriptor set: the last one of this layout again if it was made in this recording from the same bindings (resources and
    // constants' bytes); else a new one.
    bool same = L.set && L.value == d.slotValue[d.slot] && L.binds.size() == L.all.size();
    for (size_t i = 0, at = 0; i < L.all.size() && same; ++i)
    {
        const ShaderBinding& b = L.all[i];
        if (b.kind == BindKind::Sampler) continue;
        const Bind* f = find(b.binding);
        const LayoutN::Saved& s = L.binds[i];
        if (!f) return Log("%s: binding %u unbound", name.c_str(), b.binding), false;
        if (b.kind == BindKind::Cbv)
            same = s.size == f->size && f->data && !memcmp(L.data.data() + at, f->data, f->size), at += s.size;
        else
            same = s.resource == (f->texture ? static_cast<const void*>(f->texture) : static_cast<const void*>(f->buffer)) && s.asUint == f->asUint;
    }
    nri::DescriptorSet* set = L.set;
    if (!same)
    {
        L.set = nullptr;
        if (!NRI_OK(d.n.AllocateDescriptorSets(*d.pools[d.slot], *layout, 0, &set, 1, 0))) return Log("%s: out of descriptor sets", name.c_str()), false;
        nri::Descriptor*               ds[kMaxBindings];
        nri::UpdateDescriptorRangeDesc up[kMaxBindings];
        L.binds.resize(L.all.size()), L.data.clear();
        for (size_t i = 0; i < L.all.size(); ++i)
        {
            const ShaderBinding& b = L.all[i];
            const Bind* f = b.kind == BindKind::Sampler ? nullptr : find(b.binding);
            L.binds[i] = {b.binding, nullptr, false, 0};
            if (b.kind == BindKind::Sampler) ds[i] = b.binding >= 1000 && b.binding < 1004 ? d.samplers[b.binding - 1000] : nullptr;
            else if (!f) return Log("%s: binding %u unbound", name.c_str(), b.binding), false;
            else if (b.kind == BindKind::Cbv)
            {
                if (!f->data || f->size > kConstantStride || d.usedConstants >= kConstants) return Log("%s: constants", name.c_str()), false;
                const uint32_t k = d.slot * kConstants + d.usedConstants++;
                memcpy(d.map + size_t(k) * kConstantStride, f->data, f->size);
                ds[i] = d.cbv[k];
                L.binds[i].size = f->size;
                L.data.insert(L.data.end(), static_cast<const uint8_t*>(f->data), static_cast<const uint8_t*>(f->data) + f->size);
            }
            else if (f->buffer)
            {
                auto& x = static_cast<const BufN&>(*f->buffer);
                ds[i] = b.kind == BindKind::UavBuffer ? x.uav : x.srv;
                L.binds[i].resource = f->buffer;
            }
            else if (f->texture)
            {
                auto& x = static_cast<const TexN&>(*f->texture);
                ds[i] = b.kind == BindKind::UavTexture ? x.uav : x.srv;
                L.binds[i].resource = f->texture, L.binds[i].asUint = f->asUint;
            }
            if (!ds[i]) return Log("%s: no view for binding %u", name.c_str(), b.binding), false;
            up[i] = {set, uint32_t(i), 0, &ds[i], 1};
        }
        d.n.UpdateDescriptorRanges(up, uint32_t(L.all.size()));
        L.set = set, L.value = d.slotValue[d.slot];
    }
    DevN::Pending p = {this, set, gx, gy, gz, push ? uint32_t(push->size) : 0u, {}};
    if (push) memcpy(p.push, push->data, push->size);
    d.pending.push_back(p);
    if (!d.grouping) d.Drain();
    return true;
}
}  // namespace

uint32_t TexelSize(Format f)
{
    switch (f)
    {
    case Format::R8Unorm: return 1;
    case Format::RGBA16Float: return 8;
    default: return 4;
    }
}
// With NFRUX_TEST_D3D12_MESSAGES: every barrier on lists of this kind, the host's and NFRUX's.
using BarrierFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*);
static BarrierFn g_barrier;
static void STDMETHODCALLTYPE LoggedBarrier(ID3D12GraphicsCommandList* l, UINT n, const D3D12_RESOURCE_BARRIER* b)
{
    static std::atomic<int> count;
    for (UINT i = 0; i < n && count < 4000; ++i)
        if (b[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION && count++ < 4000)
        {
            wchar_t name[128] = L"?", list[128] = L"?";
            UINT s = sizeof(name) - 2;
            if (b[i].Transition.pResource) b[i].Transition.pResource->GetPrivateData(WKPDID_D3DDebugObjectNameW, &s, name);
            s = sizeof(list) - 2;
            l->GetPrivateData(WKPDID_D3DDebugObjectNameW, &s, list);
            if (!wcsstr(list, L"dlssg") && !wcsstr(name, L"PreUI") && !wcsstr(name, L"GBufferMotion") && !wcsstr(name, L"clone.tag")) { --count; continue; }
            char an[128] = "?";
            s = sizeof(an) - 1;
            if (name[0] == L'?' && b[i].Transition.pResource) b[i].Transition.pResource->GetPrivateData(WKPDID_D3DDebugObjectName, &s, an);
            Log("barrier%s %p %ls: %ls %s %x -> %x", t_recording ? " (NFRUX)" : "", (void*)l, list, name, an, b[i].Transition.StateBefore, b[i].Transition.StateAfter);
        }
    g_barrier(l, n, b);
}
void LogBarriers(ID3D12GraphicsCommandList* list)
{
    static const bool on = Env("NFRUX_TEST_D3D12_MESSAGES") != nullptr;  // read once: this runs at every recording
    if (g_barrier || !on) return;
    void** v = *reinterpret_cast<void***>(list);
    DWORD old;
    if (!VirtualProtect(&v[26], 8, PAGE_READWRITE, &old)) return;
    g_barrier = reinterpret_cast<BarrierFn>(v[26]), v[26] = reinterpret_cast<void*>(LoggedBarrier);
    VirtualProtect(&v[26], 8, old, &old);
}void LogD3D12Messages(ID3D12Device* device)
{
        if (Env("NFRUX_TEST_D3D12_MESSAGES"))  // the host runs the debug layer: its messages into the log, while NFRUX records or not
        {
            ID3D12InfoQueue1* q = nullptr;
            if (SUCCEEDED(device->QueryInterface(__uuidof(ID3D12InfoQueue1), reinterpret_cast<void**>(&q))))
            {
                for (auto s : {D3D12_MESSAGE_SEVERITY_CORRUPTION, D3D12_MESSAGE_SEVERITY_ERROR, D3D12_MESSAGE_SEVERITY_WARNING}) q->SetBreakOnSeverity(s, FALSE);
                DWORD cookie = 0;
                const HRESULT hr = q->RegisterMessageCallback([](D3D12_MESSAGE_CATEGORY, D3D12_MESSAGE_SEVERITY s, D3D12_MESSAGE_ID id, LPCSTR text, void*) {
                    static std::atomic<int> n[2048];
                    if (s <= D3D12_MESSAGE_SEVERITY_WARNING && uint32_t(id) < 2048 && n[id]++ < 6) Log("D3D12 %s %d%s: %s", s <= D3D12_MESSAGE_SEVERITY_ERROR ? "error" : "warning", int(id), t_recording ? " (in NFRUX)" : "", text);
                }, D3D12_MESSAGE_CALLBACK_FLAG_NONE, nullptr, &cookie);
                Log("D3D12 messages are logged (%08lx)", hr);
                q->Release();
            }
            else Log("no D3D12 debug layer on the host's device");
        }
}
std::unique_ptr<Device> CreateNriD3D12Device(ID3D12Device* device)
{
    auto d = std::make_unique<DevN>();
    return d->InitD3D12(device) ? std::move(d) : nullptr;
}
std::unique_ptr<Device> CreateNriVulkanDevice(const VulkanHost& host)
{
    auto d = std::make_unique<DevN>();
    return d->InitVulkan(host) ? std::move(d) : nullptr;
}
}  // namespace nfrux
