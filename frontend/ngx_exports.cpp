// nvngx_dlssg.dll: the NGX entry points of frame generation (feature 11) for D3D12 and Vulkan. SPDX-License-Identifier: MIT
#include "marker.h"
#include "ml/cuda_vulkan.h"
#include "frame_generator.h"

#include "../core/log.h"
#include "../core/ml/vulkan_network.h"
#include "../loader/ngx.h"
#include "rhi_nri.h"
#include "vkd3d_interop.h"

#include <windows.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

using namespace nfrux;
#define NFRUX_EXPORT extern "C" __declspec(dllexport) NgxResult __cdecl

namespace
{
std::mutex g_mutex;
struct Vk { VkInstance i = VK_NULL_HANDLE; VkPhysicalDevice pd = VK_NULL_HANDLE; VkDevice d = VK_NULL_HANDLE; PFN_vkGetInstanceProcAddr gi = nullptr; PFN_vkGetDeviceProcAddr gd = nullptr; } g_vk;
uint32_t g_vkMl = 0;          // known enabled (NFRUX_SetVulkanFeatures)
uint32_t g_vkApi = 0;         // the game's instance apiVersion, when the loader saw it (0: not)
bool     g_vkKnown = false;
VkDevice g_vkDevice = VK_NULL_HANDLE;
using Interop = Microsoft::WRL::ComPtr<Vkd3dInterop>;
struct Backend
{
    Interop interop;
    std::shared_ptr<FrameGenerator> fg, retiredInterop;
    bool UsesInterop() const { return interop && !retiredInterop; }
    bool vulkan = false;  // NGX API used by the caller
};
struct Feature { NgxHandle handle; Backend backend; void* host; };
// Never destroyed: at process exit the devices may be gone already.
auto& g_features = *new std::map<unsigned, std::unique_ptr<Feature>>;  // by id: callers may hand back their own handle object with it (OptiScaler)
auto& g_warm = *new std::map<void*, Backend>;  // released features' generators, by host device, for the next create
unsigned g_next = 0x4e460001;

uint32_t MaxFrames()
{
    const char* v = Env("NFRUX_MAX_FRAMES");
    if (v) return std::clamp(atoi(v), 1, int(kMaxGenerated));
    const char* m = Option("general", "maxmultiplier");  // 2 to 6, "4" or "4x"
    return m && atoi(m) ? std::clamp(atoi(m) - 1, 1, int(kMaxGenerated)) : kMaxGenerated;
}
std::unique_ptr<Device> DeviceForVk()
{
    if (!g_vk.d) return nullptr;
    VulkanHost h;
    h.instance = g_vk.i, h.physicalDevice = g_vk.pd, h.device = g_vk.d, h.gipa = g_vk.gi, h.gdpa = g_vk.gd;
    if (HMODULE m = GetModuleHandleA("vulkan-1.dll"); m && (!h.gipa || !h.gdpa))
        h.gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(m, "vkGetInstanceProcAddr")),
        h.gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(GetProcAddress(m, "vkGetDeviceProcAddr"));
    if (!h.gipa || !h.gdpa) return nullptr;
    VkPhysicalDeviceProperties p = {};
    reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(h.gipa(h.instance, "vkGetPhysicalDeviceProperties"))(h.physicalDevice, &p);
    // Only what is known to be enabled on the game's device is used (DESIGN, "Vulkan features"):
    // - the loader saw vkCreateDevice (and vkCreateInstance): exactly what was enabled there, its own additions included;
    // - else Streamline made the device: its contract (sl.interposer's vkCreateDevice, or slGetFeatureRequirements when hooked by hand)
    //   is an instance of Vulkan 1.3 and bufferDeviceAddress, timelineSemaphore, descriptorIndexing. VK_NVX_binary_import counts when its
    //   commands resolve on this device (they do not for an extension not enabled). Nothing else: CUDA kernels or the integer network;
    // - else nothing is known: no frame generation.
    const uint32_t gpuMinor = VK_API_VERSION_MINOR(p.apiVersion);
    if (g_vkKnown && g_vkDevice == g_vk.d)
    {
        h.mlFeatures   = g_vkMl;
        h.minorVersion = g_vkApi ? std::min(gpuMinor, VK_API_VERSION_MINOR(g_vkApi)) : GetModuleHandleA("sl.interposer.dll") ? std::min(gpuMinor, 3u) : 0;
        Log("Vulkan: the device's features as created (ml 0x%x), Vulkan 1.%u", h.mlFeatures, h.minorVersion);
    }
    else if (GetModuleHandleA("sl.interposer.dll"))
    {
        h.minorVersion = std::min(gpuMinor, 3u);
        if (CudaVulkanGraph::Supported(h.device, h.gdpa)) h.mlFeatures |= kFeatureCudaLaunch;
        Log("Vulkan: Streamline's device: Vulkan 1.%u, buffer addresses%s", h.minorVersion, h.mlFeatures & kFeatureCudaLaunch ? ", CUDA launches" : "; no CUDA launches");
    }
    else return Log("Vulkan: the game's device features are unknown (no Streamline, no NFRUX loader): no frame generation"), nullptr;
    if (h.minorVersion < 2) return Log("Vulkan 1.2 is needed (the game's instance asked for 1.%u)", h.minorVersion), nullptr;
    return CreateNriVulkanDevice(h);
}
std::unique_ptr<Device> DeviceForD3D12Interop(ID3D12Device* device, Interop& interop)
{
    const char* preference = Env("NFRUX_D3D12_VULKAN");
    if (!preference || !strcmp(preference, "auto") || !strcmp(preference, "0"))
        return nullptr;
    if (FAILED(device->QueryInterface(IID_PPV_ARGS(&interop))))
    {
        Log("D3D12 Vulkan interop: vkd3d-proton interface unavailable");
        return nullptr;
    }
    const auto native = [&](const char* reason) -> std::unique_ptr<Device> {
        Log("D3D12 Vulkan interop unavailable: %s", reason);
        interop.Reset();
        return nullptr;
    };
    VulkanHost h;
    const VkPhysicalDeviceFeatures2* features = nullptr;
    if (FAILED(interop->GetVulkanHandles(&h.instance, &h.physicalDevice, &h.device)) ||
        !h.instance || !h.physicalDevice || !h.device ||
        FAILED(interop->GetDeviceFeatures(&features)) || !features)
        return native("device handles or enabled Vulkan features");
    static const HMODULE loader = LoadLibraryA("vulkan-1.dll");
    h.gipa = loader ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(loader, "vkGetInstanceProcAddr")) : nullptr;
    if (!h.gipa) return native("Vulkan loader");
    h.gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(h.gipa(h.instance, "vkGetDeviceProcAddr"));
    const auto getProps = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(h.gipa(h.instance, "vkGetPhysicalDeviceProperties"));
    if (!h.gdpa || !getProps) return native("Vulkan entry points");
    VkPhysicalDeviceProperties props = {};
    getProps(h.physicalDevice, &props);
    // vkd3d-proton reports the feature chain used at device creation.
    using namespace ffx_ml;
    bool bufferAddress = false, timeline = false;
    for (auto* it = reinterpret_cast<const VkBaseInStructure*>(features->pNext); it; it = it->pNext)
    {
        if (it->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
        {
            const auto& f = *reinterpret_cast<const VkPhysicalDeviceVulkan12Features*>(it);
            bufferAddress = f.bufferDeviceAddress, timeline = f.timelineSemaphore;
            if (f.shaderInt8) h.mlFeatures |= FEATURE_SHADER_INT8;
            if (f.storageBuffer8BitAccess) h.mlFeatures |= FEATURE_STORAGE_BUFFER_8BIT;
            if (f.vulkanMemoryModel) h.mlFeatures |= FEATURE_VULKAN_MEMORY_MODEL;
        }
        if (it->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES)
        {
            const auto& f = *reinterpret_cast<const VkPhysicalDeviceVulkan13Features*>(it);
            if (!f.synchronization2) return native("synchronization2");
            h.minorVersion = 3;
            if (f.shaderIntegerDotProduct) h.mlFeatures |= FEATURE_INTEGER_DOT_PRODUCT;
            if (f.subgroupSizeControl && f.computeFullSubgroups) h.mlFeatures |= FEATURE_SUBGROUP_SIZE_CONTROL;
        }
    }
    if (!bufferAddress || !timeline || h.minorVersion < 3 || VK_API_VERSION_MINOR(props.apiVersion) < 3 ||
        !(h.mlFeatures & FEATURE_INTEGER_DOT_PRODUCT))
    {
        Log("D3D12 interop caps: bufferAddress %d, timeline %d, features 0x%x, Vulkan 1.%u / 1.%u", bufferAddress, timeline,
            h.mlFeatures, h.minorVersion, VK_API_VERSION_MINOR(props.apiVersion));
        return native("required Vulkan features");
    }
    UINT count = 0;
    if (FAILED(interop->GetDeviceExtensions(&count, nullptr))) return native("enabled extension count");
    std::vector<const char*> extensions(count);
    if (FAILED(interop->GetDeviceExtensions(&count, extensions.data()))) return native("enabled extensions");
    h.deviceExtensions = extensions.data(), h.deviceExtensionCount = count;
    auto dev = CreateNriVulkanDevice(h);
    if (!dev) return native("Vulkan device wrapper");
    Log("D3D12: using vkd3d-proton Vulkan command-list interop (%04x:%04x, ml 0x%x)", props.vendorID, props.deviceID, h.mlFeatures);
    return dev;
}
NgxResult Add(void* host, bool vulkan, NgxHandle** out)
{
    LogOptions();
    auto f    = std::make_unique<Feature>();
    f->handle = {g_next++}, f->host = host, f->backend.vulkan = vulkan;
    if (auto w = g_warm.find(host); w != g_warm.end())
        f->backend = std::move(w->second), f->backend.fg->Restart(), g_warm.erase(w);
    else
    {
        auto* d3d = static_cast<ID3D12Device*>(host);
        auto dev = vulkan ? DeviceForVk() : DeviceForD3D12Interop(d3d, f->backend.interop);
        if (!dev && !vulkan) dev = CreateNriD3D12Device(d3d);
        if (!dev) return kNgxPlatformError;
        f->backend.fg = std::make_shared<FrameGenerator>(std::move(dev), vulkan || bool(f->backend.interop));
    }
    *out      = new NgxHandle(f->handle);  // the caller's; never freed, as callers may read or write it after release
    Log("feature %x created (%s)", f->handle.Id, vulkan ? "Vulkan" : "D3D12");
    const unsigned id = f->handle.Id;
    g_features[id] = std::move(f);
    return kNgxSuccess;
}
// Destroyed after the lock; what the GPU still uses after 2 s is leaked.
struct Dead : std::vector<Backend>
{
    ~Dead()
    {
        auto idle = [](const std::shared_ptr<FrameGenerator>& f) { return !f || f.use_count() > 1 || f->Idle(); };
        for (auto& b : *this)
            if (!idle(b.fg) || !idle(b.retiredInterop))
                Log("still in use after 2 s: leaked"), new Backend(std::move(b));
    }
};
Feature* Find(const NgxHandle* h)
{
    if (!h) return nullptr;
    auto it = g_features.find(h->Id);
    return it == g_features.end() ? nullptr : it->second.get();
}

int Int(NgxParameter* p, const char* n, int d = 0)
{
    int i;
    if (p->Get(n, &i) == kNgxSuccess) return i;
    unsigned u;
    return p->Get(n, &u) == kNgxSuccess ? int(u) : d;
}
float Float(NgxParameter* p, const char* n, float d = 0) { float f; return p->Get(n, &f) == kNgxSuccess ? f : d; }
void* Ptr(NgxParameter* p, const char* n) { void* v = nullptr; return p->Get(n, &v) == kNgxSuccess ? v : nullptr; }
template <size_t N>
Rect GetRect(NgxParameter* p, const char (&name)[N])
{
    constexpr char prefix[] = "DLSSG.";
    char key[sizeof(prefix) + N + sizeof("SubrectHeight") - 2];
    memcpy(key, prefix, sizeof(prefix) - 1);
    memcpy(key + sizeof(prefix) - 1, name, N - 1);
    char* suffix = key + sizeof(prefix) + N - 2;
    const auto field = [&](const char* value) {
        strcpy(suffix, value);
        return uint32_t(Int(p, key));
    };
    // The size first: without one (most images, most hosts) the base is read nowhere (Whole, RegionOf, put), so it is not asked for.
    Rect r;
    r.w = field("SubrectWidth"), r.h = field("SubrectHeight");
    if (r.w || r.h) r.x = field("SubrectBaseX"), r.y = field("SubrectBaseY");
    return r;
}
// The states the host's images were tagged with (the loader's, NFRUX_NoteState). Else the guide's NON_PIXEL_SHADER_RESOURCE.
std::mutex g_stateMutex;
std::map<void*, uint32_t> g_states;
ExternalImage Image12(NgxParameter* p, const char* n)
{
    ID3D12Resource* r = nullptr;
    if (p->Get(n, &r) != kNgxSuccess || !r) r = static_cast<ID3D12Resource*>(Ptr(p, n));
    ExternalImage e;
    if (!r) return e;
    const D3D12_RESOURCE_DESC d = r->GetDesc();
    e.handle = r, e.format = d.Format, e.width = uint32_t(d.Width), e.height = d.Height, e.state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    if (strcmp(n, "DLSSG.Backbuffer") && strcmp(n, "DLSSG.OutputInterpolated") && strcmp(n, "DLSSG.OutputReal"))  // Streamline's own, never tags (and an address may be a freed tag's)
    {
        std::lock_guard<std::mutex> lock(g_stateMutex);
        if (auto it = g_states.find(r); it != g_states.end()) e.state = it->second;
    }
    // Streamline's copies of tags valid only when tagged stay in COPY_DEST (seen under the debug layer), not in the guide's state.
    wchar_t name[128] = {};
    UINT size = sizeof(name) - sizeof(wchar_t);
    if (SUCCEEDED(r->GetPrivateData(WKPDID_D3DDebugObjectNameW, &size, name)) && wcsstr(name, L"clone.tagVolatile")) e.state = D3D12_RESOURCE_STATE_COPY_DEST;
    return e;
}
ExternalImage ImageVk(NgxParameter* p, const char* n)
{
    auto* r = static_cast<NgxResourceVk*>(Ptr(p, n));
    ExternalImage e;
    if (!r || r->Type != 0 || !r->R.Image.Image) return e;
    e.handle = reinterpret_cast<void*>(r->R.Image.Image), e.format = r->R.Image.Format, e.width = r->R.Image.Width, e.height = r->R.Image.Height;
    e.state = r->ReadWrite ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    return e;
}
EvalInputs Read(NgxParameter* p, bool vk)
{
    auto image = [&](const char* n) { return vk ? ImageVk(p, n) : Image12(p, n); };
    EvalInputs in;
    in.back = image("DLSSG.Backbuffer"), in.output = image("DLSSG.OutputInterpolated"), in.outputReal = image("DLSSG.OutputReal");
    in.index = uint32_t(std::max(1, Int(p, "DLSSG.MultiFrameIndex", 1)));
    in.backRect = GetRect(p, "InputBackbuffer");
    if (!in.backRect.w) in.backRect = GetRect(p, "Backbuffer");  // the older name
    in.outRect = GetRect(p, "OutputInterpolated"), in.realRect = GetRect(p, "OutputReal");
    in.onlyInside = (Int(p, "DLSSG.EvalFlags") & 1) != 0;
    // Evaluate only copies an already-generated image (or the backbuffer)
    // for subsequent indices. Geometry, tags and history belong to index 1.
    if (in.index > 1)
        return in;

    in.hudless = image("DLSSG.HUDLess"), in.ui = image("DLSSG.UI"), in.uiAlpha = image("DLSSG.UIAlpha"), in.noWarp = image("DLSSG.NoWarp");
    in.depth = image("DLSSG.Depth"), in.motion = image("DLSSG.MVecs"), in.distortion = image("DLSSG.BidirectionalDistortionField");
    in.distortionRect = GetRect(p, "BidirectionalDistortionField"), in.motionJittered = Int(p, "DLSSG.MvecJittered") != 0, in.menuDetection = Int(p, "DLSSG.MenuDetectionEnabled") != 0;
    if (Int(p, "DLSSG.BidirectionalDistortionFieldLowPrecision.IsLowPrecision"))
        in.distortionScale = Float(p, "DLSSG.BidirectionalDistortionFieldLowPrecision.Scale", 1), in.distortionBias = Float(p, "DLSSG.BidirectionalDistortionFieldLowPrecision.Bias");
    in.cameraMotion = Int(p, "DLSSG.CameraMotionIncluded", 1) != 0;
    in.dynamicResolution = Int(p, "DLSSG.DynamicResolution") != 0;
    in.internalWidth = uint32_t(Int(p, "DLSSG.InternalWidth")), in.internalHeight = uint32_t(Int(p, "DLSSG.InternalHeight"));
    unsigned long long id = 0;
    if (p->Get("DLSSG.BackbufferFrameID", &id) == kNgxSuccess) in.frameId = id;
    if (vk)
    {
        auto* b = static_cast<NgxResourceVk*>(Ptr(p, "DLSSG.OutputDisableInterpolation"));
        if (b && b->Type == 1) in.disable = reinterpret_cast<void*>(b->R.Buffer.Buffer);
    }
    else
    {
        ID3D12Resource* b = nullptr;
        if (p->Get("DLSSG.OutputDisableInterpolation", &b) != kNgxSuccess || !b) b = static_cast<ID3D12Resource*>(Ptr(p, "DLSSG.OutputDisableInterpolation"));
        if (b && b->GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) in.disable = b;
    }
    in.hudlessRect = GetRect(p, "HUDLess"), in.uiRect = GetRect(p, "UI"), in.uiAlphaRect = GetRect(p, "UIAlpha");
    in.noWarpRect = GetRect(p, "NoWarp"), in.depthRect = GetRect(p, "Depth"), in.motionRect = GetRect(p, "MVecs");
    in.mvScale[0] = Float(p, "DLSSG.MvecScaleX", 1), in.mvScale[1] = Float(p, "DLSSG.MvecScaleY", 1);
    if (Int(p, "DLSSG.InvertXAxis")) in.mvScale[0] = -in.mvScale[0];
    if (Int(p, "DLSSG.InvertYAxis")) in.mvScale[1] = -in.mvScale[1];
    in.jitter[0] = Float(p, "DLSSG.JitterOffsetX"), in.jitter[1] = Float(p, "DLSSG.JitterOffsetY");
    in.cameraNear = Float(p, "DLSSG.CameraNear", 0.1f), in.cameraFar = Float(p, "DLSSG.CameraFar", 1000.0f), in.fovY = Float(p, "DLSSG.CameraFOV", 1.0f);
    in.depthInverted = Int(p, "DLSSG.DepthInverted") != 0, in.hdr = Int(p, "DLSSG.ColorBuffersHDR") != 0, in.reset = Int(p, "DLSSG.Reset") != 0;
    in.notRendering = Int(p, "DLSSG.NotRenderingGameFrames") != 0, in.ortho = Int(p, "DLSSG.OrthoProjection") != 0;
    in.count = uint32_t(std::max(1, Int(p, "DLSSG.MultiFrameCount", 1)));
    if (auto* m = static_cast<const float*>(Ptr(p, "DLSSG.CameraViewToClip"))) memcpy(in.viewToClip, m, 64);
    if (auto* m = static_cast<const float*>(Ptr(p, "DLSSG.ClipToPrevClip"))) memcpy(in.clipToPrevClip, m, 64), in.hasClipToPrevClip = true;
    static const char* const kCamera[4][3] = {{"DLSSG.CameraPosX", "DLSSG.CameraPosY", "DLSSG.CameraPosZ"}, {"DLSSG.CameraUpX", "DLSSG.CameraUpY", "DLSSG.CameraUpZ"},
                                              {"DLSSG.CameraRightX", "DLSSG.CameraRightY", "DLSSG.CameraRightZ"}, {"DLSSG.CameraFwdX", "DLSSG.CameraFwdY", "DLSSG.CameraFwdZ"}};
    for (int k = 0; k < 3; ++k)
        in.pos[k] = Float(p, kCamera[0][k]), in.up[k] = Float(p, kCamera[1][k]), in.right[k] = Float(p, kCamera[2][k]), in.fwd[k] = Float(p, kCamera[3][k]);
    return in;
}
bool ConvertInterop(Vkd3dInterop& interop, EvalInputs& in)
{
    for (auto* image : {&in.back, &in.output, &in.outputReal, &in.hudless, &in.ui, &in.uiAlpha,
                        &in.noWarp, &in.depth, &in.motion, &in.distortion})
    {
        if (!*image) continue;
        auto* resource = static_cast<ID3D12Resource*>(image->handle);
        UINT64 handle = 0, offset = 0;
        VkFormat format = VK_FORMAT_UNDEFINED;
        if (FAILED(interop.GetVulkanResourceInfo1(resource, &handle, &offset, &format)) || !handle || format == VK_FORMAT_UNDEFINED)
            return false;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        const bool output = image == &in.output || image == &in.outputReal;
        interop.GetVulkanImageLayout(resource, output ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATES(image->state), &layout);
        switch (layout)
        {
        case VK_IMAGE_LAYOUT_GENERAL:
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
            break;
        default:
            return false;
        }
        image->handle = reinterpret_cast<void*>(handle);
        image->format = format;
        image->state = layout;
    }
    if (in.disable)
    {
        UINT64 handle = 0, offset = 0;
        if (FAILED(interop.GetVulkanResourceInfo(static_cast<ID3D12Resource*>(in.disable), &handle, &offset)) || !handle)
            return false;
        in.disable = reinterpret_cast<void*>(handle);
        in.disableOffset = offset;
    }
    return true;
}
std::shared_ptr<FrameGenerator> FallBackToD3D12(const NgxHandle* h, const char* reason)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    Feature* f = Find(h);
    if (!f) return {};
    auto& b = f->backend;
    if (b.UsesInterop())
    {
        auto dev = CreateNriD3D12Device(static_cast<ID3D12Device*>(f->host));
        if (!dev) return {};
        auto native = std::make_shared<FrameGenerator>(std::move(dev), false);
        b.retiredInterop = std::exchange(b.fg, std::move(native));
        Log("D3D12: switched from Vulkan interop to D3D12 (%s)", reason);
    }
    return b.fg;
}
NgxResult Eval(void* cmd, const NgxHandle* h, NgxParameter* p)
{
    Backend backend;  // alive through this call even if released meanwhile
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        Feature* f = Find(h);
        if (!f || !p || !cmd) return f ? kNgxInvalidParameter : kNgxFeatureNotFound;
        backend = f->backend;
    }
    try
    {
        const auto in = Read(p, backend.vulkan);
        if (!backend.UsesInterop())
            return backend.fg->Evaluate(cmd, in) ? kNgxSuccess : kNgxInvalidParameter;
        auto* list = static_cast<ID3D12GraphicsCommandList*>(cmd);
        auto converted = in;
        VkCommandBuffer vk = VK_NULL_HANDLE;
        const bool resources = ConvertInterop(*backend.interop.Get(), converted);
        if (!resources || FAILED(backend.interop->BeginVkCommandBufferInterop(list, &vk)) || !vk)
        {
            auto native = FallBackToD3D12(h, resources ? "command list unavailable" : "resource unavailable");
            return native && native->Evaluate(cmd, in) ? kNgxSuccess : kNgxPlatformError;
        }
        struct EndInterop
        {
            Vkd3dInterop& interop;
            ID3D12CommandList* list;
            ~EndInterop() { interop.EndVkCommandBufferInterop(list); }
        } end{*backend.interop.Get(), list};
        return backend.fg->Evaluate(vk, converted) ? kNgxSuccess : kNgxInvalidParameter;
    }
    catch (const std::exception& x) { return Log("evaluate: %s", x.what()), kNgxPlatformError; }
}
NgxResult Release(NgxHandle* h)
{
    Dead dead;
    std::lock_guard<std::mutex> lock(g_mutex);
    Feature* f = Find(h);
    if (!f) return kNgxFeatureNotFound;
    // Kept warm for the next create, except on a Vulkan device whose end nobody reports (no loader): its address may come back.
    if (f->backend.vulkan && !g_vkKnown) dead.push_back(std::move(f->backend));
    else dead.push_back(std::exchange(g_warm[f->host], std::move(f->backend)));
    g_features.erase(h->Id);
    Log("feature released");
    return kNgxSuccess;
}
// Measured on an RTX 4070 (docs/RESULTS.md): what five outputs, networks and histories take, by display pixels.
NgxResult __cdecl EstimateVram(uint32_t, uint32_t, uint32_t w, uint32_t h, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, size_t* bytes)
{
    if (!bytes) return kNgxInvalidParameter;
    *bytes = size_t(220) * 1048576 + size_t(w) * h * 64;
    return kNgxSuccess;
}
NgxResult Populate(NgxParameter* p)
{
    if (!p) return kNgxInvalidParameter;
    p->Set("FrameGeneration.Available", 1), p->Set("FrameGeneration.NeedsUpdatedDriver", 0);
    p->Set("FrameGeneration.MinDriverVersionMajor", 0u), p->Set("FrameGeneration.MinDriverVersionMinor", 0u);
    p->Set("FrameGeneration.FeatureInitResult", int(kNgxSuccess));
    p->Set("DLSSG.MultiFrameCountMax", MaxFrames());
    p->Set("DLSSG.EstimateVRAMCallback", reinterpret_cast<void*>(&EstimateVram));
    return kNgxSuccess;
}
NgxResult Requirements(NgxFeatureRequirement* r)
{
    if (!r) return kNgxInvalidParameter;
    memset(r, 0, sizeof(*r));
    strcpy_s(r->MinOSVersion, "10.0.0");
    return kNgxSuccess;
}
void SetVk(VkInstance i, VkPhysicalDevice pd, VkDevice d, PFN_vkGetInstanceProcAddr gi, PFN_vkGetDeviceProcAddr gd)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    g_vk = {i, pd, d, gi, gd};
}
// Of one API (and device, when given): the other API's features stay.
void Drop(bool vulkan, void* host)
{
    Dead dead;
    std::lock_guard<std::mutex> lock(g_mutex);
    for (auto it = g_features.begin(); it != g_features.end();)
        if (it->second->backend.vulkan == vulkan && (!host || it->second->host == host)) { dead.push_back(std::move(it->second->backend)), it = g_features.erase(it); } else ++it;
    for (auto it = g_warm.begin(); it != g_warm.end();)
        if (it->second.vulkan == vulkan && (!host || it->first == host)) { dead.push_back(std::move(it->second)), it = g_warm.erase(it); } else ++it;
}
}  // namespace

// --- D3D12
NFRUX_EXPORT NVSDK_NGX_D3D12_Init(unsigned long long, const wchar_t*, ID3D12Device*, const void*, int) { return kNgxSuccess; }
NFRUX_EXPORT NVSDK_NGX_D3D12_Init_Ext(unsigned long long, const wchar_t*, ID3D12Device*, int, const void*) { return kNgxSuccess; }
NFRUX_EXPORT NVSDK_NGX_D3D12_Shutdown() { Drop(false, nullptr); return kNgxSuccess; }
NFRUX_EXPORT NVSDK_NGX_D3D12_Shutdown1(ID3D12Device* d) { Drop(false, d); return kNgxSuccess; }
NFRUX_EXPORT NVSDK_NGX_D3D12_GetScratchBufferSize(int, const NgxParameter*, size_t* size) { if (size) *size = 0; return kNgxSuccess; }
NFRUX_EXPORT NVSDK_NGX_D3D12_CreateFeature(ID3D12GraphicsCommandList* list, int feature, NgxParameter*, NgxHandle** out)
{
    if (feature != kFeatureFrameGeneration) return kNgxNotSupported;
    if (!list || !out) return kNgxInvalidParameter;
    ID3D12Device* d = nullptr;
    if (FAILED(list->GetDevice(__uuidof(ID3D12Device), reinterpret_cast<void**>(&d)))) return kNgxPlatformError;
    std::lock_guard<std::mutex> lock(g_mutex);
    const NgxResult r = Add(d, false, out);
    d->Release();
    return r;
}
NFRUX_EXPORT NVSDK_NGX_D3D12_EvaluateFeature(ID3D12GraphicsCommandList* list, const NgxHandle* h, NgxParameter* p, void*) { return Eval(list, h, p); }
NFRUX_EXPORT NVSDK_NGX_D3D12_ReleaseFeature(NgxHandle* h) { return Release(h); }
NFRUX_EXPORT NVSDK_NGX_D3D12_GetFeatureRequirements(void*, const void*, NgxFeatureRequirement* r) { return Requirements(r); }
NFRUX_EXPORT NVSDK_NGX_D3D12_PopulateParameters_Impl(NgxParameter* p) { return Populate(p); }
NFRUX_EXPORT NVSDK_NGX_D3D12_PopulateDeviceParameters_Impl(ID3D12Device*, NgxParameter* p) { return Populate(p); }
// --- Vulkan
NFRUX_EXPORT NVSDK_NGX_VULKAN_Init(unsigned long long, const wchar_t*, VkInstance i, VkPhysicalDevice pd, VkDevice d, PFN_vkGetInstanceProcAddr gi, PFN_vkGetDeviceProcAddr gd, const void*, int) { SetVk(i, pd, d, gi, gd); return kNgxSuccess; }
NFRUX_EXPORT NVSDK_NGX_VULKAN_Init_Ext(unsigned long long, const wchar_t*, VkInstance i, VkPhysicalDevice pd, VkDevice d, int, const void*) { SetVk(i, pd, d, nullptr, nullptr); return kNgxSuccess; }
NFRUX_EXPORT NVSDK_NGX_VULKAN_Init_Ext2(unsigned long long, const wchar_t*, VkInstance i, VkPhysicalDevice pd, VkDevice d, PFN_vkGetInstanceProcAddr gi, PFN_vkGetDeviceProcAddr gd, int, const void*) { SetVk(i, pd, d, gi, gd); return kNgxSuccess; }
NFRUX_EXPORT NVSDK_NGX_VULKAN_Shutdown() { Drop(true, nullptr); return kNgxSuccess; }
NFRUX_EXPORT NVSDK_NGX_VULKAN_Shutdown1(VkDevice d) { Drop(true, d); return kNgxSuccess; }
NFRUX_EXPORT NVSDK_NGX_VULKAN_GetScratchBufferSize(int, const NgxParameter*, size_t* size) { if (size) *size = 0; return kNgxSuccess; }
NFRUX_EXPORT NVSDK_NGX_VULKAN_CreateFeature1(VkDevice d, VkCommandBuffer, int feature, NgxParameter*, NgxHandle** out)
{
    if (feature != kFeatureFrameGeneration) return kNgxNotSupported;
    if (!out) return kNgxInvalidParameter;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (d) g_vk.d = d;
    return Add(g_vk.d, true, out);
}
NFRUX_EXPORT NVSDK_NGX_VULKAN_CreateFeature(VkCommandBuffer c, int feature, NgxParameter* p, NgxHandle** out) { return NVSDK_NGX_VULKAN_CreateFeature1(VK_NULL_HANDLE, c, feature, p, out); }
NFRUX_EXPORT NVSDK_NGX_VULKAN_EvaluateFeature(VkCommandBuffer c, const NgxHandle* h, NgxParameter* p, void*) { return Eval(c, h, p); }
NFRUX_EXPORT NVSDK_NGX_VULKAN_ReleaseFeature(NgxHandle* h) { return Release(h); }
NFRUX_EXPORT NVSDK_NGX_VULKAN_GetFeatureRequirements(VkInstance, VkPhysicalDevice, const void*, NgxFeatureRequirement* r) { return Requirements(r); }
NFRUX_EXPORT NVSDK_NGX_VULKAN_PopulateParameters_Impl(NgxParameter* p) { return Populate(p); }
NFRUX_EXPORT NVSDK_NGX_VULKAN_PopulateDeviceParameters_Impl(VkInstance, VkPhysicalDevice, VkDevice, NgxParameter* p) { return Populate(p); }
NFRUX_EXPORT NVSDK_NGX_D3D12_EvaluateFeature_C(ID3D12GraphicsCommandList* list, const NgxHandle* h, NgxParameter* p, void*) { return Eval(list, h, p); }
NFRUX_EXPORT NVSDK_NGX_VULKAN_EvaluateFeature_C(VkCommandBuffer c, const NgxHandle* h, NgxParameter* p, void*) { return Eval(c, h, p); }
// --- both
NFRUX_EXPORT NVSDK_NGX_GetAPIVersion() { return 0x15; }
NFRUX_EXPORT NVSDK_NGX_GetSnippetVersion() { return 0x00040000; }
// The loader's record of what the game's Vulkan device has enabled.
extern "C" __declspec(dllexport) void __cdecl NFRUX_NoteState(void* resource, uint32_t state)
{
    std::lock_guard<std::mutex> lock(g_stateMutex);
    if (state == D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) { g_states.erase(resource); return; }
    if (g_states.size() > 256 && !g_states.count(resource)) g_states.erase(g_states.begin());
    g_states[resource] = state;
}
// What is enabled on a device, from whoever created it (the loader, a test host): ffx_ml::FEATURE_* | kFeatureCudaLaunch, and the instance's apiVersion (0: not seen).
extern "C" __declspec(dllexport) void __cdecl NFRUX_SetVulkanFeatures(VkDevice d, uint32_t mlFeatures, uint32_t apiVersion) { g_vkDevice = d, g_vkMl = mlFeatures, g_vkApi = apiVersion, g_vkKnown = true; }
// The loader saw vkDestroyDevice: everything on it goes first.
extern "C" __declspec(dllexport) void __cdecl NFRUX_DropVulkanDevice(VkDevice d)
{
    Drop(true, d);
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_vk.d == d) g_vk.d = VK_NULL_HANDLE;
    if (g_vkDevice == d) g_vkDevice = VK_NULL_HANDLE, g_vkMl = 0;
}
extern "C" __declspec(dllexport) uint32_t __cdecl NFRUX_MaxFrames() { return MaxFrames(); }

// One file, its role by its name: nvngx_dlssg.dll and dlssg_to_fsr3_amd_is_better.dll (OptiScaler) are loaded as the feature; as dbghelp.dll,
// or version.dll in a game's folder it also routes the game's own NGX calls here (loader/loader.cpp).
void LoaderAttach(HINSTANCE self);
BOOL WINAPI DllMain(HINSTANCE self, DWORD reason, LPVOID)
{
    if (reason != DLL_PROCESS_ATTACH) return TRUE;
    char path[MAX_PATH] = {};
    GetModuleFileNameA(self, path, MAX_PATH);
    const char* name = strrchr(path, '\\') ? strrchr(path, '\\') + 1 : path;
    for (const char* n : {"dbghelp.dll", "version.dll"})
        if (!_stricmp(name, n)) { LoaderAttach(self); break; }
    return TRUE;
}
