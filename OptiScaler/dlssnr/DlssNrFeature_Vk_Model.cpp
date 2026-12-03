#include "pch.h"

#include "DlssNrFeature_Vk_Internal.h"
#include "DlssNrFeature_Dx12.h"
#include "DlssNr_Status.h"
#include <nvsdk_ngx_vk.h>
#include "PassProfiles.h"

#include <Config.h>
#include <State.h>
#include <Util.h>
#include "DlssNr_VkExtensions.h"
#include "NrFp8_Vk.h"
#include <proxies/NVNGX_Proxy.h>

#include <shaders/dlssnr/DlssNr_Vk.h>
#include <shaders/dlssnr/DlssNr_Guides.h>
#include <shaders/output_scaling/OS_Vk.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

namespace DlssNr
{

ModelVk::Impl::Impl(DlssNr_Vk& shader) { state.pass = &shader; }

ModelVk::Impl::~Impl()
{
    Shutdown();
    ClearStatus(this);
}

void ModelVk::Impl::Fail(const char* why)
{
    if (state.failed)
        return;

    state.failed = true;
    state.reason = why;
    LOG_ERROR("DLSS-NR Vulkan unavailable: {}", why);
}

bool ModelVk::Impl::InitDriver(VkInstance instance, VkPhysicalDevice physicalDevice, VkDevice device)
{
    if (!NVNGXProxy::IsVulkanInited() &&
        !NVNGXProxy::InitVulkan(instance, physicalDevice, device, vkGetInstanceProcAddr, vkGetDeviceProcAddr))
    {
        Fail("the NVIDIA NGX Vulkan driver could not initialize");
        return false;
    }
    if (!NVNGXProxy::IsVulkanInited() || !NVNGXProxy::VULKAN_GetCapabilityParameters() ||
        !NVNGXProxy::VULKAN_CreateFeature1() || !NVNGXProxy::VULKAN_EvaluateFeature() ||
        !NVNGXProxy::VULKAN_ReleaseFeature() || !NVNGXProxy::VULKAN_DestroyParameters())
    {
        Fail("the NVIDIA NGX Vulkan driver interface is incomplete");
        return false;
    }
    if (!state.ngxInitialised)
        LOG_INFO("DLSS-NR Vulkan: using the NVIDIA NGX driver dispatcher");
    state.ngxInitialised = true;
    return true;
}

void ModelVk::Impl::ReleaseModels()
{
    // GPU work is retired by callers before feature/map teardown.
    for (auto& model : state.models)
    {
        if (model.feature && NVNGXProxy::VULKAN_ReleaseFeature())
            NVNGXProxy::VULKAN_ReleaseFeature()(model.feature);
        if (model.parameters && NVNGXProxy::VULKAN_DestroyParameters())
            NVNGXProxy::VULKAN_DestroyParameters()(model.parameters);
        model = {};
    }
}

bool ModelVk::Impl::CreateModel(VkCommandBuffer commandBuffer, unsigned int passIndex, unsigned int width,
                                unsigned int height, const Config& config)
{
    auto& model = state.models[passIndex];
    if (model.Ready())
        return true;
    const auto preset = Profiles::RequestedPreset(config, passIndex);
    if (Nvfp4::UsesNativeHost(preset))
    {
        if (!VkExt::HostDeviceReady(state.device))
        {
            Fail("Enable NR before Vulkan device creation. The native host needs binary import, 64-bit image handles and buffer device addresses.");
            return false;
        }
        try
        {
            model.host = VulkanHost::Create(state.physicalDevice, state.device,
                Util::DllPath().parent_path() / L"OptiScaler" / L"nvfp4", preset, width, height);
            LOG_INFO("DLSS-NR Vulkan: pass {} uses the independent {} runtime", passIndex + 1, Nvfp4::ModelName(preset));
            return true;
        }
        catch (const std::exception& e)
        {
            Fail(e.what());
            return false;
        }
    }
    unsigned fp8Set = 0;
    if (Nvfp4::IsFp8(preset))
    {
        // NVIDIA's Model A with weight records of ours: the runtime's feature, its launches redirected (NrFp8_Vk.h).
        std::string why;
        fp8Set = Nvfp4::Fp8Set(preset);
        if (!VkExt::HostDeviceReady(state.device) ||
            !Fp8Vk::Ready(state.device, fp8Set, Util::DllPath().parent_path() / L"OptiScaler" / L"nvfp4" / L"fp8", why))
        {
            Fail(why.empty() ? "Enable NR before Vulkan device creation. FP8 pass-in-one models need binary import "
                               "and buffer device addresses."
                             : why.c_str());
            return false;
        }
    }
    else if (Nvfp4::IsNvfp4(preset))
    {
        Fail("This NR model is not available in this build.");
        return false;
    }
    if (!InitDriver(state.instance, state.physicalDevice, state.device))
        return false;
    if (!model.parameters)
    {
        const auto result = NVNGXProxy::VULKAN_GetCapabilityParameters()(&model.parameters);
        if (result != NVSDK_NGX_Result_Success || !model.parameters)
        {
            LOG_ERROR("DLSS-NR Vulkan: capability parameters for pass {} failed 0x{:X}", passIndex + 1,
                      static_cast<unsigned int>(result));
            Fail("the NVIDIA NGX driver could not allocate capability parameters");
            return false;
        }
    }
    auto* parameters = model.parameters;
    parameters->Set("DLSSNR.Enabled", 1u);
    parameters->Set("DLSSNR.Width", width);
    parameters->Set("DLSSNR.Height", height);
    parameters->Set("CreationNodeMask", 1u);
    parameters->Set("VisibilityNodeMask", 1u);
    parameters->Set("DLSSNR.Hint.Render.Preset", Profiles::PassSettings(config, passIndex).preset);
    parameters->Set("DLSSNR.UICorrection", 1u);
    SetModelTuning(parameters, Profiles::PassSettings(config, passIndex));
    parameters->Set("DLSSNR.ControlMask", static_cast<void*>(nullptr));
    const auto result = NVNGXProxy::VULKAN_CreateFeature1()(
        state.device, commandBuffer, static_cast<NVSDK_NGX_Feature>(18), parameters, &model.feature);
    // Identical-profile layers still require distinct temporal histories. Reject aliasing rather
    // than silently sharing a driver handle, including an AlreadyExists response with a handle.
    if (model.feature)
    {
        for (unsigned int other = 0; other < DlssNr::MaxPassCount; ++other)
        {
            const auto* existing = state.models[other].feature;
            if (other != passIndex && existing && (existing == model.feature || existing->Id == model.feature->Id))
            {
                model.feature = nullptr; // owned by the other layer; do not double-release
                Fail("the NVIDIA NGX driver reused a feature instead of creating an independent NR pass");
                return false;
            }
        }
    }
    if (result != NVSDK_NGX_Result_Success || !model.feature)
    {
        LOG_ERROR("DLSS-NR Vulkan: driver CreateFeature(18), pass {}, failed 0x{:X}", passIndex + 1,
                  static_cast<unsigned int>(result));
        Fail("the NVIDIA NGX driver could not create an independent Neural Rendering feature");
        return false;
    }
    model.fp8Set = fp8Set;
    if (fp8Set)
        LOG_INFO("DLSS-NR Vulkan: pass {} uses {} (FP8 set {})", passIndex + 1, Nvfp4::ModelName(preset), fp8Set);
    return true;
}

NVSDK_NGX_Result ModelVk::Impl::EvaluateModel(VkCommandBuffer commandBuffer, unsigned int passIndex,
                                              NVSDK_NGX_Resource_VK* colour, NVSDK_NGX_Resource_VK* depth,
                                              NVSDK_NGX_Resource_VK* motion, NVSDK_NGX_Resource_VK* output,
                                              unsigned int width, unsigned int height, const GuideRegions& guides,
                                              bool depthInverted, float mvX, float mvY, const Config& config)
{
    auto& model = state.models[passIndex];
    if (model.host)
    {
        try
        {
            const auto& mv = motion->Resource.ImageViewInfo;
            // The host samples the whole motion view. Discard history for a cropped guide until it is resampled.
            const bool full = !guides.motion.x && !guides.motion.y && guides.motion.width == mv.Width &&
                              guides.motion.height == mv.Height;
            model.host->Evaluate(commandBuffer, colour->Resource.ImageViewInfo.ImageView, full ? mv.ImageView : VK_NULL_HANDLE,
                                 output->Resource.ImageViewInfo.ImageView, Profiles::PassSettings(config, passIndex),
                                 mvX, mvY, state.reset);
            return NVSDK_NGX_Result_Success;
        }
        catch (const std::exception& e)
        {
            Fail(e.what());
            return NVSDK_NGX_Result_Fail;
        }
    }
    auto* parameters = model.parameters;
    // The Vulkan SDK stores pointers to NVSDK_NGX_Resource_VK through the void-pointer overload.
    parameters->Set("DLSSNR.Color", static_cast<void*>(colour));
    parameters->Set("DLSSNR.Depth", static_cast<void*>(depth));
    parameters->Set("DLSSNR.MVec", static_cast<void*>(motion));
    parameters->Set("DLSSNR.Output", static_cast<void*>(output));
    parameters->Set("DLSSNR.Enabled", 1u);
    parameters->Set("DLSSNR.Width", width);
    parameters->Set("DLSSNR.Height", height);
    parameters->Set("DLSSNR.DepthInverted", depthInverted ? 1u : 0u);
    parameters->Set("DLSSNR.Reset", state.reset ? 1u : 0u);
    SetModelRegions(parameters, { width, height }, guides);
    parameters->Set("DLSSNR.MVecScaleX", mvX);
    parameters->Set("DLSSNR.MVecScaleY", mvY);
    SetModelTuning(parameters, Profiles::PassSettings(config, passIndex));
    parameters->Set("DLSSNR.ControlMask", static_cast<void*>(nullptr));
    if (!model.fp8Set)
        return NVNGXProxy::VULKAN_EvaluateFeature()(commandBuffer, model.feature, parameters, nullptr);

    // An FP8 pass-in-one model: the evaluation's launches are checked and given our records while it is recorded.
    // Its picture is discarded unless every weight record was ours (there is no fallback to NVIDIA's weights).
    try
    {
        Fp8Vk::Begin(commandBuffer, state.device, model.fp8Set);
    }
    catch (const std::exception& e)
    {
        Fail(e.what());
        return NVSDK_NGX_Result_Fail;
    }
    const auto result = NVNGXProxy::VULKAN_EvaluateFeature()(commandBuffer, model.feature, parameters, nullptr);
    std::string why;
    const bool ours = Fp8Vk::End(commandBuffer, why);
    if (result != NVSDK_NGX_Result_Success)
        return result;
    if (!ours)
    {
        Fail(why.c_str());
        return NVSDK_NGX_Result_Fail;
    }
    return result;
}

bool ModelVk::Impl::FormatCanHoldLinearHdr(VkFormat format)
{
    switch (format)
    {
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_R16G16B16_SFLOAT:
    case VK_FORMAT_R32G32B32_SFLOAT:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        return true;
    default:
        return false;
    }
}

void ModelVk::Impl::Shutdown()
{
    // The device is alive (real teardown): drain before freeing so nothing the GPU is still using is
    // destroyed under it, the same rule as the resize path.
    if (state.device != VK_NULL_HANDLE)
        vkDeviceWaitIdle(state.device);

    ReleaseIndependent();
    ReleaseModels();
    state.activePasses = 0;
    if (state.creationReady != VK_NULL_HANDLE)
        vkDestroyEvent(state.device, state.creationReady, nullptr);
    state.creationReady = VK_NULL_HANDLE;
    state.creationPending = false;

    state.output.Destroy(state.device);
    state.scratch.Destroy(state.device);
    state.passClamp.Destroy(state.device);
    state.proxy.Destroy(state.device);
    state.proxySmall.Destroy(state.device);
    state.depthSmall.Destroy(state.device);
    state.motionSmall.Destroy(state.device);
    state.spatialProxy.Destroy(state.device);
    state.spatialDepth.Destroy(state.device);
    state.spatialMotion.Destroy(state.device);
    state.spatialProxyUnpacked.Destroy(state.device);
    state.spatialAnswerUnpacked.Destroy(state.device);
    state.spatialProxyNative.Destroy(state.device);
    state.outputNative.Destroy(state.device);
    state.exposureMeter.Destroy(state.device);
    state.exposure.Destroy(state.device);

    state.superUp.reset();
    state.superDown.reset();
    state.spatialDownProxy.reset();
    state.nrScaler = Scaler::Count;

    if (state.queryPool != VK_NULL_HANDLE && state.device != VK_NULL_HANDLE)
    {
        vkDestroyQueryPool(state.device, state.queryPool, nullptr);
        state.queryPool = VK_NULL_HANDLE;
    }

    state.timedFrames = 0;
    state.lastGpuTime.reset();

    state.device = VK_NULL_HANDLE;
    state.width = 0;
    state.height = 0;
    state.ngxInitialised = false;
    state.reset = true;
    state.spatialLayout = {};
    state.spatialAttemptLayout = {};
    state.spatialColourFormat = VK_FORMAT_UNDEFINED;
    state.spatialDepthFormat = VK_FORMAT_UNDEFINED;
    state.spatialMotionFormat = VK_FORMAT_UNDEFINED;
    state.spatialDepthWidth = state.spatialDepthHeight = 0;
    state.spatialMotionWidth = state.spatialMotionHeight = 0;
    state.spatialDisabled = false;
    state.spatialRan = false;
    state.spatialStatusValid = false;
    state.spatialStatusDisabled = false;
    state.spatialStatusLayout = {};
    state.spatialStatus.clear();
}

bool ModelVk::Impl::PrepareModels(VkCommandBuffer cmdBuffer, const DlssNrFrameInfo_Vk& frame, uint32_t width,
                                  uint32_t height, uint32_t workWidth, uint32_t workHeight, float workScale,
                                  unsigned int passes, const Spatial::Layout& spatial, const Config& cfg)
{
    const auto physicalDevice = state.physicalDevice;
    const auto device = state.device;
    const bool beforeSr = frame.BeforeUpscale;
    const bool rayReconstruction = frame.RayReconstruction;
    const bool reduced = !spatial.active && (workWidth != width || workHeight != height);

    // A GPU event separates creation uploads from model evaluation.
    if (state.creationPending)
    {
        // A second NGX evaluate need not mean the previous command buffer was submitted.
        // Poll the GPU marker without waiting; repeated calls during warm-up stay clean.
        if (vkGetEventStatus(device, state.creationReady) != VK_EVENT_SET)
            return false;
        state.creationPending = false;
    }

    if (state.queryPool == VK_NULL_HANDLE)
    {
        VkPhysicalDeviceProperties props {};
        vkGetPhysicalDeviceProperties(physicalDevice, &props);

        // A period of zero means the device does not support timestamps on this queue. The pass runs
        // regardless; it simply reports no cost, which is what the D3D12 path does when its heap is
        // unavailable.
        state.timestampPeriod = props.limits.timestampPeriod;

        if (state.timestampPeriod > 0.0f)
        {
            VkQueryPoolCreateInfo info {};
            info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = kTimingSlots * 2;

            if (vkCreateQueryPool(device, &info, nullptr, &state.queryPool) != VK_SUCCESS)
            {
                state.queryPool = VK_NULL_HANDLE;
                LOG_INFO("DLSS-NR Vulkan: no timestamp pool, the pass will not report its cost");
            }
        }
    }

    if (!state.pass->IsInit())
        return false;

    // Resize. The feature is built for a size and has to be rebuilt when the frame OR the working
    // size changes -- moving the slider is a rebuild, which is why it is compared here.
    // A re-applying pass has no feature; its sentinel profile (never a valid one) makes toggling it a rebuild.
    // VulkanHost passes receive dynamic tuning sliders per frame in Evaluate(), so slider moves never rebuild them.
    const auto builtProfile = [&](unsigned int pass)
    {
        if (Profiles::PassReapplies(cfg, pass))
            return ModelSettings { .intensity = -1.0f };
        auto s = Profiles::PassSettings(cfg, pass);
        if (Nvfp4::UsesNativeHost(Profiles::RequestedPreset(cfg, pass)))
        {
            s.style = 0;
            s.intensity = 1.0f;
            s.localStructure = 1.0f;
            s.localTone = 0.0f;
            s.skinStructure = -1.0f;
            s.autoMask = true;
        }
        return s;
    };
    bool profileChanged = state.activePasses != passes;
    for (unsigned int pass = 0; pass < passes; ++pass)
        profileChanged |= state.builtSettings[pass] != builtProfile(pass);
    if (state.width != width || state.height != height || state.workWidth != workWidth ||
        state.workHeight != workHeight || state.beforeSr != beforeSr || state.rayReconstruction != rayReconstruction ||
        profileChanged || ((state.spatialLayout.requested || spatial.requested) && state.spatialLayout != spatial))
    {
        // This block releases the feature and frees the surfaces below IMMEDIATELY. A frame-size
        // change is already fenced by the game -- it recreates the swapchain around it -- but moving
        // the working-scale slider is not: the game is mid-flight and previous frames' command
        // buffers still reference the feature and images about to be destroyed. Freeing a Vulkan
        // resource that in-flight GPU work still touches is device removal (ERR_GFX_STATE, reproduced
        // on RDR2 and Enshrouded by dragging the model-resolution slider). Drain the device first.
        // Only the rare resize path reaches here, so the CPU stall is a one-off hitch, not per-frame.
        if (state.device != VK_NULL_HANDLE && vkDeviceWaitIdle(state.device) != VK_SUCCESS)
        {
            Fail("the Vulkan device could not retire previous model resources");
            return false;
        }

        ReleaseModels();
        state.scratch.Destroy(state.device);
        state.passClamp.Destroy(state.device);

        const VkFormat working = VK_FORMAT_R16G16B16A16_SFLOAT;

        state.proxySmall.Destroy(state.device);
        state.depthSmall.Destroy(state.device);
        state.motionSmall.Destroy(state.device);
        state.spatialProxy.Destroy(state.device);
        state.spatialDepth.Destroy(state.device);
        state.spatialMotion.Destroy(state.device);
        state.spatialProxyUnpacked.Destroy(state.device);
        state.spatialAnswerUnpacked.Destroy(state.device);
        state.spatialProxyNative.Destroy(state.device);
        state.outputNative.Destroy(state.device);

        // output is the model's target, so it is the working size. proxy is full (immutable colour is
        // bound directly as original in Resolve, avoiding a separate keep surface).
        // outputNative is the native buffer the supersample down-leg averages the answer into.
        // depthSmall / motionSmall hold the matched guides below native; depthSmall is skipped when
        // all active passes use VulkanHost (which never reads depth).
        const bool belowNative = reduced && workWidth < width;
        const bool needsRuntime = Profiles::NeedsRuntime(cfg, passes);
        const bool ok =
            CreateImage(state.output, workWidth, workHeight, working) &&
            (passes == 1 || (CreateImage(state.scratch, workWidth, workHeight, working) &&
                             CreateImage(state.passClamp, workWidth, workHeight, working))) &&
            CreateImage(state.proxy, width, height, working) &&
            (!reduced || CreateImage(state.proxySmall, workWidth, workHeight, working)) &&
            (!belowNative || ((!needsRuntime || CreateImage(state.depthSmall, workWidth, workHeight, VK_FORMAT_R32_SFLOAT)) &&
                              CreateImage(state.motionSmall, workWidth, workHeight, VK_FORMAT_R32G32B32A32_SFLOAT))) &&
            (workScale <= 1.0f || CreateImage(state.outputNative, width, height, working));

        if (!ok)
        {
            Fail("the pass could not allocate its own surfaces");
            return false;
        }

        if (spatial.active &&
            (!CreateImage(state.spatialProxy, workWidth, workHeight, working) ||
             !CreateImage(state.spatialDepth, workWidth, workHeight, VK_FORMAT_R32_SFLOAT) ||
             !CreateImage(state.spatialMotion, workWidth, workHeight, VK_FORMAT_R32G32B32A32_SFLOAT) ||
             !CreateImage(state.spatialProxyUnpacked, spatial.ordinaryW, spatial.ordinaryH, working) ||
             !CreateImage(state.spatialAnswerUnpacked, spatial.ordinaryW, spatial.ordinaryH, working) ||
             (workScale > 1.0f && !CreateImage(state.spatialProxyNative, width, height, working))))
        {
            state.spatialDisabled = true;
            state.spatialStatus = "Spatial compression unavailable: could not allocate packed surfaces";
            LOG_WARN("DLSS-NR Vulkan: {}", state.spatialStatus);
            return false;
        }

        state.width = width;
        state.height = height;
        state.workWidth = workWidth;
        state.workHeight = workHeight;
        state.beforeSr = beforeSr;
        state.rayReconstruction = rayReconstruction;
        state.activePasses = passes;
        state.spatialLayout = spatial;
        for (unsigned int pass = 0; pass < passes; ++pass)
            state.builtSettings[pass] = builtProfile(pass);
        state.reset = true;
    }

    // First use may enable the filter without changing the model. This image
    // has no previous GPU users when absent; existing images retire on resize.
    if (DlssNr_Common::HaloEnabled(cfg) && !state.passClamp.Valid() &&
        !CreateImage(state.passClamp, workWidth, workHeight, VK_FORMAT_R16G16B16A16_SFLOAT))
    {
        Fail("the halo filter could not allocate its working image");
        return false;
    }

    bool created = false;
    for (unsigned int pass = 0; pass < passes; ++pass)
    {
        if (state.models[pass].Ready() || Profiles::PassReapplies(cfg, pass))
            continue;
        if (!CreateModel(cmdBuffer, pass, workWidth, workHeight, cfg))
        {
            if (spatial.active)
            {
                state.spatialDisabled = true;
                state.spatialStatus = "Spatial compression unavailable: the driver rejected the packed model";
                state.failed = false;
                state.reason = "";
            }
            return false;
        }

        LOG_INFO("DLSS-NR Vulkan: pass {} built at {}x{} (frame {}x{}, {} SR)", pass + 1, workWidth, workHeight, width,
                 height, beforeSr ? "before" : "after");
        created |= state.models[pass].feature != nullptr;
        state.reset = true;
    }
    // NGX creation may record GPU uploads. Do not evaluate until a subsequent submission,
    // just as on D3D12. Leave this warm-up frame clean instead of evaluating unready weights.
    if (created)
    {
        if (state.creationReady == VK_NULL_HANDLE)
        {
            VkEventCreateInfo info { VK_STRUCTURE_TYPE_EVENT_CREATE_INFO };
            if (vkCreateEvent(device, &info, nullptr, &state.creationReady) != VK_SUCCESS)
            {
                Fail("could not allocate the model creation marker");
                return false;
            }
        }
        else
            vkResetEvent(device, state.creationReady); // rebuild above drained previous GPU users
        vkCmdSetEvent(cmdBuffer, state.creationReady, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        state.creationPending = true;
        return false;
    }

    return true;
}

} // namespace DlssNr
