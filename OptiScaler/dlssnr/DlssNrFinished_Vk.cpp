#include "pch.h"
#include "DlssNrFinished_Vk.h"
#include "DlssNrFeature_Dx12.h"
#include "DlssNr_Image_Vk.h"
#include "PassProfiles.h"
#include <Config.h>
#include <hooks/VulkanwDx12_Hooks.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <vector>

namespace DlssNr
{
namespace
{
std::recursive_mutex finishedMutex;
std::condition_variable_any presentCv;
uint32_t activePresents = 0;
std::atomic<uint32_t> pendingCount { 0 };
std::vector<FinishedVk*> owners;
struct Swapchain
{
    VkDevice device = VK_NULL_HANDLE;
    VkSwapchainKHR handle = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkColorSpaceKHR space {};
    VkExtent2D size {};
    VkImageUsageFlags usage = 0;
    std::vector<VkImage> images;
} screen;
std::string status = "Waiting for a finished Vulkan picture.";
uint64_t presentEpoch = 0;
void Say(const char* message)
{
    if (status != message)
    {
        status = message;
        LOG_INFO("DLSS-NR Vulkan finished picture: {}", message);
    }
}
VkPipelineStageFlags StageForLayout(VkImageLayout layout, bool isDst)
{
    switch (layout)
    {
    case VK_IMAGE_LAYOUT_UNDEFINED:
        return VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
        return isDst ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        return VK_PIPELINE_STAGE_TRANSFER_BIT;
    default:
        return VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    }
}
VkAccessFlags AccessForLayout(VkImageLayout layout)
{
    switch (layout)
    {
    case VK_IMAGE_LAYOUT_UNDEFINED:
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
        return 0;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        return VK_ACCESS_TRANSFER_READ_BIT;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        return VK_ACCESS_TRANSFER_WRITE_BIT;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        return VK_ACCESS_SHADER_READ_BIT;
    default:
        return VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    }
}
struct BarrierSpec
{
    VkImage image = VK_NULL_HANDLE;
    VkImageLayout from = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout to = VK_IMAGE_LAYOUT_UNDEFINED;
    ImageVk* tracked = nullptr;
};
void TransitionBatch(VkCommandBuffer cmd, std::initializer_list<BarrierSpec> items)
{
    VkImageMemoryBarrier barriers[8] {};
    uint32_t count = 0;
    VkPipelineStageFlags srcStage = 0;
    VkPipelineStageFlags dstStage = 0;
    for (const auto& item : items)
    {
        const VkImage image = item.tracked ? item.tracked->info.Image : item.image;
        const VkImageLayout from = item.tracked ? item.tracked->layout : item.from;
        const VkImageLayout to = item.to;
        if (image == VK_NULL_HANDLE || from == to)
            continue;
        auto& b = barriers[count++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.oldLayout = from;
        b.newLayout = to;
        b.image = image;
        b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.srcAccessMask = AccessForLayout(from);
        b.dstAccessMask = AccessForLayout(to);
        srcStage |= StageForLayout(from, false);
        dstStage |= StageForLayout(to, true);
        if (item.tracked)
            item.tracked->layout = to;
    }
    if (count > 0)
        vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, count, barriers);
}
void Transition(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to)
{
    if (image == VK_NULL_HANDLE || from == to)
        return;
    TransitionBatch(cmd, { { image, from, to, nullptr } });
}
void Transition(VkCommandBuffer cmd, ImageVk& image, VkImageLayout to)
{
    if (image.info.Image == VK_NULL_HANDLE || image.layout == to)
        return;
    TransitionBatch(cmd, { { VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, to, &image } });
}
void CopyOrBlit(VkCommandBuffer cmd, VkImage from, VkImage to, VkExtent2D size, bool exactFormat)
{
    if (exactFormat)
    {
        VkImageCopy region {};
        region.srcSubresource = region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.extent = { size.width, size.height, 1 };
        vkCmdCopyImage(cmd, from, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                       &region);
        return;
    }
    VkImageBlit region {};
    region.srcSubresource = region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    region.srcOffsets[1] = region.dstOffsets[1] = { (int) size.width, (int) size.height, 1 };
    vkCmdBlitImage(cmd, from, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                   &region, VK_FILTER_NEAREST);
}
} // namespace
struct FinishedVk::Impl
{
    DlssNr_Vk& shader;
    VkDevice device;
    VkPhysicalDevice physical;
    struct Slot
    {
        ImageVk depth, motion, input, linear, output, encoded;
        DlssNrFrameInfo_Vk frame {};
        VkInstance instance = VK_NULL_HANDLE;
        VkCommandBuffer producer = VK_NULL_HANDLE, cmd = VK_NULL_HANDLE;
        VkCommandPool pool = VK_NULL_HANDLE, producerPool = VK_NULL_HANDLE;
        VkQueue queue = VK_NULL_HANDLE;
        VkEvent captured = VK_NULL_HANDLE;
        VkFence done = VK_NULL_HANDLE;
        uint32_t family = UINT32_MAX;
        uint64_t epoch = 0, serial = 0;
        bool pending = false, submitted = false, validCapture = false, hasDepth = false, inUse = false;
    };
    std::array<Slot, 4> slots;
    std::vector<VkSemaphore> presentReady;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat cachedFormat = VK_FORMAT_UNDEFINED;
    bool cachedCanBlit = false;
    uint64_t serial = 0, frames = 0;
    static void SetPending(Slot& s, bool value)
    {
        if (s.pending == value)
            return;
        s.pending = value;
        if (value)
            pendingCount.fetch_add(1, std::memory_order_release);
        else
            pendingCount.fetch_sub(1, std::memory_order_release);
    }
    Impl(DlssNr_Vk& s, VkDevice d, VkPhysicalDevice p) : shader(s), device(d), physical(p) {}
    ~Impl()
    {
        for (auto& s : slots)
            SetPending(s, false);
        if (vkDeviceWaitIdle(device) != VK_SUCCESS)
            return;
        for (auto& s : slots)
        {
            s.depth.Destroy(device);
            s.motion.Destroy(device);
            s.input.Destroy(device);
            s.linear.Destroy(device);
            s.output.Destroy(device);
            s.encoded.Destroy(device);
            if (s.captured)
                vkDestroyEvent(device, s.captured, nullptr);
            if (s.done)
                vkDestroyFence(device, s.done, nullptr);
            if (s.pool)
                vkDestroyCommandPool(device, s.pool, nullptr);
        }
        for (auto semaphore : presentReady)
            if (semaphore)
                vkDestroySemaphore(device, semaphore, nullptr);
    }
    void Capture(VkCommandBuffer cmd, const VkImageInfo& depth, const VkImageInfo& motion,
                 const DlssNrFrameInfo_Vk& frame, VkInstance instance)
    {
        const auto& cfg = *Config::Instance();
        if (!cfg.DlssNrEnabled.value_or_default() || !cfg.DlssNrFinishedPicture.value_or_default())
        {
            for (auto& s : slots)
                if (s.submitted)
                    SetPending(s, false);
            return;
        }
        if (screen.device != device || !screen.handle)
        {
            Say("Enable NR before creating the Vulkan swapchain; restart the game if NR was enabled during play.");
            return;
        }
        if (cfg.DlssNrRunBeforeSr.value_or_default() || cfg.DlssNrDeferredDlss.value_or_default())
        {
            Say("Native Vulkan finished-picture NR runs at presentation; under \"Where NR runs\" choose \"On the "
                "finished picture\".");
            return;
        }
        const unsigned int passes =
            std::clamp(cfg.DlssNrPasses.value_or_default(), 1u,
                       cfg.DlssNrUnlockPasses.value_or_default() ? DlssNr::MaxPassCount : DlssNr::DefaultMaxPassCount);
        const bool needsDepth = Profiles::NeedsRuntime(cfg, passes);
        if ((needsDepth && !depth.ImageView) || !motion.ImageView)
        {
            Say("Waiting for Vulkan depth and movement data.");
            return;
        }
        auto family = Vulkan_wDx12::cmdBufferStateTracker.GetCommandBufferQueueFamily(cmd);
        auto level = Vulkan_wDx12::cmdBufferStateTracker.GetCommandBufferLevel(cmd);
        if (!family || !level || *level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
        {
            Say("Waiting for a tracked primary Vulkan command buffer.");
            return;
        }
        Slot* next = nullptr;
        for (auto& s : slots)
        {
            if (s.inUse)
                continue;
            if (s.pending && s.submitted && s.epoch + 1 < presentEpoch &&
                vkGetEventStatus(device, s.captured) == VK_EVENT_SET)
                SetPending(s, false);
            if (!s.pending && (!s.done || vkGetFenceStatus(device, s.done) == VK_SUCCESS) &&
                (!s.submitted || vkGetEventStatus(device, s.captured) == VK_EVENT_SET))
            {
                next = &s;
                break;
            }
        }
        if (!next)
            return;
        auto& s = *next;
        if (s.pool && s.family != *family)
            return;
        if (!s.pool)
        {
            VkCommandPoolCreateInfo pi { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
            pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            pi.queueFamilyIndex = *family;
            if (vkCreateCommandPool(device, &pi, nullptr, &s.pool) != VK_SUCCESS)
                return;
            s.family = *family;
            VkCommandBufferAllocateInfo ai { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            ai.commandPool = s.pool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            VkFenceCreateInfo fi { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
            fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            VkEventCreateInfo ei { VK_STRUCTURE_TYPE_EVENT_CREATE_INFO };
            if (vkAllocateCommandBuffers(device, &ai, &s.cmd) != VK_SUCCESS ||
                vkCreateFence(device, &fi, nullptr, &s.done) != VK_SUCCESS ||
                vkCreateEvent(device, &ei, nullptr, &s.captured) != VK_SUCCESS)
                return;
        }
        if (!s.cmd || !s.done || !s.captured)
            return;
        if ((needsDepth && !s.depth.Ensure(device, physical, depth.Width, depth.Height, VK_FORMAT_R32_SFLOAT)) ||
            !s.motion.Ensure(device, physical, motion.Width, motion.Height, VK_FORMAT_R32G32_SFLOAT))
            return;
        if (vkResetEvent(device, s.captured) != VK_SUCCESS)
            return;
        if (needsDepth)
            TransitionBatch(cmd, { { VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, &s.depth },
                                   { VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, &s.motion } });
        else
            Transition(cmd, s.motion, VK_IMAGE_LAYOUT_GENERAL);
        auto copy = [&](const VkImageInfo& source, ImageVk& dest, bool readWrite)
        {
            DlssNrConstants c {};
            c.Mode = DlssNrMode_Downsample;
            c.Width = source.Width;
            c.Height = source.Height;
            return shader.Dispatch(cmd, c, c.Width, c.Height, source.ImageView, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                   VK_NULL_HANDLE, dest.info.ImageView, VK_NULL_HANDLE,
                                   readWrite ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, nullptr,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                   false);
        };
        s.hasDepth = needsDepth;
        s.validCapture = (!needsDepth || copy(depth, s.depth, frame.DepthReadWrite)) &&
                         copy(motion, s.motion, frame.MotionReadWrite);
        vkCmdSetEvent(cmd, s.captured, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        s.frame = frame;
        s.frame.PreExposure = 1.0f;
        s.frame.FinishedPicture = true;
        s.frame.BeforeUpscale = false;
        s.frame.DepthReadWrite = s.frame.MotionReadWrite = false;
        s.instance = instance;
        s.producer = cmd;
        s.producerPool = Vulkan_wDx12::cmdBufferStateTracker.GetCommandBufferPool(cmd);
        s.queue = VK_NULL_HANDLE;
        s.epoch = presentEpoch;
        s.serial = ++serial;
        s.submitted = false;
        SetPending(s, true);
    }
    bool Present(VkQueue queue, VkPresentInfoKHR* present, std::unique_lock<std::recursive_mutex>& lock)
    {
        if (!Config::Instance()->DlssNrEnabled.value_or_default() ||
            !Config::Instance()->DlssNrFinishedPicture.value_or_default() || screen.device != device ||
            present->swapchainCount != 1 || present->pSwapchains[0] != screen.handle)
            return false;
        const uint32_t index = present->pImageIndices[0];
        if (index >= screen.images.size())
            return false;
        Slot* latest = nullptr;
        for (auto& s : slots)
            if (s.pending && s.submitted && s.validCapture && !s.inUse && s.queue == queue &&
                s.epoch + 1 >= presentEpoch && s.frame.OutputWidth == screen.size.width &&
                s.frame.OutputHeight == screen.size.height && (!latest || s.serial > latest->serial))
                latest = &s;
        if (!latest)
            return false;
        auto& s = *latest;
        if ((screen.usage & (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) !=
            (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT))
        {
            Say("The Vulkan swapchain does not support finished-picture transfers.");
            return false;
        }
        const bool pq = screen.space == VK_COLOR_SPACE_HDR10_ST2084_EXT;
        const bool scrgb = screen.space == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT;
        const bool srgb = screen.format == VK_FORMAT_R8G8B8A8_SRGB || screen.format == VK_FORMAT_B8G8R8A8_SRGB ||
                          screen.format == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
        if (!pq && !scrgb && screen.space != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
        {
            Say("This Vulkan screen colour space is not supported.");
            return false;
        }
        const bool exactFormat = screen.format == VK_FORMAT_R16G16B16A16_SFLOAT;
        if (!exactFormat)
        {
            if (cachedFormat != screen.format)
            {
                VkFormatProperties props {};
                vkGetPhysicalDeviceFormatProperties(physical, screen.format, &props);
                cachedFormat = screen.format;
                cachedCanBlit =
                    (props.optimalTilingFeatures & (VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT)) ==
                    (VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT);
            }
            if (!cachedCanBlit)
                return false;
        }
        if (swapchain != screen.handle)
        {
            if (vkDeviceWaitIdle(device) != VK_SUCCESS)
                return false;
            for (auto semaphore : presentReady)
                if (semaphore)
                    vkDestroySemaphore(device, semaphore, nullptr);
            presentReady.assign(screen.images.size(), VK_NULL_HANDLE);
            swapchain = screen.handle;
        }
        if (!presentReady[index])
        {
            VkSemaphoreCreateInfo ci { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
            if (vkCreateSemaphore(device, &ci, nullptr, &presentReady[index]) != VK_SUCCESS)
                return false;
        }

        // Claim the slot and snapshot swapchain metadata under the lock, then release finishedMutex
        // before command recording, shader dispatch, and queue submission so worker threads never stall.
        s.inUse = true;
        SetPending(s, false);
        const uint64_t claimedSerial = s.serial;
        for (auto& old : slots)
            if (old.submitted && old.serial <= claimedSerial)
                SetPending(old, false);
        const VkImage swapchainImage = screen.images[index];
        const VkExtent2D size = screen.size;
        VkSemaphore* signalSem = &presentReady[index];
        ++activePresents;
        lock.unlock();

        bool submitted = false;
        bool ran = false;
        const char* message = nullptr;
        {
            struct ReleaseSlot
            {
                Slot& slot;
                std::unique_lock<std::recursive_mutex>& lock;
                ~ReleaseSlot()
                {
                    lock.lock();
                    slot.inUse = false;
                    if (--activePresents == 0)
                        presentCv.notify_all();
                }
            } release { s, lock };

            auto ensure = [&](ImageVk& image)
            {
                return image.Ensure(device, physical, size.width, size.height, VK_FORMAT_R16G16B16A16_SFLOAT);
            };
            if (!ensure(s.input) || !ensure(s.output) || (pq && (!ensure(s.linear) || !ensure(s.encoded))))
                return false;
            if (vkResetCommandPool(device, s.pool, 0) != VK_SUCCESS)
                return false;
            VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            if (vkBeginCommandBuffer(s.cmd, &bi) != VK_SUCCESS)
                return false;
            TransitionBatch(s.cmd,
                            { { swapchainImage, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL },
                              { VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                &s.input } });
            CopyOrBlit(s.cmd, swapchainImage, s.input.info.Image, size, exactFormat);
            if (pq)
            {
                TransitionBatch(
                    s.cmd,
                    { { VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, &s.input },
                      { VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, &s.linear },
                      { VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, &s.output },
                      { VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        s.hasDepth ? &s.depth : nullptr },
                      { VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        &s.motion } });
            }
            else
            {
                TransitionBatch(
                    s.cmd,
                    { { VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, &s.input },
                      { VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, &s.output },
                      { VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        s.hasDepth ? &s.depth : nullptr },
                      { VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        &s.motion } });
            }
            ImageVk* input = &s.input;
            bool colorReady = true;
            if (pq)
            {
                DlssNrConstants conversion {};
                conversion.Width = size.width;
                conversion.Height = size.height;
                colorReady = shader.Dispatch(s.cmd, conversion, conversion.Width, conversion.Height,
                                             s.input.info.ImageView, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                             s.linear.info.ImageView, VK_NULL_HANDLE,
                                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, true);
                input = &s.linear;
            }
            auto frame = s.frame;
            frame.ColourIsLinearHdr = pq || scrgb || srgb;
            frame.WhitePointOverride = (pq || scrgb) ? 203.0f / 80.0f : srgb ? 1.0f : 0.0f;
            if (colorReady)
                shader.Dispatch(s.cmd, input->info, s.hasDepth ? s.depth.info : VkImageInfo {}, s.motion.info,
                                s.output.info, frame, s.instance, VK_IMAGE_LAYOUT_GENERAL, &ran);
            ImageVk* result = &s.output;
            if (pq && ran)
            {
                TransitionBatch(
                    s.cmd, { { VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               &s.output },
                             { VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, &s.encoded } });
                DlssNrConstants conversion {};
                conversion.Mode = 1;
                conversion.Width = size.width;
                conversion.Height = size.height;
                colorReady = shader.Dispatch(
                    s.cmd, conversion, conversion.Width, conversion.Height, s.output.info.ImageView, VK_NULL_HANDLE,
                    s.input.info.ImageView, VK_NULL_HANDLE, s.encoded.info.ImageView, VK_NULL_HANDLE,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, true, nullptr,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);
                result = &s.encoded;
            }
            // The original presentable image is only modified after a successful model evaluation.
            if (ran && colorReady && Config::Instance()->DlssNrApplyModel.value_or_default())
            {
                TransitionBatch(
                    s.cmd,
                    { { VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, result },
                      { swapchainImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL } });
                CopyOrBlit(s.cmd, result->info.Image, swapchainImage, size, exactFormat);
                Transition(s.cmd, swapchainImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
            }
            else
                Transition(s.cmd, swapchainImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
            if (vkEndCommandBuffer(s.cmd) != VK_SUCCESS)
                return false;
            if (vkResetFences(device, 1, &s.done) != VK_SUCCESS)
                return false;
            std::array<VkPipelineStageFlags, 8> stagesStack;
            std::vector<VkPipelineStageFlags> stagesHeap;
            const VkPipelineStageFlags* waitStages = stagesStack.data();
            if (present->waitSemaphoreCount <= stagesStack.size())
                stagesStack.fill(VK_PIPELINE_STAGE_TRANSFER_BIT);
            else
            {
                stagesHeap.assign(present->waitSemaphoreCount, VK_PIPELINE_STAGE_TRANSFER_BIT);
                waitStages = stagesHeap.data();
            }
            VkSubmitInfo submit { VK_STRUCTURE_TYPE_SUBMIT_INFO };
            submit.waitSemaphoreCount = present->waitSemaphoreCount;
            submit.pWaitSemaphores = present->pWaitSemaphores;
            submit.pWaitDstStageMask = waitStages;
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &s.cmd;
            submit.signalSemaphoreCount = 1;
            submit.pSignalSemaphores = signalSem;
            if (vkQueueSubmit(queue, 1, &submit, s.done) != VK_SUCCESS)
            {
                message = "Vulkan finished-picture submission failed.";
                return false;
            }
            submitted = true;
            message = ran ? "Applying NR to the finished Vulkan picture."
                          : "Preparing NR for the finished Vulkan picture.";
        }
        // finishedMutex is re-acquired here by ReleaseSlot.
        if (message)
            Say(message);
        if (!submitted)
            return false;
        present->waitSemaphoreCount = 1;
        present->pWaitSemaphores = signalSem;
        if (ran && (++frames == 1 || frames % 300 == 0))
            LOG_INFO("DLSS-NR Vulkan finished picture: {} frames, {}x{}", frames, size.width, size.height);
        return true;
    }
};
FinishedVk::FinishedVk(DlssNr_Vk& shader, VkDevice device, VkPhysicalDevice physical)
    : impl(std::make_unique<Impl>(shader, device, physical))
{
    std::lock_guard lock(finishedMutex);
    owners.push_back(this);
}
FinishedVk::~FinishedVk()
{
    std::unique_lock lock(finishedMutex);
    std::erase(owners, this);
    presentCv.wait(lock, [] { return activePresents == 0; });
    impl.reset();
}
void FinishedVk::Capture(VkCommandBuffer cmd, const VkImageInfo& depth, const VkImageInfo& motion,
                         const DlssNrFrameInfo_Vk& frame, VkInstance instance)
{
    std::lock_guard lock(finishedMutex);
    impl->Capture(cmd, depth, motion, frame, instance);
}
void FinishedVk::Submitted(VkQueue queue, VkCommandBuffer cmd)
{
    for (auto& s : impl->slots)
        if (s.pending && !s.submitted && s.producer == cmd)
        {
            s.submitted = true;
            s.queue = queue;
        }
}
void FinishedVk::Reset(VkCommandBuffer cmd)
{
    for (auto& s : impl->slots)
        if (s.pending && !s.submitted && s.producer == cmd)
            Impl::SetPending(s, false);
}
void FinishedVk::ResetPool(VkCommandPool pool)
{
    for (auto& s : impl->slots)
        if (s.pending && !s.submitted && s.producerPool == pool)
            Impl::SetPending(s, false);
}
bool FinishedVk::Present(VkQueue queue, VkPresentInfoKHR* present)
{
    std::unique_lock lock(finishedMutex);
    return impl->Present(queue, present, lock);
}
void FinishedVkSwapchain(VkDevice device, VkSwapchainKHR swapchain, const VkSwapchainCreateInfoKHR& info)
{
    if (State::Instance().isShuttingDown)
        return;
    std::lock_guard lock(finishedMutex);
    screen = {};
    screen.device = device;
    screen.handle = swapchain;
    screen.format = info.imageFormat;
    screen.space = info.imageColorSpace;
    screen.size = info.imageExtent;
    screen.usage = info.imageUsage;
    uint32_t count = 0;
    if (vkGetSwapchainImagesKHR(device, swapchain, &count, nullptr) != VK_SUCCESS)
        return;
    screen.images.resize(count);
    vkGetSwapchainImagesKHR(device, swapchain, &count, screen.images.data());
}
void FinishedVkSubmitted(VkQueue queue, VkCommandBuffer cmd)
{
    if (State::Instance().isShuttingDown || pendingCount.load(std::memory_order_acquire) == 0)
        return;
    std::lock_guard lock(finishedMutex);
    for (auto* owner : owners)
        owner->Submitted(queue, cmd);
}
void FinishedVkReset(VkCommandBuffer cmd)
{
    if (State::Instance().isShuttingDown || pendingCount.load(std::memory_order_acquire) == 0)
        return;
    std::lock_guard lock(finishedMutex);
    for (auto* owner : owners)
        owner->Reset(cmd);
}
void FinishedVkResetPool(VkCommandPool pool)
{
    if (State::Instance().isShuttingDown || pendingCount.load(std::memory_order_acquire) == 0)
        return;
    std::lock_guard lock(finishedMutex);
    for (auto* owner : owners)
        owner->ResetPool(pool);
}
void FinishedVkPresent(VkQueue queue, VkPresentInfoKHR* present)
{
    if (State::Instance().isShuttingDown || pendingCount.load(std::memory_order_acquire) == 0)
        return;
    std::unique_lock lock(finishedMutex);
    for (size_t i = 0; i < owners.size(); ++i)
    {
        if (owners[i]->impl->Present(queue, present, lock))
            break;
    }
    ++presentEpoch;
}
std::string FinishedVkStatus()
{
    std::lock_guard lock(finishedMutex);
    return status;
}
} // namespace DlssNr
