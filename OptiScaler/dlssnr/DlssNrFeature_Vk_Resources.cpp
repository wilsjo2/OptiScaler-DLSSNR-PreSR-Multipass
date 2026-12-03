#include "pch.h"

#include "DlssNrFeature_Vk_Internal.h"

namespace DlssNr
{

bool ModelVk::Impl::CreateImage(ImageVk& img, uint32_t width, uint32_t height, VkFormat format)
{
    // Model/profile changes deliberately start with fresh storage after retiring previous work.
    img.Destroy(state.device);
    return img.Ensure(state.device, state.physicalDevice, width, height, format);
}

namespace
{
VkPipelineStageFlags StageForLayout(VkImageLayout layout)
{
    switch (layout)
    {
    case VK_IMAGE_LAYOUT_UNDEFINED:
        return VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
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
} // namespace

void ModelVk::Impl::Transition(VkCommandBuffer cmd, ImageVk& img, VkImageLayout to)
{
    if (img.info.Image == VK_NULL_HANDLE || img.layout == to)
        return;

    VkImageMemoryBarrier barrier {};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = img.layout;
    barrier.newLayout = to;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = img.info.Image;
    barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    barrier.srcAccessMask = AccessForLayout(img.layout);
    barrier.dstAccessMask = AccessForLayout(to);

    vkCmdPipelineBarrier(cmd, StageForLayout(img.layout), StageForLayout(to), 0, 0, nullptr, 0, nullptr, 1, &barrier);

    img.layout = to;
}

void ModelVk::Impl::TransitionBatch(VkCommandBuffer cmd,
                                    std::initializer_list<std::pair<ImageVk*, VkImageLayout>> items)
{
    VkImageMemoryBarrier barriers[8] {};
    uint32_t count = 0;
    VkPipelineStageFlags srcStage = 0;
    VkPipelineStageFlags dstStage = 0;

    for (const auto& [img, to] : items)
    {
        if (!img || img->info.Image == VK_NULL_HANDLE || img->layout == to)
            continue;
        auto& b = barriers[count++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.oldLayout = img->layout;
        b.newLayout = to;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img->info.Image;
        b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        b.srcAccessMask = AccessForLayout(img->layout);
        b.dstAccessMask = AccessForLayout(to);
        srcStage |= StageForLayout(img->layout);
        dstStage |= StageForLayout(to);
        img->layout = to;
        if (count == std::size(barriers))
        {
            vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, count, barriers);
            count = 0;
            srcStage = dstStage = 0;
        }
    }

    if (count > 0)
        vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, count, barriers);
}

void ModelVk::Impl::TransitionForeign(VkCommandBuffer cmd, VkImage image, VkImageSubresourceRange range,
                                      VkImageLayout from, VkImageLayout to)
{
    if (image == VK_NULL_HANDLE || from == to)
        return;

    VkImageMemoryBarrier barrier {};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = from;
    barrier.newLayout = to;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = range;
    barrier.srcAccessMask = AccessForLayout(from);
    barrier.dstAccessMask = AccessForLayout(to);

    vkCmdPipelineBarrier(cmd, StageForLayout(from), StageForLayout(to), 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

} // namespace DlssNr
