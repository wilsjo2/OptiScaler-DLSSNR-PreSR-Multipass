#include "pch.h"
#include "DlssNr_Dx12_State.h"
#include <dlssnr/DlssNr_StreamlinePicture.h>

auto DlssNr_Dx12::State::FinishedPictureResetCommandList(ID3D12CommandList* cmd) -> void
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto* identity = DlssNr::Detail::ActiveResetBatchIdentity();
    if (!identity)
    {
        ID3D12CommandList* real = nullptr;
        identity = Util::CheckForRealObject(__FUNCTION__, cmd, (IUnknown**) &real) ? real : cmd;
    }
    lifetime.ResetRecording(identity);
    deferredSr.lifetime.ResetRecording(identity);
    denoiseFirst.lifetime.ResetRecording(identity);
    if (denoiseFirst.denoiseTime)
        denoiseFirst.denoiseTime->ResetRecording(identity);
    if (denoiseFirst.enlargeTime)
        denoiseFirst.enlargeTime->ResetRecording(identity);
    captureFrames.ResetRecording(identity);
    if (enlarger)
        enlarger->lifetime.ResetRecording(identity);
    for (auto& old : retiredEnlargers)
        old->lifetime.ResetRecording(identity);
    CollectEnlargers();
    if (enlarger && !enlarger->submitted && enlarger->creation == identity)
    {
        enlarger->failed = true;
        enlargementStatus = "DLSS enlargement initialization was discarded; use Retry.";
    }
    for (auto& model : nr.models)
        model.ResetRecording(identity);
    if (inputHold.captureCommands == identity || inputHold.captureCommands == cmd)
    {
        inputHold.active = false; // recording was discarded before submission
        inputHold.captureCommands = nullptr;
        nr.heldActive = false;
    }
    if (gpuTime)
        gpuTime->ResetRecording(identity);
    if (ngxTime)
        ngxTime->ResetRecording(identity);
    if (!late.tracking.load())
        return;
    for (auto& slot : late.slots)
        if (slot.pending && !slot.submitted && (slot.producer == identity || slot.producer == cmd))
        {
            slot.pending = false;
            slot.done = slot.ready - 1; // discarded recording: no GPU signal was promised
            late.reset = true;
        }
}

auto DlssNr_Dx12::State::WaitForFinishedPicture() -> bool
{
    if (!late.tracking.load())
        return true;
    std::lock_guard<std::recursive_mutex> lock(mutex);
    late.Cancel();
    for (auto& slot : late.slots)
    {
        if (!slot.submitted || late.Finished(slot))
            continue;
        if (slot.fence->GetCompletedValue() == UINT64_MAX)
            return false; // Device removal is not a completed submission.
        HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event)
            return false;
        const auto hr = slot.fence->SetEventOnCompletion(slot.done, event);
        const bool finished = SUCCEEDED(hr) && WaitForSingleObject(event, 5000) == WAIT_OBJECT_0;
        CloseHandle(event);
        if (!finished || !late.Finished(slot))
            return false;
    }
    return late.dx11.Drain();
}

auto DlssNr_Dx12::State::FinishedPictureStatus() -> std::string
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    return late.status;
}

auto DlssNr_Dx12::State::FinishedPictureSubmitted(ID3D12CommandQueue* queue, UINT count,
                                                  ID3D12CommandList* const* lists) -> void
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    lifetime.Submitted(queue, count, lists);
    deferredSr.lifetime.Submitted(queue, count, lists);
    denoiseFirst.lifetime.Submitted(queue, count, lists);
    captureFrames.Submitted(queue, count, lists);
    if (enlarger)
        enlarger->lifetime.Submitted(queue, count, lists);
    for (auto& old : retiredEnlargers)
        old->lifetime.Submitted(queue, count, lists);
    for (auto& model : nr.models)
        model.Submitted(queue, count, lists);
    CollectEnlargers();

    ID3D12CommandQueue* realQueue = nullptr;
    ID3D12CommandList* const* realLists = nullptr;
    UINT realCount = 0;
    const bool hasBatch = DlssNr::Detail::ActiveSubmitBatchInfo(realQueue, realLists, realCount);
    ID3D12CommandList* const* matchLists = hasBatch ? realLists : lists;
    const UINT matchCount = hasBatch ? realCount : count;
    if (!hasBatch)
    {
        ID3D12CommandQueue* rq = nullptr;
        realQueue = Util::CheckForRealObject(__FUNCTION__, queue, (IUnknown**) &rq) ? rq : queue;
    }

    ID3D12Fence* sharedFence = nullptr;
    UINT64 sharedValue = 0;
    const bool hasSharedSignal = DlssNr::Detail::ActiveSubmitBatchSignal(sharedFence, sharedValue);

    if (denoiseFirst.denoiseTime)
        denoiseFirst.denoiseTime->Submitted(queue, matchCount, matchLists, hasSharedSignal ? sharedFence : nullptr,
                                            sharedValue);
    if (denoiseFirst.enlargeTime)
        denoiseFirst.enlargeTime->Submitted(queue, matchCount, matchLists, hasSharedSignal ? sharedFence : nullptr,
                                            sharedValue);
    if (enlarger && !enlarger->submitted)
    {
        for (UINT i = 0; i < matchCount; ++i)
        {
            ID3D12CommandList* list = matchLists[i];
            if (!hasBatch)
            {
                ID3D12CommandList* realList = nullptr;
                if (Util::CheckForRealObject(__FUNCTION__, list, (IUnknown**) &realList))
                    list = realList;
            }
            if (list == enlarger->creation)
            {
                enlarger->queue = realQueue;
                enlarger->submitted = true;
                LOG_INFO("NR DLSS enlargement initialization submitted on producer queue {}", (void*) realQueue);
            }
        }
    }
    if (inputHold.captureCommands)
        for (UINT i = 0; i < matchCount; ++i)
            if (matchLists[i] == inputHold.captureCommands || lists[i] == inputHold.captureCommands)
                inputHold.captureCommands = nullptr;
    if (gpuTime)
        gpuTime->Submitted(queue, matchCount, matchLists, hasSharedSignal ? sharedFence : nullptr, sharedValue);
    if (ngxTime)
        ngxTime->Submitted(queue, matchCount, matchLists, hasSharedSignal ? sharedFence : nullptr, sharedValue);
    if (!late.tracking.load())
        return;
    for (auto& slot : late.slots)
        if (slot.pending && !slot.submitted)
            for (UINT i = 0; i < matchCount; ++i)
                if (matchLists[i] == slot.producer || lists[i] == slot.producer)
                {
                    // Signal after ExecuteCommandLists, never when merely recording the copy.
                    slot.submitted = true;
                    late.producerQueue = queue;
                    slot.producerQueue = realQueue;
                    if (FAILED(queue->Signal(slot.fence.Get(), slot.ready)))
                    {
                        // The copy already executed. Keep its unsignalled fence protecting
                        // the slot instead of treating this as a discarded recording.
                        slot.pending = false;
                        late.Say("The graphics queue stopped. Restart the game to retry.");
                    }
                    break;
                }
}

auto DlssNr_Dx12::State::FinishedColorSpace(IDXGISwapChain* swapchain, DXGI_FORMAT format) -> DXGI_COLOR_SPACE_TYPE
{
    auto space = format == DXGI_FORMAT_R16G16B16A16_FLOAT ? DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
                                                          : DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
    UINT size = sizeof(space);
    swapchain->GetPrivateData(DlssNr::FinishedColorSpaceKey, &size, &space);
    return space;
}

auto DlssNr_Dx12::State::ApplyToFinishedPictureDx11(IDXGISwapChain* swapchain) -> void
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (!swapchain || !late.device || !late.producerQueue ||
        !Config::Instance()->DlssNrFinishedPicture.value_or_default() ||
        !Config::Instance()->DlssNrEnabled.value_or_default())
        return;
    const bool heldPicture = Config::Instance()->DlssNrHoldFrame.value_or_default() && inputHold.active &&
                             late.heldValid && late.heldGeneration == inputHold.generation;
    if (!heldPicture && std::none_of(late.slots.begin(), late.slots.end(),
                                     [](const auto& slot) { return slot.pending && slot.submitted; }))
        return;
    LateContext::ComPtr<IDXGISwapChain3> sc;
    LateContext::ComPtr<ID3D11Texture2D> picture;
    DXGI_SWAP_CHAIN_DESC desc {};
    if (FAILED(swapchain->GetDesc(&desc)))
        return;
    // Blt-model chains expose buffer zero; flip-model chains rotate the current index.
    UINT index = 0;
    if ((desc.SwapEffect == DXGI_SWAP_EFFECT_FLIP_DISCARD || desc.SwapEffect == DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL) &&
        SUCCEEDED(swapchain->QueryInterface(IID_PPV_ARGS(&sc))))
        index = sc->GetCurrentBackBufferIndex();
    if (FAILED(swapchain->GetBuffer(index, IID_PPV_ARGS(&picture))))
        return;
    auto* color = late.dx11.Begin(picture.Get(), late.device.Get(), late.producerQueue.Get());
    if (!color)
    {
        late.Say("The DirectX 11 finished-picture bridge is unavailable for this device or screen format.");
        return;
    }
    const bool ran =
        ApplyFinishedColor(color, late.producerQueue.Get(), FinishedColorSpace(swapchain, color->GetDesc().Format));
    if (!late.dx11.End(picture.Get(), ran))
        late.Say("The DirectX 11 finished-picture transfer failed. Restart the game to retry.");
}
