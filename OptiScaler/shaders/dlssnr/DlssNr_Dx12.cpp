#include "pch.h"
#include <dlssnr/DlssNr_StreamlinePicture.h>
#include "DlssNr_Dx12_State.h"
#include <dlssnr/NrNvfp4.h>
#include <atomic>
#include <list>
#include <set>
#include "precompile/DlssNr_Shader.h"
#include "precompile/dlssnr_residual_Shader.h"
#include "precompile/dlssnr_finished_color_Shader.h"
#include "precompile/dlssnr_spatial_Shader.h"
#include "precompile/dlssnr_spatial_guides_Shader.h"
#include "precompile/dlssnr_denoise_first_Shader.h"
#include "precompile/dlssnr_raw_residual_Shader.h"
#include "precompile/dlssnr_reapply_Shader.h"

namespace
{
std::recursive_mutex nrOwnersMutex;
std::vector<DlssNr_Dx12*> nrOwners;
std::atomic<uint32_t> nrOwnerCount { 0 };
std::atomic<bool> nrFirstSubmissionSeen { false };
constexpr size_t kTrackedCmdSlots = 64;
std::array<std::atomic<uintptr_t>, kTrackedCmdSlots> nrTrackedCmds {};
std::atomic<uint32_t> nrTrackedCmdCount { 0 };
std::atomic<uint32_t> nrTrackedCmdOverflow { 0 };

bool InsertTrackedCmdPtr(uintptr_t ptr)
{
    if (!ptr)
        return true;
    size_t freeSlot = kTrackedCmdSlots;
    for (size_t i = 0; i < kTrackedCmdSlots; ++i)
    {
        const auto v = nrTrackedCmds[i].load(std::memory_order_relaxed);
        if (v == ptr)
            return true;
        if (v == 0 && freeSlot == kTrackedCmdSlots)
            freeSlot = i;
    }
    if (freeSlot == kTrackedCmdSlots)
    {
        nrTrackedCmdOverflow.fetch_add(1, std::memory_order_release);
        return false;
    }
    nrTrackedCmds[freeSlot].store(ptr, std::memory_order_relaxed);
    nrTrackedCmdCount.fetch_add(1, std::memory_order_release);
    return true;
}

void TrackNrCommandList(ID3D12CommandList* cmd)
{
    if (!cmd)
        return;
    const auto raw = reinterpret_cast<uintptr_t>(cmd);
    for (size_t i = 0; i < kTrackedCmdSlots; ++i)
        if (nrTrackedCmds[i].load(std::memory_order_relaxed) == raw)
            return;
    InsertTrackedCmdPtr(raw);
    ID3D12CommandList* real = nullptr;
    if (Util::CheckForRealObject(__FUNCTION__, cmd, (IUnknown**) &real) && real && real != cmd)
        InsertTrackedCmdPtr(reinterpret_cast<uintptr_t>(real));
}

bool IsNrCommandListTracked(ID3D12CommandList* cmd)
{
    if (!cmd)
        return false;
    if (nrTrackedCmdOverflow.load(std::memory_order_acquire) != 0)
        return true;
    if (nrTrackedCmdCount.load(std::memory_order_acquire) == 0)
        return false;
    const auto ptr = reinterpret_cast<uintptr_t>(cmd);
    for (size_t i = 0; i < kTrackedCmdSlots; ++i)
        if (nrTrackedCmds[i].load(std::memory_order_relaxed) == ptr)
            return true;
    return false;
}

void UntrackNrCommandList(ID3D12CommandList* rawCmd, ID3D12CommandList* realCmd)
{
    const auto raw = reinterpret_cast<uintptr_t>(rawCmd);
    const auto real = reinterpret_cast<uintptr_t>(realCmd);
    for (size_t i = 0; i < kTrackedCmdSlots; ++i)
    {
        const auto v = nrTrackedCmds[i].load(std::memory_order_relaxed);
        if (v != 0 && (v == raw || (real != 0 && v == real)))
        {
            nrTrackedCmds[i].store(0, std::memory_order_relaxed);
            nrTrackedCmdCount.fetch_sub(1, std::memory_order_release);
        }
    }
}

void ClearTrackedNrCommandLists()
{
    for (auto& slot : nrTrackedCmds)
        slot.store(0, std::memory_order_relaxed);
    nrTrackedCmdCount.store(0, std::memory_order_release);
    nrTrackedCmdOverflow.store(0, std::memory_order_release);
}
// Unsubmitted game command lists can reach the device even after their NR owner was abandoned.
std::set<ID3D12Device*> devicesWithAbandonedRecordings;
std::atomic_uint nrCaptureOutstanding { 0 };
// Only unresolved work at process teardown is intentionally retained. During the session
// retired owners stay registered for submission/reset callbacks until they can be reclaimed.
auto& RetiredNrOwners()
{
    static auto* owners = new std::list<std::unique_ptr<DlssNr_Dx12>>;
    return *owners;
}
unsigned nrNotificationDepth = 0;
void CollectRetiredNrOwners()
{
    static bool collecting = false;
    if (collecting || nrNotificationDepth)
        return;
    collecting = true;
    auto& owners = RetiredNrOwners();
    for (auto it = owners.begin(); it != owners.end();)
    {
        if (!(*it)->ReadyToDestroy())
        {
            ++it;
            continue;
        }
        auto finished = std::move(*it);
        it = owners.erase(it);
        finished.reset(); // May enqueue a child codec; list iterators remain valid.
        LOG_INFO("DLSS-NR: reclaimed retired GPU owner; {} waiting", owners.size());
    }
    collecting = false;
}
struct NrNotificationScope
{
    NrNotificationScope() { ++nrNotificationDepth; }
    ~NrNotificationScope()
    {
        --nrNotificationDepth;
        CollectRetiredNrOwners();
    }
};
DlssNr_Dx12* activeNrOwner = nullptr;
void ActivateNrOwner(DlssNr_Dx12* owner)
{
    if (std::find(nrOwners.begin(), nrOwners.end(), owner) == nrOwners.end())
    {
        nrOwners.push_back(owner);
        nrOwnerCount.store(static_cast<uint32_t>(nrOwners.size()), std::memory_order_release);
    }
    activeNrOwner = owner;
}
} // namespace

// ---------------------------------------------------------------------------------------------
// The pass itself. Everything above is what it is made of; everything below is the shape the rest
// of OptiScaler sees.
// ---------------------------------------------------------------------------------------------

DlssNr_Dx12::DlssNr_Dx12(std::string InName, ID3D12Device* InDevice)
    : Shader_Dx12(InName, InDevice), _state(std::make_unique<State>(*this))
{
    if (InDevice == nullptr)
    {
        LOG_ERROR("InDevice is nullptr!");
        return;
    }

    LOG_DEBUG("{0} start!", _name);

    // Five inputs, two outputs, one constant buffer, and a clamped linear sampler.
    //
    // The sampler exists because the model may be run below full resolution, in which case its answer
    // has to be read back at a different size from the frame it is being transferred onto.
    D3D12_STATIC_SAMPLER_DESC sampler {};
    sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    sampler.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sampler.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sampler.MaxLOD = D3D12_FLOAT32_MAX;
    sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    if (!SetupRootSignature(InDevice, kSrvCount, kUavCount, 1, 0, 0, 1, &sampler))
    {
        LOG_ERROR("[{0}] Failed to setup root signature", _name);
        return;
    }

    D3D12_RESOURCE_DESC desc = CD3DX12_RESOURCE_DESC::Buffer(UINT64(DLSSNR_NUM_OF_HEAPS) * kCbStride);
    auto heapProps = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_UPLOAD);
    auto result = InDevice->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &desc,
                                                    D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                    IID_PPV_ARGS(&_cbRing));
    if (result != S_OK)
    {
        LOG_ERROR("[{0}] CreateCommittedResource (CB ring) error {1:x}", _name, (unsigned int) result);
        return;
    }

    CD3DX12_RANGE readRange(0, 0);
    result = _cbRing->Map(0, &readRange, reinterpret_cast<void**>(&_cbRingMapped));
    if (result != S_OK || !_cbRingMapped)
    {
        LOG_ERROR("[{0}] Map (CB ring) error {1:x}", _name, (unsigned int) result);
        _cbRing->Release();
        _cbRing = nullptr;
        return;
    }
    _cbRingGpuAddr = _cbRing->GetGPUVirtualAddress();

    // Precompiled, with no source fallback. The shader used to be compiled at runtime from a string,
    // which would have meant no shader at all for anyone leaving UsePrecompiledShaders at its
    // default.
    if (!CreateComputePipeline(InDevice, &_pipelineState, DlssNr_cso, sizeof(DlssNr_cso), nullptr))
    {
        LOG_ERROR("[{0}] Failed to create the compute pipeline", _name);
        return;
    }

    // Second PSO for the ResidualAcrossRR v2 accumulator (its own blob, same root signature).
    // A failure here is not fatal to the class -- only that experimental mode goes unavailable.
    if (!CreateComputePipeline(InDevice, &_residualPipelineState, dlssnr_residual_cso, sizeof(dlssnr_residual_cso),
                               nullptr))
    {
        _residualPipelineState = nullptr;
        LOG_WARN("[{0}] ResidualAcrossRR compute pipeline unavailable", _name);
    }

    {
        ScopedSkipHeapCapture skipHeapCapture {};
        D3D12_DESCRIPTOR_HEAP_DESC heapDesc {};
        heapDesc.NumDescriptors = DLSSNR_NUM_OF_HEAPS * kDescriptorsPerSlot;
        heapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        heapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(InDevice->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&_ringHeap))))
        {
            LOG_ERROR("[{0}] Failed to create unified descriptor ring heap", _name);
            return;
        }
        _descriptorSize = InDevice->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        _ringCpuStart = _ringHeap->GetCPUDescriptorHandleForHeapStart();
        _ringGpuStart = _ringHeap->GetGPUDescriptorHandleForHeapStart();
        for (uint32_t slot = 0; slot < DLSSNR_NUM_OF_HEAPS; ++slot)
        {
            D3D12_CONSTANT_BUFFER_VIEW_DESC cbvDesc {};
            cbvDesc.BufferLocation = _cbRingGpuAddr + UINT64(slot) * kCbStride;
            cbvDesc.SizeInBytes = kCbStride;
            D3D12_CPU_DESCRIPTOR_HANDLE cbvCpu { _ringCpuStart.ptr +
                                                 SIZE_T(slot * kDescriptorsPerSlot + kSrvCount + kUavCount) *
                                                     _descriptorSize };
            InDevice->CreateConstantBufferView(&cbvDesc, cbvCpu);
        }
        _init = true;
    }
    if (_init)
        ResTrack_Dx12::HookLateNrQueue(InDevice); // Observe feature-creation submissions too, before the first Run.
    // Codec-only instances never call Dispatch/ProcessSeam, but still record GPU work.
    std::lock_guard lock(nrOwnersMutex);
    nrOwners.push_back(this);
    nrOwnerCount.store(static_cast<uint32_t>(nrOwners.size()), std::memory_order_release);
}

bool DlssNr_Dx12::DispatchPass(ID3D12GraphicsCommandList* InCmdList, const DlssNrConstants& InConstants,
                               ID3D12Resource* InSource, ID3D12Resource* InModel, ID3D12Resource* InOriginal,
                               ID3D12Resource* InMotion, ID3D12Resource* InPrevEdit, ID3D12Resource* OutTarget,
                               ID3D12Resource* OutKeep, uint32_t* immutableSlot)
{
    std::lock_guard ownersLock(nrOwnersMutex);
    std::lock_guard stateLock(_state->mutex);
    auto* pipeline = _pipelineState;
    if (InConstants.Mode == DlssNrMode_RawResidual)
    {
        if (!_rawResidualPipelineState)
            CreateComputePipeline(_device, &_rawResidualPipelineState, dlssnr_raw_residual_cso,
                                  sizeof(dlssnr_raw_residual_cso), nullptr);
        pipeline = _rawResidualPipelineState;
    }
    else if (InConstants.Mode == DlssNrMode_Reapply)
    {
        if (!_reapplyPipelineState)
            CreateComputePipeline(_device, &_reapplyPipelineState, dlssnr_reapply_cso, sizeof(dlssnr_reapply_cso),
                                  nullptr);
        pipeline = _reapplyPipelineState;
    }
    return DispatchCompute(InCmdList, InConstants, pipeline, InSource, InModel, InOriginal, InMotion, InPrevEdit,
                           OutTarget, OutKeep, immutableSlot);
}

bool DlssNr_Dx12::DispatchCompute(ID3D12GraphicsCommandList* InCmdList, const DlssNrConstants& InConstants,
                                  ID3D12PipelineState* pipeline, ID3D12Resource* InSource, ID3D12Resource* InModel,
                                  ID3D12Resource* InOriginal, ID3D12Resource* InMotion, ID3D12Resource* InPrevEdit,
                                  ID3D12Resource* OutTarget, ID3D12Resource* OutKeep, uint32_t* immutableSlot)
{
    if (InCmdList != _state->activeRunCmdList)
    {
        TrackNrCommandList(InCmdList);
        _state->lifetime.Record(InCmdList);
    }
    if (!_init || !pipeline || !InCmdList || !_device || !InSource || !OutTarget || !_ringHeap || !_cbRingMapped)
        return false;

    const bool reuse = immutableSlot && *immutableSlot != UINT32_MAX;
    const uint32_t slot = reuse ? *immutableSlot : _heapIndex;
    if (!reuse)
        _heapIndex = (_heapIndex + 1) % DLSSNR_NUM_OF_HEAPS;

    const SIZE_T slotBaseOffset = SIZE_T(slot) * kDescriptorsPerSlot * _descriptorSize;
    if (!reuse)
    {
        // Every slot in the table gets a view, whether the mode reads it or not. An unbound descriptor is
        // not an empty read; it is a read from nothing, and the source stands in wherever a mode has
        // nothing of its own to put there.
        ID3D12Resource* const srvs[kSrvCount] = {
            InSource,
            InModel != nullptr ? InModel : InSource,
            InOriginal != nullptr ? InOriginal : InSource,
            InMotion != nullptr ? InMotion : InSource,
            InPrevEdit != nullptr ? InPrevEdit : InSource,
        };

        for (uint32_t i = 0; i < kSrvCount; ++i)
        {
            // Copied depth guides already use an SRV format; the upstream translator maps it back to a DSV.
            const bool translate = srvs[i]->GetDesc().Format != DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
            D3D12_CPU_DESCRIPTOR_HANDLE cpu { _ringCpuStart.ptr + slotBaseOffset + SIZE_T(i) * _descriptorSize };
            CreateShaderResourceView(_device, srvs[i], cpu, DXGI_FORMAT_UNKNOWN, translate);
        }

        ID3D12Resource* const uavs[kUavCount] = {
            OutTarget,
            OutKeep != nullptr ? OutKeep : OutTarget,
        };

        for (uint32_t i = 0; i < kUavCount; ++i)
        {
            D3D12_CPU_DESCRIPTOR_HANDLE cpu { _ringCpuStart.ptr + slotBaseOffset +
                                              SIZE_T(kSrvCount + i) * _descriptorSize };
            CreateUnorderedAccessView(_device, uavs[i], cpu, 0);
        }

        // CBVs for all ring slots were created once at initialization; just copy constants into the mapped ring.
        std::memcpy(_cbRingMapped + SIZE_T(slot) * kCbStride, &InConstants, sizeof(InConstants));

        if (immutableSlot)
            *immutableSlot = slot;
    }

    ID3D12DescriptorHeap* heaps[] = { _ringHeap };
    InCmdList->SetDescriptorHeaps(_countof(heaps), heaps);
    InCmdList->SetComputeRootSignature(_rootSignature);
    InCmdList->SetPipelineState(pipeline);
    D3D12_GPU_DESCRIPTOR_HANDLE tableGpu { _ringGpuStart.ptr +
                                           UINT64(slot) * kDescriptorsPerSlot * _descriptorSize };
    InCmdList->SetComputeRootDescriptorTable(0, tableGpu);

    // Sized from the constants rather than from a resource, because the pass that shrinks the proxy
    // writes fewer pixels than its source has.
    const UINT dispatchWidth = InConstants.Mode == DlssNrMode_Meter
                                   ? InConstants.Width
                                   : (InConstants.Width + _numThreadsX - 1) / _numThreadsX;
    const UINT dispatchHeight = InConstants.Mode == DlssNrMode_Meter
                                    ? InConstants.Height
                                    : (InConstants.Height + _numThreadsY - 1) / _numThreadsY;
    InCmdList->Dispatch(dispatchWidth, dispatchHeight, 1);

    return true;
}

void DlssNr_Dx12::Retire(std::unique_ptr<DlssNr_Dx12> owner)
{
    if (!owner)
        return;
    if (::State::Instance().isShuttingDown)
    {
        owner.release(); // No locks, GPU calls or destructors under the loader lock.
        return;
    }
    std::lock_guard lock(nrOwnersMutex);
    if (activeNrOwner == owner.get())
        activeNrOwner = nullptr;
    DlssNr::ClearStatus(owner.get());
    {
        std::lock_guard stateLock(owner->_state->mutex);
        owner->_state->late.Cancel();
    }
    RetiredNrOwners().push_back(std::move(owner));
    LOG_INFO("DLSS-NR: retaining retired GPU owner until recordings finish; {} waiting", RetiredNrOwners().size());
}

bool DlssNr_Dx12::ReadyToDestroy()
{
    std::lock_guard lock(_state->mutex);
    _state->CollectEnlargers();
    if (_state->collectingEnlargers)
        return false;
    if (!_state->retiredEnlargers.empty() || (_state->enlarger && !_state->enlarger->lifetime.Idle()))
        return false;
    if (!_state->lifetime.Idle() || !_state->deferredSr.lifetime.Idle() || !_state->denoiseFirst.lifetime.Idle())
        return false;
    for (auto& model : _state->nr.models)
        if (!model.Idle())
            return false;
    for (const auto& slot : _state->late.slots)
        if (slot.submitted && !_state->late.Finished(slot))
            return false;
    return _state->late.dx11.Idle();
}

void DlssNr_Dx12::FinishSubmitted()
{
    std::lock_guard lock(_state->mutex);
    _state->lifetime.FinishSubmitted();
    _state->deferredSr.lifetime.FinishSubmitted();
    _state->denoiseFirst.lifetime.FinishSubmitted();
    _state->captureFrames.FinishSubmitted();
    if (_state->enlarger)
        _state->enlarger->lifetime.FinishSubmitted();
    for (auto& old : _state->retiredEnlargers)
        old->lifetime.FinishSubmitted();
    for (auto& model : _state->nr.models)
        model.FinishSubmitted();
}

DlssNr_Dx12::~DlssNr_Dx12()
{
    if (::State::Instance().isShuttingDown)
    {
        _state.release();
        _ringHeap = nullptr;
        _cbRing = nullptr;
        _cbRingMapped = nullptr;
        GpuTime.release();
        return;
    }
    std::lock_guard lock(nrOwnersMutex);
    std::erase(nrOwners, this);
    nrOwnerCount.store(static_cast<uint32_t>(nrOwners.size()), std::memory_order_release);
    if (nrOwners.empty())
        ClearTrackedNrCommandLists();
    if (activeNrOwner == this)
        activeNrOwner = nullptr;
    DlssNr::ClearStatus(this);
    const bool finished = _state->WaitForFinishedPicture();
    if (!finished || !_state->lifetime.Idle())
    {
        devicesWithAbandonedRecordings.insert(_device);
        LOG_WARN("DLSS-NR: abandoning GPU ownership with unresolved command recordings at teardown");
        _state.release();
        _ringHeap = nullptr;
        _cbRing = nullptr;
        _cbRingMapped = nullptr;
        _rootSignature = nullptr;
        _pipelineState = nullptr;
        _constantBuffer = nullptr;
        GpuTime.release();
        return;
    }
    // The 4-bit kernels' objects on this device go with the last NR owner, when no recording of any pass's feature is
    // unresolved (the features themselves are then released with the state below).
    bool modelsIdle = true;
    for (auto& model : _state->nr.models)
        modelsIdle = modelsIdle && model.Idle();
    if (!modelsIdle)
        devicesWithAbandonedRecordings.insert(_device);
    const bool lastOwner =
        std::none_of(nrOwners.begin(), nrOwners.end(), [this](const auto* owner) { return owner->_device == _device; });
    _state.reset();
    if (lastOwner && !devicesWithAbandonedRecordings.contains(_device))
        DlssNr::Nvfp4::Release(_device);
    if (_cbRing && _cbRingMapped)
    {
        _cbRing->Unmap(0, nullptr);
        _cbRingMapped = nullptr;
    }
    DeferredRelease::Release(_ringHeap);
    DeferredRelease::Release(_cbRing);
    if (_finishedColorPipelineState)
        _finishedColorPipelineState->Release();
    if (_rawResidualPipelineState)
        _rawResidualPipelineState->Release();
    if (_reapplyPipelineState)
        _reapplyPipelineState->Release();

    if (_residualPipelineState != nullptr)
    {
        _residualPipelineState->Release();
        _residualPipelineState = nullptr;
    }
    if (_spatialPipelineState != nullptr)
    {
        _spatialPipelineState->Release();
        _spatialPipelineState = nullptr;
    }
    if (_spatialGuidesPipelineState != nullptr)
    {
        _spatialGuidesPipelineState->Release();
        _spatialGuidesPipelineState = nullptr;
    }
    if (_denoiseFirstPipelineState != nullptr)
    {
        _denoiseFirstPipelineState->Release();
        _denoiseFirstPipelineState = nullptr;
    }
}

bool DlssNr_Dx12::DispatchDenoiseFirstPass(ID3D12GraphicsCommandList* cmd, const DlssNrConstants& constants,
                                           ID3D12Resource* raw, ID3D12Resource* model, ID3D12Resource* clean,
                                           ID3D12Resource* target)
{
    std::lock_guard ownersLock(nrOwnersMutex);
    std::lock_guard stateLock(_state->mutex);
    if (!_denoiseFirstPipelineState && _init)
        CreateComputePipeline(_device, &_denoiseFirstPipelineState, dlssnr_denoise_first_cso,
                              sizeof(dlssnr_denoise_first_cso), nullptr);
    if (!_denoiseFirstPipelineState)
        return false;
    return DispatchCompute(cmd, constants, _denoiseFirstPipelineState, raw, model, clean, nullptr, nullptr, target,
                           nullptr, nullptr);
}

DlssNr_Dx12::DenoiseFirstHandoff DlssNr_Dx12::DenoiseFirstBefore(ID3D12GraphicsCommandList* cmd,
                                                                 NVSDK_NGX_Parameter* params, uint32_t featureFlags,
                                                                 ID3D12CommandQueue* queue, bool rayReconstruction,
                                                                 unsigned long long submissionEpoch)
{
    std::lock_guard ownersLock(nrOwnersMutex);
    ActivateNrOwner(this);
    TrackNrCommandList(cmd);
    std::lock_guard stateLock(_state->mutex);
    _state->ConsumeControls();
    struct Publish
    {
        State& s;
        ~Publish() { s.Publish(); }
    } publish { *_state };
    if (!_init || !cmd || !params)
        return {};
    return _state->denoiseFirst.Before(cmd, params, featureFlags, submissionEpoch, queue, rayReconstruction);
}

void DlssNr_Dx12::DenoiseFirstAfter(ID3D12GraphicsCommandList* cmd, NVSDK_NGX_Parameter* params, ID3D12Resource* output,
                                    bool upscaled)
{
    std::lock_guard ownersLock(nrOwnersMutex);
    TrackNrCommandList(cmd);
    std::lock_guard stateLock(_state->mutex);
    _state->denoiseFirst.After(cmd, params, output, upscaled);
}

std::string DlssNr_Dx12::DenoiseStatus()
{
    std::lock_guard stateLock(_state->mutex);
    auto& df = _state->denoiseFirst;
    std::string text = df.status;
    // Live timings are appended at read time, never put into the logged status text.
    if (df.current && !df.current->failed)
    {
        char timing[64];
        if (df.lastDenoiseTime)
        {
            std::snprintf(timing, sizeof(timing), " [1:1 pass %.2f ms", *df.lastDenoiseTime);
            text += timing;
            if (df.current->step == State::DenoiseFirstContext::PrivateSr && df.lastEnlargeTime)
            {
                std::snprintf(timing, sizeof(timing), ", private SR %.2f ms", *df.lastEnlargeTime);
                text += timing;
            }
            text += "]";
        }
    }
    return text;
}

bool DlssNr_Dx12::SpatialReady()
{
    std::lock_guard ownersLock(nrOwnersMutex);
    std::lock_guard stateLock(_state->mutex);
    if (!_init)
        return false;
    if (!_spatialPipelineState)
        CreateComputePipeline(_device, &_spatialPipelineState, dlssnr_spatial_cso, sizeof(dlssnr_spatial_cso), nullptr);
    if (!_spatialGuidesPipelineState)
        CreateComputePipeline(_device, &_spatialGuidesPipelineState, dlssnr_spatial_guides_cso,
                              sizeof(dlssnr_spatial_guides_cso), nullptr);
    return _spatialPipelineState != nullptr && _spatialGuidesPipelineState != nullptr;
}

bool DlssNr_Dx12::DispatchSpatial(ID3D12GraphicsCommandList* cmd, const DlssNr::Spatial::Constants& constants,
                                  ID3D12Resource* source, ID3D12Resource* depthOrAnswer, ID3D12Resource* motion,
                                  ID3D12Resource* target, ID3D12Resource* secondary)
{
    static_assert(sizeof(DlssNr::Spatial::Constants) == sizeof(DlssNrConstants));
    DlssNrConstants bytes {};
    std::memcpy(&bytes, &constants, sizeof(bytes));
    std::lock_guard ownersLock(nrOwnersMutex);
    std::lock_guard stateLock(_state->mutex);
    auto* pipeline = constants.mode == 101 ? _spatialGuidesPipelineState : _spatialPipelineState;
    return DispatchCompute(cmd, bytes, pipeline, source, depthOrAnswer, motion, nullptr, nullptr, target, secondary,
                           nullptr);
}

bool DlssNr_Dx12::DispatchResidualPass(ID3D12GraphicsCommandList* InCmdList, const DlssNrConstants& InConstants,
                                       ID3D12Resource* InSource, ID3D12Resource* InModel, ID3D12Resource* InOriginal,
                                       ID3D12Resource* InMotion, ID3D12Resource* OutTarget, bool finishedColor)
{
    std::lock_guard ownersLock(nrOwnersMutex);
    std::lock_guard stateLock(_state->mutex);
    if (finishedColor && !_finishedColorPipelineState && _init)
        CreateComputePipeline(_device, &_finishedColorPipelineState, dlssnr_finished_color_cso,
                              sizeof(dlssnr_finished_color_cso), nullptr);
    auto* pipeline = finishedColor ? _finishedColorPipelineState : _residualPipelineState;
    return DispatchCompute(InCmdList, InConstants, pipeline, InSource, InModel, InOriginal, InMotion, nullptr,
                           OutTarget, nullptr, nullptr);
}

bool DlssNr_Dx12::CreateBufferResource(ID3D12Device* device, ID3D12Resource* source, D3D12_RESOURCE_STATES state)
{
    std::lock_guard ownersLock(nrOwnersMutex);
    std::lock_guard stateLock(_state->mutex);
    if (device == nullptr || source == nullptr)
        return false;
    auto desc = source->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1 ||
        desc.DepthOrArraySize != 1)
        return false;
    desc.MipLevels = 1;
    desc.Alignment = 0;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    desc.Flags = (desc.Flags | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) & ~D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
    if (_state->buffer != nullptr)
    {
        const auto previous = _state->buffer->GetDesc();
        if (previous.Width == desc.Width && previous.Height == desc.Height && previous.Format == desc.Format &&
            previous.Flags == desc.Flags)
            return true;
        _state->ParkNrResource(_state->buffer);
    }
    const auto heap = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_DEFAULT);
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                               IID_PPV_ARGS(&_state->buffer))))
        return false;
    _state->bufferState = state;
    return true;
}

void DlssNr_Dx12::SetBufferState(ID3D12GraphicsCommandList* cmdList, D3D12_RESOURCE_STATES state)
{
    std::lock_guard ownersLock(nrOwnersMutex);
    TrackNrCommandList(cmdList);
    std::lock_guard stateLock(_state->mutex);
    _state->lifetime.Record(cmdList);
    Shader_Dx12::SetBufferState(cmdList, state, _state->buffer, &_state->bufferState);
}

ID3D12Resource* DlssNr_Dx12::Buffer() { return _state->buffer; }
bool DlssNr_Dx12::CanRender() const { return _init && _state->buffer != nullptr; }

bool DlssNr_Dx12::Dispatch(ID3D12GraphicsCommandList* cmd, ID3D12Resource* colour, ID3D12Resource* depth,
                           ID3D12Resource* motion, ID3D12Resource* output, const DlssNrFrameInfo& frame,
                           ID3D12CommandQueue* queue)
{
    return DispatchConfigured(cmd, colour, depth, motion, output, frame, queue, nullptr);
}

bool DlssNr_Dx12::DispatchConfigured(ID3D12GraphicsCommandList* cmd, ID3D12Resource* colour, ID3D12Resource* depth,
                                      ID3D12Resource* motion, ID3D12Resource* output, const DlssNrFrameInfo& frame,
                                      ID3D12CommandQueue* queue, const Config* profile)
{
    std::lock_guard ownersLock(nrOwnersMutex);
    if (!profile)
        ActivateNrOwner(this);
    TrackNrCommandList(cmd);
    std::lock_guard stateLock(_state->mutex);
    const auto* previous = _state->passConfig;
    _state->passConfig = profile;
    if (!profile)
        _state->ConsumeControls();
    struct Publish
    {
        State& s;
        const Config* previous;
        bool publish;
        ~Publish()
        {
            s.passConfig = previous;
            if (publish)
                s.Publish();
        }
    } publish { *_state, previous, profile == nullptr };
    if (!_init || !cmd || !colour || !depth || !motion || !output)
        return false;
    auto info = frame;
    info.PipelineManagedStates = true;
    info.PrivateColorCopy = true;
    if (!info.RenderSubrectWidth)
        info.RenderSubrectWidth = info.Width;
    if (!info.RenderSubrectHeight)
        info.RenderSubrectHeight = info.Height;
    if (colour != output)
    {
        const auto source = colour->GetDesc(), target = output->GetDesc();
        if (source.Width != target.Width || source.Height != target.Height || source.Format != target.Format)
            return false;
    }
    const auto before = _state->nr.successfulDispatches;
    _state->Run(cmd, colour, depth, motion, output, info, queue);
    return _state->nr.successfulDispatches != before;
}

void DlssNr_Dx12::BeginInputHold(ID3D12GraphicsCommandList* cmd, NVSDK_NGX_Parameter* params,
                                 const D3D12_RESOURCE_STATES* inputStates)
{
    std::lock_guard ownersLock(nrOwnersMutex);
    TrackNrCommandList(cmd);
    std::lock_guard lock(_state->mutex);
    _state->BeginInputHold(cmd, params, inputStates);
}

void DlssNr_Dx12::EndInputHold(NVSDK_NGX_Parameter* params)
{
    std::lock_guard lock(_state->mutex);
    _state->inputHold.parameters.Restore(params);
}

bool DlssNr_Dx12::ProcessSeam(ID3D12GraphicsCommandList* cmd, NVSDK_NGX_Parameter* params, bool beforeUpscale,
                              ID3D12CommandQueue* queue, bool rayReconstruction, unsigned long long submissionEpoch,
                              bool interop, uint32_t featureFlags)
{
    std::lock_guard ownersLock(nrOwnersMutex);
    ActivateNrOwner(this);
    TrackNrCommandList(cmd);
    std::lock_guard stateLock(_state->mutex);
    _state->ConsumeControls();
    _state->featureFlags = featureFlags;
    const auto& cfg = *Config::Instance();
    // Both seams reach this scheduler; ordinary passes remain in the shared shader pipeline.
    const auto placement = DlssNr::ResolvePlacement(
        cfg.DlssNrRunBeforeSr.value_or_default(), cfg.DlssNrDeferredDlss.value_or_default(),
        cfg.DlssNrResidualAcrossRr.value_or_default(), cfg.DlssNrFinishedPicture.value_or_default());
    const bool special = placement.finished || placement.deferred;
    // Denoise first owns the ordinary seams in IFeature_Dx12; drop its private features when it is not the active mode.
    if (beforeUpscale)
        _state->denoiseFirst.Idle(!special && !interop && cfg.DlssNrEnabled.value_or_default() &&
                                  cfg.DlssNrDenoiseFirst.value_or_default() &&
                                  DlssNr::CanRunBeforeUpscale_Dx12(params));
    if (special)
        _state->EvaluateInternal(cmd, params, beforeUpscale, queue, rayReconstruction, submissionEpoch, interop);
    else
    {
        if (_state->lastFinishedMode != 0)
        {
            _state->lastFinishedMode = 0;
            _state->nr.reset = true;
            if (_state->gpuTime)
                _state->gpuTime->ClearLast();
            if (_state->ngxTime)
                _state->ngxTime->ClearLast();
            _state->lastGpuTime.reset();
            _state->lastNgxTime.reset();
        }
        _state->late.Cancel();
        _state->deferredSr.Cancel();
    }
    _state->Publish();
    return special;
}
void DlssNr_Dx12::DiagnosePipeline(unsigned stage, ID3D12GraphicsCommandList* cmd, NVSDK_NGX_Parameter* params,
                                   ID3D12Resource* color, uint32_t flags, bool rr, bool success, bool last)
{
    const bool active = _state->pipelineCaptureActive.load(std::memory_order_acquire);
    if (stage != 0 && !active)
        return;

    const char* triggeredLabel = nullptr;
    if (stage == 0)
    {
        static std::atomic<uint64_t> lastHotkeyPollMs { 0 };
        static std::atomic<bool> previousGameplay { false }, previousPhoto { false };
        const uint64_t now = GetTickCount64();
        const uint64_t prev = lastHotkeyPollMs.load(std::memory_order_relaxed);
        if (now - prev >= 100 && lastHotkeyPollMs.compare_exchange_strong(
                                     const_cast<uint64_t&>(prev), now, std::memory_order_relaxed))
        {
            const bool f8 = (GetAsyncKeyState(VK_F8) & 0x8000) != 0;
            const bool f9 = (GetAsyncKeyState(VK_F9) & 0x8000) != 0;
            bool gameplay = false, photo = false;
            if ((f8 || f9) && (GetAsyncKeyState(VK_CONTROL) & 0x8000) != 0)
            {
                DWORD foregroundProcess = 0;
                GetWindowThreadProcessId(GetForegroundWindow(), &foregroundProcess);
                if (foregroundProcess == GetCurrentProcessId())
                {
                    gameplay = f8;
                    photo = f9;
                }
            }
            const bool prevG = previousGameplay.exchange(gameplay, std::memory_order_relaxed);
            const bool prevP = previousPhoto.exchange(photo, std::memory_order_relaxed);
            if (gameplay && !prevG)
                triggeredLabel = "gameplay";
            else if (photo && !prevP)
                triggeredLabel = "photomode";
        }
        if (!triggeredLabel && !active)
            return;
    }

    std::lock_guard ownersLock(nrOwnersMutex);
    std::lock_guard stateLock(_state->mutex);
    auto& state = *_state;
    if (stage == 0)
    {
        state.lifetime.Collect();
        static unsigned runs = 0;
        const char* label = triggeredLabel;
        if (label && !state.pipelineCaptureRemaining && !nrCaptureOutstanding)
        {
            if (runs >= 8)
                LOG_WARN("NR pipeline capture: eight-run limit reached; restart to capture again");
            else
            {
                ++runs;
                SYSTEMTIME time {};
                GetLocalTime(&time);
                char folder[100];
                std::snprintf(folder, sizeof(folder), "%04u%02u%02u-%02u%02u%02u-%03u-%s-%u", time.wYear, time.wMonth,
                              time.wDay, time.wHour, time.wMinute, time.wSecond, time.wMilliseconds, label, runs);
                state.pipelineCaptureDirectory = Util::DllPath().parent_path() / "nr-pipeline-captures" / folder;
                state.pipelineCaptureRemaining = 4;
                state.pipelineCaptureActive.store(true, std::memory_order_release);
                LOG_INFO("NR pipeline capture armed: {} (four frames)", state.pipelineCaptureDirectory.string());
            }
        }
        if (!state.pipelineCaptureRemaining || state.pipelineCapture)
            return;
        auto job = std::make_unique<DlssNr::PipelineCaptureFrame>();
        if (!job->Init(_device))
        {
            state.pipelineCaptureRemaining = 0;
            state.pipelineCaptureActive.store(false, std::memory_order_release);
            LOG_ERROR("NR pipeline capture allocation failed");
            return;
        }
        job->directory = state.pipelineCaptureDirectory / std::to_string(4 - state.pipelineCaptureRemaining);
        job->metadata << "stage_semantics before_nr=scene_linear_input after_nr=NR_composed_RR_input "
                         "after_rr=upscaler_output_before_postprocessing clean=denoise_first_1to1_output "
                         "nr_clean=NR_on_clean composite=raw_plus_shifted_edit "
                         "after_nr_post=upscaler_output_after_post_upscale_NR\n"
                      << "game_frame " << ::State::Instance().frameCount << " command_list " << cmd << " parameters "
                      << params << " rr " << rr << " feature_flags " << flags << '\n';
        const auto& cfg = *Config::Instance();
        job->metadata << "nr_placement "
                      << (cfg.DlssNrDenoiseFirst.value_or_default()  ? "denoise_first"
                          : cfg.DlssNrRunBeforeSr.value_or_default() ? "before_upscale"
                                                                     : "after_upscale")
                      << " white_point_source " << cfg.DlssNrWhitePointSource.value_or_default()
                      << " white_point_scale " << cfg.DlssNrWhitePointScale.value_or_default() << " apply_model "
                      << cfg.DlssNrApplyModel.value_or_default() << '\n';
        job->metadata << "nr_passes " << cfg.DlssNrPasses.value_or_default() << " working_scale "
                      << cfg.DlssNrWorkingScale.value_or_default() << " nr_history_reset " << state.nr.reset << " hold "
                      << cfg.DlssNrHoldFrame.value_or_default() << '\n';
        for (const char* key :
             { NVSDK_NGX_Parameter_Reset, NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width,
               NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, NVSDK_NGX_Parameter_OutWidth,
               NVSDK_NGX_Parameter_OutHeight, NVSDK_NGX_Parameter_DLSS_Input_MV_SubrectBase_X,
               NVSDK_NGX_Parameter_DLSS_Input_MV_SubrectBase_Y, NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_X,
               NVSDK_NGX_Parameter_DLSS_Input_Depth_Subrect_Base_Y })
        {
            unsigned value = 0;
            auto result = params->Get(key, &value);
            job->metadata << key << ' ' << value << " get_result " << unsigned(result) << '\n';
        }
        for (const char* key :
             { NVSDK_NGX_Parameter_MV_Scale_X, NVSDK_NGX_Parameter_MV_Scale_Y, NVSDK_NGX_Parameter_Jitter_Offset_X,
               NVSDK_NGX_Parameter_Jitter_Offset_Y, NVSDK_NGX_Parameter_DLSS_Pre_Exposure,
               NVSDK_NGX_Parameter_DLSS_Exposure_Scale, NVSDK_NGX_Parameter_FrameTimeDeltaInMsec })
        {
            float value = 0;
            auto result = params->Get(key, &value);
            job->metadata << key << ' ' << value << " get_result " << unsigned(result) << '\n';
        }
        // Record descriptors of optional RR inputs without assuming their presence.
        for (const char* key : { "DLSS.Input.DiffuseAlbedo", "DLSS.Input.SpecularAlbedo", "GBuffer.Normals",
                                 "GBuffer.Roughness", "MotionVectorsReflection", "DLSSD.SpecularHitDistance",
                                 "DLSS.Input.ColorBeforeParticles", "DLSSD.DiffuseHitDistance" })
        {
            auto* resource = state.GetResource(params, key, key);
            job->metadata << key << " resource " << resource;
            if (resource)
            {
                auto desc = resource->GetDesc();
                job->metadata << " width " << desc.Width << " height " << desc.Height << " format " << desc.Format;
            }
            job->metadata << '\n';
        }
        state.pipelineCapture = job.release();
        ++nrCaptureOutstanding;
        TrackNrCommandList(cmd);
        state.lifetime.Record(cmd);
        const auto inputs = DlssNr::ResolveInputStates_Dx12(false);
        state.pipelineCapture->Copy(cmd, _device, "before_nr", color, inputs.color);
        state.pipelineCapture->Copy(cmd, _device, "motion",
                                    state.GetResource(params, NVSDK_NGX_Parameter_MotionVectors, "DLSSD.MotionVectors"),
                                    inputs.motion);
        state.pipelineCapture->Copy(cmd, _device, "depth",
                                    state.GetResource(params, NVSDK_NGX_Parameter_Depth, "DLSSD.Depth"), inputs.depth);
        state.pipelineCapture->Copy(
            cmd, _device, "exposure",
            state.GetResource(params, NVSDK_NGX_Parameter_ExposureTexture, "DLSSD.ExposureTexture"), inputs.exposure);
        return;
    }
    auto* job = state.pipelineCapture;
    if (!job)
        return;
    job->metadata << "stage " << stage << " success " << success << '\n';
    if (stage == 1)
    {
        job->metadata << "nr_model_evaluated " << state.modelRunning << '\n';
        job->Copy(cmd, _device, "after_nr", color, DlssNr::ResolveInputStates_Dx12(false).color);
        return;
    }
    if (stage == 2)
    {
        if (success)
            job->Copy(cmd, _device, "after_rr", color, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if (!last)
            return; // a post-upscale NR pass follows; stage 3 closes the frame
    }
    else if (stage == 3 && success && color)
    {
        job->metadata << "nr_model_evaluated " << state.modelRunning << '\n';
        const auto arrival = Config::Instance()->OutputResourceBarrier.has_value()
                                 ? (D3D12_RESOURCE_STATES) Config::Instance()->OutputResourceBarrier.value()
                                 : D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        job->Copy(cmd, _device, "after_nr_post", color, arrival);
    }
    job->End(cmd);
    state.pipelineCapture = nullptr;
    --state.pipelineCaptureRemaining;
    if (!state.pipelineCaptureRemaining)
        state.pipelineCaptureActive.store(false, std::memory_order_release);
    state.lifetime.Retire(
        [job]
        {
            if (job->Write())
                LOG_INFO("NR pipeline capture saved: {}", job->directory.string());
            else
                LOG_WARN("NR pipeline capture discarded or write failed: {}", job->directory.string());
            delete job;
            --nrCaptureOutstanding;
        });
}

void DlssNr_Dx12::ResetFinishedCommands(ID3D12CommandList* cmd) { _state->FinishedPictureResetCommandList(cmd); }
void DlssNr_Dx12::SubmitFinishedCommands(ID3D12CommandQueue* queue, UINT count, ID3D12CommandList* const* lists)
{
    _state->FinishedPictureSubmitted(queue, count, lists);
}
bool DlssNr_Dx12::WaitFinished() { return _state->WaitForFinishedPicture(); }
void DlssNr_Dx12::ApplyFinished(ID3D12Resource* picture, ID3D12CommandQueue* queue, DXGI_COLOR_SPACE_TYPE space,
                                bool gameFrameHandoff)
{
    std::lock_guard lock(_state->mutex);
    if (!Config::Instance()->DlssNrFinishedPicture.value_or_default() ||
        !Config::Instance()->DlssNrEnabled.value_or_default())
        _state->late.Cancel();
    else if (picture && queue)
        _state->ApplyFinishedColor(picture, queue, space, gameFrameHandoff);
    _state->Publish();
}
void DlssNr_Dx12::ApplyFinishedDx11(IDXGISwapChain* swapchain)
{
    _state->ApplyToFinishedPictureDx11(swapchain);
    _state->Publish();
}
std::string DlssNr_Dx12::FinishedStatus() { return _state->FinishedPictureStatus(); }
std::string DlssNr_Dx12::DeferredStatus() { return _state->DeferredDlssStatus(); }
namespace DlssNr
{
void FinishedPictureResetCommandList(ID3D12CommandList* cmd)
{
    if (::State::Instance().isShuttingDown)
        return;
    if (nrOwnerCount.load(std::memory_order_acquire) == 0 || !IsNrCommandListTracked(cmd))
        return;
    std::lock_guard lock(nrOwnersMutex);
    NrNotificationScope notification;
    DlssNr::Detail::ScopedResetBatch batch(cmd);
    const auto owners = nrOwners;
    for (auto* owner : owners)
        owner->ResetFinishedCommands(cmd);
    UntrackNrCommandList(cmd, DlssNr::Detail::ActiveResetBatchIdentity());
}
void FinishedPictureSubmitted(ID3D12CommandQueue* queue, UINT count, ID3D12CommandList* const* lists)
{
    if (::State::Instance().isShuttingDown)
        return;
    if (nrOwnerCount.load(std::memory_order_acquire) == 0)
        return;
    if (!nrFirstSubmissionSeen.load(std::memory_order_acquire))
    {
        DlssNr::Detail::MarkSubmissionsSeen();
        nrFirstSubmissionSeen.store(true, std::memory_order_release);
    }
    bool anyTracked = false;
    for (UINT i = 0; i < count; ++i)
    {
        if (IsNrCommandListTracked(lists[i]))
        {
            anyTracked = true;
            break;
        }
    }
    if (!anyTracked)
        return;
    std::lock_guard lock(nrOwnersMutex);
    NrNotificationScope notification;
    DlssNr::Detail::ScopedSubmitBatch batch(queue, count, lists);
    const auto owners = nrOwners;
    for (auto* owner : owners)
        owner->SubmitFinishedCommands(queue, count, lists);
}
bool WaitForFinishedPicture()
{
    if (::State::Instance().isShuttingDown)
        return false;
    std::lock_guard lock(nrOwnersMutex);
    NrNotificationScope notification;
    bool ready = true;
    const auto owners = nrOwners;
    for (auto* owner : owners)
        ready = owner->WaitFinished() && ready;
    return ready;
}
static DXGI_COLOR_SPACE_TYPE ReadFinishedSpace(IDXGISwapChain* swapchain, ID3D12Resource* picture)
{
    auto space = picture->GetDesc().Format == DXGI_FORMAT_R16G16B16A16_FLOAT ? DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
                                                                             : DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
    UINT size = sizeof(space);
    swapchain->GetPrivateData(FinishedColorSpaceKey, &size, &space);
    return space;
}
void ApplyToFinishedPicture(IDXGISwapChain* swapchain, ID3D12CommandQueue* queue)
{
    if (::State::Instance().isShuttingDown)
        return;
    Microsoft::WRL::ComPtr<IDXGISwapChain3> chain;
    Microsoft::WRL::ComPtr<ID3D12Resource> picture;
    auto space = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
    const auto& config = *Config::Instance();
    // Swapchain calls must precede NR locks: FG Present can submit commands while holding its own lock.
    if (swapchain && queue && config.DlssNrEnabled.value_or_default() &&
        config.DlssNrFinishedPicture.value_or_default())
    {
        if (StreamlinePicture::RenderQueue(swapchain) || FAILED(swapchain->QueryInterface(IID_PPV_ARGS(&chain))) ||
            FAILED(chain->GetBuffer(chain->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&picture))))
            return;
        space = ReadFinishedSpace(swapchain, picture.Get());
    }
    std::lock_guard lock(nrOwnersMutex);
    if (activeNrOwner)
        activeNrOwner->ApplyFinished(picture.Get(), queue, space);
}
void ApplyToStreamlinePicture(IDXGISwapChain* swapchain, ID3D12Resource* picture, ID3D12CommandQueue* queue)
{
    if (::State::Instance().isShuttingDown)
        return;
    if (!swapchain || !picture || !queue)
        return;
    const auto space = ReadFinishedSpace(swapchain, picture);
    std::lock_guard lock(nrOwnersMutex);
    if (activeNrOwner)
        activeNrOwner->ApplyFinished(picture, queue, space, true);
}
void ApplyToFinishedPictureDx11(IDXGISwapChain* swapchain)
{
    if (::State::Instance().isShuttingDown)
        return;
    std::lock_guard lock(nrOwnersMutex);
    if (activeNrOwner)
        activeNrOwner->ApplyFinishedDx11(swapchain);
}
void FinishedPictureColorSpace(IDXGISwapChain* swapchain, DXGI_COLOR_SPACE_TYPE colorSpace)
{
    if (swapchain)
        swapchain->SetPrivateData(FinishedColorSpaceKey, sizeof(colorSpace), &colorSpace);
}
std::string FinishedPictureStatus()
{
    std::lock_guard lock(nrOwnersMutex);
    return activeNrOwner ? activeNrOwner->FinishedStatus() : "Waiting for a finished picture.";
}
std::string DeferredDlssStatus()
{
    std::lock_guard lock(nrOwnersMutex);
    return activeNrOwner ? activeNrOwner->DeferredStatus() : "not started";
}
std::string DenoiseFirstStatus()
{
    std::lock_guard lock(nrOwnersMutex);
    return activeNrOwner ? activeNrOwner->DenoiseStatus() : "not started";
}
bool Shutdown()
{
    if (::State::Instance().isShuttingDown)
        return false;
    const auto deadline = GetTickCount64() + 1000;
    do
    {
        {
            std::lock_guard lock(nrOwnersMutex);
            // Callbacks may retire a child codec. Defer owner destruction until traversal ends.
            {
                NrNotificationScope notification;
                for (auto& owner : RetiredNrOwners())
                    owner->FinishSubmitted();
            }
            if (nrOwners.empty())
                return true;
        }
        // Submission/reset hooks must be able to make progress while we drain.
        Sleep(1);
    } while (GetTickCount64() < deadline);
    LOG_WARN("NR shutdown deferred: owners or GPU recordings remain; keeping the NGX runtime alive");
    return false;
}
} // namespace DlssNr
