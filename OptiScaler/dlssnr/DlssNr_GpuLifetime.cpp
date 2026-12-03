#include "pch.h"
#include "DlssNr_GpuLifetime.h"
#include <Util.h>
#include <algorithm>
#include <vector>
#include <map>
#include <wrl/client.h>
#include <atomic>
#include <mutex>
#include <objbase.h>

namespace DlssNr
{
namespace
{
template <typename T> T* Identity(T* object)
{
    T* real = nullptr;
    return object && Util::CheckForRealObject(__FUNCTION__, object, (IUnknown**) &real) ? real : object;
}
// A submission notification has reached some tracker: the ExecuteCommandLists hook is live, so a recording that
// closes without one was really thrown away.
std::atomic_bool submissionsSeen { false };
struct SharedTimeline
{
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
    Microsoft::WRL::ComPtr<ID3D12Fence> fence;
    UINT64 value = 0;
    bool failed = false;
};

struct ActiveSubmitBatch
{
    ID3D12CommandQueue* rawQueue = nullptr;
    ID3D12CommandQueue* realQueue = nullptr;
    ID3D12CommandList* const* rawLists = nullptr;
    UINT count = 0;
    ID3D12CommandList* stackLists[32] {};
    std::vector<ID3D12CommandList*> heapLists;
    ID3D12CommandList* const* realLists = nullptr;
    std::shared_ptr<SharedTimeline> timeline;
    UINT64 signalValue = 0;
    bool hasSignal = false;
    bool signalled = false;
    ActiveSubmitBatch* previous = nullptr;
};

thread_local ActiveSubmitBatch* tActiveSubmitBatch = nullptr;

struct ActiveResetBatch
{
    ID3D12CommandList* rawCmd = nullptr;
    ID3D12CommandList* realCmd = nullptr;
    ActiveResetBatch* previous = nullptr;
};

thread_local ActiveResetBatch* tActiveResetBatch = nullptr;
} // namespace

namespace Detail
{
void* BeginSubmitBatch(ID3D12CommandQueue* queue, UINT count, ID3D12CommandList* const* lists)
{
    auto* batch = new ActiveSubmitBatch();
    batch->rawQueue = queue;
    batch->realQueue = Identity(queue);
    batch->rawLists = lists;
    batch->count = count;
    if (count <= _countof(batch->stackLists))
    {
        for (UINT i = 0; i < count; ++i)
            batch->stackLists[i] = Identity(lists[i]);
        batch->realLists = batch->stackLists;
    }
    else
    {
        batch->heapLists.resize(count);
        for (UINT i = 0; i < count; ++i)
            batch->heapLists[i] = Identity(lists[i]);
        batch->realLists = batch->heapLists.data();
    }
    batch->previous = tActiveSubmitBatch;
    tActiveSubmitBatch = batch;
    return batch;
}

void EndSubmitBatch(void* token)
{
    auto* batch = static_cast<ActiveSubmitBatch*>(token);
    if (!batch)
        return;
    tActiveSubmitBatch = batch->previous;
    delete batch;
}

bool ActiveSubmitBatchInfo(ID3D12CommandQueue*& realQueue, ID3D12CommandList* const*& realLists, UINT& count)
{
    if (!tActiveSubmitBatch)
        return false;
    realQueue = tActiveSubmitBatch->realQueue;
    realLists = tActiveSubmitBatch->realLists;
    count = tActiveSubmitBatch->count;
    return true;
}

bool ActiveSubmitBatchSignal(ID3D12Fence*& fence, UINT64& value)
{
    if (!tActiveSubmitBatch || !tActiveSubmitBatch->hasSignal || !tActiveSubmitBatch->signalled ||
        !tActiveSubmitBatch->timeline || !tActiveSubmitBatch->timeline->fence)
        return false;
    fence = tActiveSubmitBatch->timeline->fence.Get();
    value = tActiveSubmitBatch->signalValue;
    return true;
}

void* BeginResetBatch(ID3D12CommandList* cmd)
{
    auto* batch = new ActiveResetBatch();
    batch->rawCmd = cmd;
    batch->realCmd = Identity(cmd);
    batch->previous = tActiveResetBatch;
    tActiveResetBatch = batch;
    return batch;
}

void EndResetBatch(void* token)
{
    auto* batch = static_cast<ActiveResetBatch*>(token);
    if (!batch)
        return;
    tActiveResetBatch = batch->previous;
    delete batch;
}

ID3D12CommandList* ActiveResetBatchIdentity() { return tActiveResetBatch ? tActiveResetBatch->realCmd : nullptr; }

void MarkSubmissionsSeen() { submissionsSeen.store(true, std::memory_order_relaxed); }
} // namespace Detail

struct GpuLifetime::Impl
{
    // Reset notifications may arrive on a different engine thread from Record/Retire.
    // Recursive because collection/destruction can re-enter the tracker on this thread.
    std::recursive_mutex mutex;
    using Timeline = SharedTimeline;
    struct Recording
    {
        ID3D12CommandList* commands = nullptr; // identity only, never dereferenced
        std::atomic_bool open { true };
        bool signalFailed = false;
        // Only the latest value on each queue is needed, including when the list is replayed.
        std::map<std::shared_ptr<Timeline>, UINT64> completions;
        bool Complete() const { return !open && Finished(); }
        bool Finished() const
        {
            return !signalFailed && std::all_of(completions.begin(), completions.end(),
                                                [](const auto& c)
                                                {
                                                    const auto& [timeline, value] = c;
                                                    const auto completed = timeline->fence->GetCompletedValue();
                                                    return completed != UINT64_MAX && completed >= value;
                                                });
        }
    };
    // Command lists can be released instead of Reset. A private IUnknown notification
    // closes that recording without retaining/dereferencing the command list itself.
    struct RecordingWatch final : IUnknown
    {
        std::atomic<ULONG> references { 1 };
        std::weak_ptr<Recording> recording;
        explicit RecordingWatch(const std::shared_ptr<Recording>& use) : recording(use) {}
        HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override
        {
            if (!out)
                return E_POINTER;
            *out = nullptr;
            if (iid != __uuidof(IUnknown))
                return E_NOINTERFACE;
            *out = static_cast<IUnknown*>(this);
            AddRef();
            return S_OK;
        }
        ULONG STDMETHODCALLTYPE AddRef() override { return ++references; }
        ULONG STDMETHODCALLTYPE Release() override
        {
            const auto remaining = --references;
            if (!remaining)
            {
                if (auto use = recording.lock())
                    use->open = false;
                delete this;
            }
            return remaining;
        }
    };
    GUID watchKey {};
    bool watchKeyValid = SUCCEEDED(CoCreateGuid(&watchKey));
    using Uses = std::vector<std::shared_ptr<Recording>>;
    struct Retired
    {
        Uses uses;
        std::function<void()> destroy;
    };
    Uses recordings;
    Uses currentGeneration;
    std::vector<Retired> retired;
    std::vector<std::shared_ptr<Timeline>> timelines;
    std::atomic<uint32_t> recordingCount { 0 };
    std::atomic<uint32_t> retiredCount { 0 };
    std::atomic<bool> collectingAtomic { false };
    bool collecting = false;
    void SyncCounts()
    {
        recordingCount.store(static_cast<uint32_t>(recordings.size()), std::memory_order_release);
        retiredCount.store(static_cast<uint32_t>(retired.size()), std::memory_order_release);
    }
    static bool Complete(const Uses& uses)
    {
        return std::all_of(uses.begin(), uses.end(), [](const auto& use) { return use->Complete(); });
    }
    std::shared_ptr<Timeline> QueueTimeline(ID3D12CommandQueue* queue)
    {
        if (!queue)
            return {};
        for (const auto& timeline : timelines)
            if (timeline->queue.Get() == queue)
                return timeline;
        auto timeline = std::make_shared<Timeline>();
        timeline->queue = queue; // keep queue identity stable for the lifetime of its fence
        Microsoft::WRL::ComPtr<ID3D12Device> device;
        if (FAILED(queue->GetDevice(IID_PPV_ARGS(&device))) ||
            FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&timeline->fence))))
            timeline->failed = true;
        timelines.push_back(timeline);
        return timeline;
    }
};

GpuLifetime::GpuLifetime() : impl(std::make_unique<Impl>()) {}
GpuLifetime::~GpuLifetime()
{
    Collect();
    // Keep unresolved callbacks and their captures, including runtime/queue ownership.
    // Destroying a callback without running it can still release objects the GPU needs.
    if (!impl->recordings.empty())
        impl.release();
}
void GpuLifetime::Record(ID3D12GraphicsCommandList* commands)
{
    std::lock_guard lock(impl->mutex);
    if (!commands)
        return;
    commands = Identity(commands);
    Collect();
    for (const auto& use : impl->recordings)
        if (use->open && use->commands == commands)
        {
            if (std::find(impl->currentGeneration.begin(), impl->currentGeneration.end(), use) ==
                impl->currentGeneration.end())
                impl->currentGeneration.push_back(use);
            return;
        }
    auto use = std::make_shared<Impl::Recording>();
    use->commands = commands;
    if (impl->watchKeyValid)
    {
        auto* watch = new Impl::RecordingWatch(use);
        if (FAILED(commands->SetPrivateDataInterface(impl->watchKey, watch)))
            watch->recording.reset(); // Failure must not pretend the recording was discarded.
        watch->Release();
    }
    impl->currentGeneration.push_back(use);
    impl->recordings.push_back(std::move(use));
    impl->SyncCounts();
}
std::function<GpuLifetime::Recorded()> GpuLifetime::RecordingProbe(ID3D12GraphicsCommandList* commands)
{
    std::lock_guard lock(impl->mutex);
    commands = Identity(commands);
    for (const auto& use : impl->recordings)
        if (use->open && use->commands == commands)
            return [this, use]
            {
                std::lock_guard lock(impl->mutex);
                if (!use->completions.empty())
                    return use->Finished() ? Recorded::Finished : Recorded::Submitted;
                if (use->signalFailed)
                    return Recorded::Submitted; // executed; the queue could not be signalled (device lost)
                if (!submissionsSeen)
                    return Recorded::Untracked;
                return use->open ? Recorded::Open : Recorded::Discarded;
            };
    return [] { return Recorded::Untracked; };
}
void GpuLifetime::Submitted(ID3D12CommandQueue* queue, UINT count, ID3D12CommandList* const* lists)
{
    submissionsSeen.store(true, std::memory_order_relaxed);
    if (impl->recordingCount.load(std::memory_order_acquire) == 0)
        return;
    std::lock_guard lock(impl->mutex);
    if (impl->recordings.empty())
        return;
    auto* batch = tActiveSubmitBatch && tActiveSubmitBatch->rawQueue == queue &&
                          tActiveSubmitBatch->rawLists == lists && tActiveSubmitBatch->count == count
                      ? tActiveSubmitBatch
                      : nullptr;
    std::vector<Impl::Recording*> matched;
    for (UINT i = 0; i < count; ++i)
    {
        const auto* commands = batch ? batch->realLists[i] : Identity(lists[i]);
        for (const auto& use : impl->recordings)
            if (use->open && use->commands == commands &&
                std::find(matched.begin(), matched.end(), use.get()) == matched.end())
                matched.push_back(use.get());
    }
    if (!matched.empty())
    {
        std::shared_ptr<Impl::Timeline> timeline;
        UINT64 signalValue = 0;
        bool signalled = false;
        if (batch && batch->hasSignal)
        {
            timeline = batch->timeline;
            signalValue = batch->signalValue;
            signalled = batch->signalled;
        }
        else
        {
            timeline = impl->QueueTimeline(batch ? batch->realQueue : Identity(queue));
            // One signal covers every matched list in this actual ExecuteCommandLists notification.
            signalled = timeline && !timeline->failed && timeline->value != UINT64_MAX - 1 &&
                        SUCCEEDED(timeline->queue->Signal(timeline->fence.Get(), ++timeline->value));
            if (timeline && !signalled)
                timeline->failed = true;
            signalValue = timeline ? timeline->value : 0;
            if (batch)
            {
                batch->timeline = timeline;
                batch->signalValue = signalValue;
                batch->signalled = signalled;
                batch->hasSignal = true;
            }
        }
        for (auto* use : matched)
        {
            if (!signalled)
            {
                use->signalFailed = true;
                continue;
            }
            use->completions[timeline] = signalValue;
        }
    }
    Collect();
}
void GpuLifetime::ResetRecording(ID3D12CommandList* commands)
{
    if (impl->recordingCount.load(std::memory_order_acquire) == 0)
        return;
    std::lock_guard lock(impl->mutex);
    if (impl->recordings.empty())
        return;
    const auto* realCmd = tActiveResetBatch && (tActiveResetBatch->rawCmd == commands ||
                                                tActiveResetBatch->realCmd == commands)
                              ? tActiveResetBatch->realCmd
                              : Identity(commands);
    bool closed = false;
    for (auto& use : impl->recordings)
        if (use->commands == realCmd)
        {
            use->open = false;
            closed = true;
        }
    if (closed || !impl->retired.empty())
        Collect();
}
void GpuLifetime::Retire(std::function<void()> destroy)
{
    std::lock_guard lock(impl->mutex);
    impl->retired.push_back({ impl->currentGeneration, std::move(destroy) });
    impl->SyncCounts();
    Collect();
}
void GpuLifetime::BeginGeneration()
{
    std::lock_guard lock(impl->mutex);
    impl->currentGeneration.clear();
    Collect();
}
void GpuLifetime::Collect()
{
    if (impl->recordingCount.load(std::memory_order_acquire) == 0 &&
        impl->retiredCount.load(std::memory_order_acquire) == 0)
        return;
    std::lock_guard lock(impl->mutex);
    if (impl->collecting)
        return;
    struct CollectionScope
    {
        bool& active;
        std::atomic<bool>& atomicActive;
        CollectionScope(bool& value, std::atomic<bool>& atomicValue) : active(value), atomicActive(atomicValue)
        {
            active = true;
            atomicActive.store(true, std::memory_order_release);
        }
        ~CollectionScope()
        {
            active = false;
            atomicActive.store(false, std::memory_order_release);
        }
    } scope(impl->collecting, impl->collectingAtomic);
    for (;;)
    {
        std::vector<std::function<void()>> ready;
        std::erase_if(impl->retired,
                      [&](auto& item)
                      {
                          if (!Impl::Complete(item.uses))
                              return false;
                          ready.push_back(std::move(item.destroy));
                          return true;
                      });
        std::erase_if(impl->recordings, [](const auto& use) { return use->Complete(); });
        std::erase_if(impl->currentGeneration, [](const auto& use) { return use->Complete(); });
        impl->SyncCounts();
        if (ready.empty())
            break;
        // NGX destruction can re-enter queue/reset hooks and Retire. No callback may
        // run while a retired/recording vector is being compacted or iterated.
        for (auto& destroy : ready)
            destroy();
    }
}
bool GpuLifetime::Idle()
{
    if (impl->recordingCount.load(std::memory_order_acquire) == 0 &&
        impl->retiredCount.load(std::memory_order_acquire) == 0 &&
        !impl->collectingAtomic.load(std::memory_order_acquire))
        return true;
    std::lock_guard lock(impl->mutex);
    Collect();
    return !impl->collecting && impl->recordings.empty();
}
void GpuLifetime::FinishSubmitted()
{
    if (impl->recordingCount.load(std::memory_order_acquire) == 0)
        return;
    std::lock_guard lock(impl->mutex);
    for (auto& use : impl->recordings)
        if (!use->completions.empty() && use->Finished())
            use->open = false;
    Collect();
}
} // namespace DlssNr
