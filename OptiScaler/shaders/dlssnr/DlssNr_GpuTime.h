#pragma once

// NR calls are serialized by g_nrMutex, including submission/reset notifications.
// Associate every query pair with its actual submitting queue and GPU completion.
class DlssNrGpuTime
{
    using Resource = Microsoft::WRL::ComPtr<ID3D12Resource>;
    struct Sample
    {
        Microsoft::WRL::ComPtr<ID3D12Fence> fence;
        Microsoft::WRL::ComPtr<ID3D12Fence> waitFence;
        ID3D12CommandList* commands = nullptr; // identity only
        UINT64 value = 0, waitValue = 0, frequency = 0, sequence = 0;
        bool occupied = false, ended = false, submitted = false;
    };
    static constexpr unsigned Count = 8;
    Microsoft::WRL::ComPtr<ID3D12QueryHeap> queries;
    Resource readback;
    const UINT64* mapped = nullptr;
    ID3D12CommandQueue* cachedQueue = nullptr;
    UINT64 cachedFrequency = 0;
    std::array<Sample, Count> samples;
    int recording = -1;
    UINT64 sequence = 0, lastSequence = 0;
    std::optional<double> last;

    void Collect()
    {
        if (!mapped)
            return;
        for (unsigned i = 0; i < Count; ++i)
        {
            auto& s = samples[i];
            if (!s.occupied || !s.submitted)
                continue;
            auto* fence = s.waitFence ? s.waitFence.Get() : s.fence.Get();
            const auto completed = fence->GetCompletedValue();
            if (completed == UINT64_MAX || completed < s.waitValue)
                continue;
            const auto begin = mapped[i * 2], end = mapped[i * 2 + 1];
            if (s.sequence > lastSequence && s.frequency && begin && end >= begin)
            {
                last = double(end - begin) * 1000.0 / double(s.frequency);
                lastSequence = s.sequence;
            }
            s.waitFence.Reset();
            s.occupied = false;
        }
    }

  public:
    explicit DlssNrGpuTime(ID3D12Device* device)
    {
        D3D12_QUERY_HEAP_DESC queryDesc { D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count * 2, 0 };
        if (FAILED(device->CreateQueryHeap(&queryDesc, IID_PPV_ARGS(&queries))))
            return;
        const auto heap = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_READBACK);
        const auto desc = CD3DX12_RESOURCE_DESC::Buffer(Count * 2 * sizeof(UINT64));
        if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                                   nullptr, IID_PPV_ARGS(&readback))))
            return;
        void* ptr = nullptr;
        if (FAILED(readback->Map(0, nullptr, &ptr)))
        {
            readback.Reset();
            return;
        }
        mapped = static_cast<const UINT64*>(ptr);
        for (auto& s : samples)
            if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&s.fence))))
            {
                D3D12_RANGE written { 0, 0 };
                readback->Unmap(0, &written);
                mapped = nullptr;
                readback.Reset();
                return;
            }
    }

    ~DlssNrGpuTime()
    {
        if (readback && mapped)
        {
            D3D12_RANGE written { 0, 0 };
            readback->Unmap(0, &written);
            mapped = nullptr;
        }
    }

    void Start(ID3D12GraphicsCommandList* cmd)
    {
        recording = -1;
        if (!readback || !mapped)
            return;
        Collect();
        for (unsigned i = 0; i < Count; ++i)
        {
            auto& s = samples[i];
            if (s.occupied)
                continue;
            s.commands = cmd;
            ID3D12GraphicsCommandList* real = nullptr;
            if (Util::CheckForRealObject(__FUNCTION__, cmd, (IUnknown**) &real))
                s.commands = real;
            s.occupied = true;
            s.ended = s.submitted = false;
            s.sequence = ++sequence;
            ++s.value;
            recording = (int) i;
            cmd->EndQuery(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, i * 2);
            break;
        }
    }

    void End(ID3D12GraphicsCommandList* cmd)
    {
        if (recording < 0)
            return;
        const auto i = (unsigned) recording;
        cmd->EndQuery(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, i * 2 + 1);
        cmd->ResolveQueryData(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, i * 2, 2, readback.Get(),
                              i * 2 * sizeof(UINT64));
        samples[i].ended = true;
        recording = -1;
    }

    void Submitted(ID3D12CommandQueue* queue, UINT count, ID3D12CommandList* const* lists,
                   ID3D12Fence* sharedFence = nullptr, UINT64 sharedValue = 0)
    {
        for (auto& s : samples)
        {
            if (!s.occupied || !s.ended || s.submitted)
                continue;
            for (UINT i = 0; i < count; ++i)
                if (lists[i] == s.commands)
                {
                    if (queue != cachedQueue || cachedFrequency == 0)
                    {
                        UINT64 freq = 0;
                        if (SUCCEEDED(queue->GetTimestampFrequency(&freq)) && freq != 0)
                        {
                            cachedQueue = queue;
                            cachedFrequency = freq;
                        }
                        else
                        {
                            cachedQueue = nullptr;
                            cachedFrequency = 0;
                        }
                    }
                    s.frequency = cachedFrequency;
                    // Executed after the real ExecuteCommandLists: protects query readback AND reuse.
                    // A failed signal must quarantine an executed slot, not make it look discarded.
                    s.submitted = true;
                    if (sharedFence != nullptr)
                    {
                        s.waitFence = sharedFence;
                        s.waitValue = sharedValue;
                    }
                    else
                    {
                        s.waitFence = s.fence;
                        s.waitValue = s.value;
                        if (FAILED(queue->Signal(s.fence.Get(), s.value)))
                            s.frequency = 0;
                    }
                    break;
                }
        }
    }

    void ResetRecording(ID3D12CommandList* cmd)
    {
        for (auto& s : samples)
            if (s.occupied && !s.submitted && s.commands == cmd)
                s.occupied = false;
    }

    void ClearLast()
    {
        last.reset();
        lastSequence = sequence; // older, in-flight samples must not repopulate the display
    }

    std::optional<double> ReadGpuTime()
    {
        Collect();
        return last;
    }
};
