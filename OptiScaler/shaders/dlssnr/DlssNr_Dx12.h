#pragma once

// The composition pass for Neural Rendering.
//
// Neural Rendering is two things, and only one of them is a shader. The model is an NGX feature --
// created and evaluated, not dispatched -- and that stays where it is. This is the other half: the
// pass that builds the tone-mapped proxy the model is shown, and then transfers the model's answer
// back onto the real frame.
//
// It is an ordinary compute shader with a constant struct, so it belongs here alongside RCAS and
// Output Scaling rather than owning a bespoke root signature and descriptor ring of its own.
//
// One shader, three modes, because all three read and write the same set of resources and differ
// only in what they compute:
//
//   Encode   the frame -> a tone-mapped proxy, plus an untouched copy to transfer against later
//   Down     the proxy -> a smaller proxy, when the model is asked to work below full resolution
//   Resolve  proxy + model answer + untouched copy -> the frame, edited

#include "DlssNr_Common.h"
#include "DlssNr_Spatial.h"
#include <dlssnr/DlssNrFeature_Dx12.h>
#include <memory>

#include <d3d12.h>
#include <d3dx/d3dx12.h>
#include <shaders/Shader_Dx12.h>
#include <shaders/Shader_Dx12Utils.h>

// A maximal spatial frame uses 12 codec dispatches: meter 2, encode 1, pack 2, clamps 2,
// halo filter 1, unpack 1, private enlargement 2 and resolve 1. Twelve queued frames need 144 slots.
#define DLSSNR_NUM_OF_HEAPS 144

class Config;

class DlssNr_Dx12 : public Shader_Dx12, public DlssNr_Common
{
  private:
    struct State;
    std::unique_ptr<State> _state;

    // Single shader-visible ring heap (DLSSNR_NUM_OF_HEAPS * kDescriptorsPerSlot descriptors)
    // and one persistently-mapped upload CB ring so consecutive dispatches never switch heaps
    // or Map/Unmap/CreateConstantBufferView per dispatch.
    static constexpr uint32_t kSrvCount = 5;
    static constexpr uint32_t kUavCount = 2;
    static constexpr uint32_t kDescriptorsPerSlot = kSrvCount + kUavCount + 1;
    static constexpr uint32_t kCbStride =
        (sizeof(DlssNrConstants) + D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1) &
        ~(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1);

    ID3D12DescriptorHeap* _ringHeap = nullptr;
    uint32_t _descriptorSize = 0;
    D3D12_CPU_DESCRIPTOR_HANDLE _ringCpuStart {};
    D3D12_GPU_DESCRIPTOR_HANDLE _ringGpuStart {};

    ID3D12Resource* _cbRing = nullptr;
    uint8_t* _cbRingMapped = nullptr;
    D3D12_GPU_VIRTUAL_ADDRESS _cbRingGpuAddr = 0;

    uint32_t _heapIndex = 0;

    uint32_t _numThreadsX = 8;
    uint32_t _numThreadsY = 8;

    // ResidualAcrossRR v2: a second compute PSO built from dlssnr_residual.hlsl's own blob,
    // reusing this class's root signature and descriptor table. Kept separate so the main
    // dlssnr.hlsl blob is never regenerated (a current dxc produces materially different DXIL
    // from the committed one). Null on backends/builds where the residual shader is absent.
    ID3D12PipelineState* _residualPipelineState = nullptr;
    ID3D12PipelineState* _finishedColorPipelineState = nullptr;
    ID3D12PipelineState* _spatialPipelineState = nullptr;
    ID3D12PipelineState* _spatialGuidesPipelineState = nullptr;
    // Denoise-first step 2: resample NR's edit by the jitter and put it onto the raw render.
    ID3D12PipelineState* _denoiseFirstPipelineState = nullptr;
    ID3D12PipelineState* _rawResidualPipelineState = nullptr;
    ID3D12PipelineState* _reapplyPipelineState = nullptr; // dlssnr_reapply.hlsl, DlssNrMode_Reapply

    bool DispatchConfigured(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* colour, ID3D12Resource* depth,
                            ID3D12Resource* motion, ID3D12Resource* output, const DlssNrFrameInfo& frame,
                            ID3D12CommandQueue* queue, const Config* profile);

    // Caller holds the owner and state locks. All NR compute shaders share this descriptor layout.
    bool DispatchCompute(ID3D12GraphicsCommandList* cmd, const DlssNrConstants& constants,
                         ID3D12PipelineState* pipeline, ID3D12Resource* source, ID3D12Resource* model,
                         ID3D12Resource* original, ID3D12Resource* motion, ID3D12Resource* previousEdit,
                         ID3D12Resource* target, ID3D12Resource* keep, uint32_t* immutableSlot);

  public:
    DlssNr_Dx12(std::string InName, ID3D12Device* InDevice);
    ~DlssNr_Dx12();
    static void Retire(std::unique_ptr<DlssNr_Dx12> owner);
    bool ReadyToDestroy();
    void FinishSubmitted();

    // The pass. Resources in, and nothing read from anywhere the caller cannot see.
    //
    // This is the whole filter: it brings the model up if it is not already, builds the feature and
    // rebuilds it when the tuning or the resolution changes, evaluates it, and runs the compute passes
    // that show it the frame and bring its answer back. One call, like any other shader here.
    //
    // Sizes come from the resources. Everything the pass cannot work out for itself is in
    // DlssNrFrameInfo; everything the user chose stays in Config. colour and output may be the same
    // resource. timingQueue is the queue this list will be executed on, when the caller knows it.
    bool Dispatch(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* colour, ID3D12Resource* depth,
                  ID3D12Resource* motion, ID3D12Resource* output, const DlssNrFrameInfo& frame,
                  ID3D12CommandQueue* timingQueue = nullptr);

    bool CreateBufferResource(ID3D12Device* device, ID3D12Resource* source, D3D12_RESOURCE_STATES state);
    void SetBufferState(ID3D12GraphicsCommandList* cmdList, D3D12_RESOURCE_STATES state);
    ID3D12Resource* Buffer();
    bool CanRender() const;
    // Stages: 0 arms and records the raw colour, 1 what the upscaler receives, 2 the upscaler output,
    // 3 the output after a post-upscale NR pass. Stage 2 closes the frame unless `last` is false.
    void DiagnosePipeline(unsigned stage, ID3D12GraphicsCommandList* cmd, NVSDK_NGX_Parameter* params,
                          ID3D12Resource* color, uint32_t flags, bool rr, bool success = true, bool last = true);
    void BeginInputHold(ID3D12GraphicsCommandList* cmdList, NVSDK_NGX_Parameter* params,
                        const D3D12_RESOURCE_STATES* inputStates);
    void EndInputHold(NVSDK_NGX_Parameter* params);
    bool ProcessSeam(ID3D12GraphicsCommandList* cmdList, NVSDK_NGX_Parameter* params, bool beforeUpscale,
                     ID3D12CommandQueue* queue, bool rayReconstruction, unsigned long long submissionEpoch,
                     bool interop = false, uint32_t featureFlags = 0);
    void ResetFinishedCommands(ID3D12CommandList* cmd);
    void SubmitFinishedCommands(ID3D12CommandQueue* queue, UINT count, ID3D12CommandList* const* lists);
    bool WaitFinished();
    void ApplyFinished(ID3D12Resource* picture, ID3D12CommandQueue* queue, DXGI_COLOR_SPACE_TYPE space,
                       bool gameFrameHandoff = false);
    void ApplyFinishedDx11(IDXGISwapChain* swapchain);
    std::string FinishedStatus();
    std::string DeferredStatus();

    // Denoise first: the game's upscaler at 1:1 on the raw render, NR on that clean image, then one
    // of three second steps. Before() runs at the pre-upscale seam and says what the game's upscale
    // should consume; After() runs once the game's upscale has written its output.
    struct DenoiseFirstHandoff
    {
        ID3D12Resource* color = nullptr; // colour the game's upscale should read instead of Color; null = unchanged
        bool zeroJitter = false;         // that colour is un-jittered, so the upscale must be told jitter 0
        bool replaceOutput = false;      // After() overwrites the upscaler output with a private upscale
    };
    DenoiseFirstHandoff DenoiseFirstBefore(ID3D12GraphicsCommandList* cmd, NVSDK_NGX_Parameter* params,
                                           uint32_t featureFlags, ID3D12CommandQueue* queue, bool rayReconstruction,
                                           unsigned long long submissionEpoch);
    void DenoiseFirstAfter(ID3D12GraphicsCommandList* cmd, NVSDK_NGX_Parameter* params, ID3D12Resource* output,
                           bool upscaled);
    std::string DenoiseStatus();

    // One pass of dlssnr_denoise_first.hlsl: raw render + (NR output, clean image) -> composite.
    bool DispatchDenoiseFirstPass(ID3D12GraphicsCommandList* cmd, const DlssNrConstants& constants, ID3D12Resource* raw,
                                  ID3D12Resource* model, ID3D12Resource* clean, ID3D12Resource* target);

    // Records one pass. Resources that a given mode does not read may be null; a stand-in is bound in
    // their place so every descriptor in the table is valid.
    // One compute pass. The public entry below drives three of these plus the model.
    bool DispatchPass(ID3D12GraphicsCommandList* InCmdList, const DlssNrConstants& InConstants,
                      ID3D12Resource* InSource, ID3D12Resource* InModel, ID3D12Resource* InOriginal,
                      ID3D12Resource* InMotion,
                      // Vestigial. Fed to the slot the removed edit accumulator read its history from;
                      // nothing reads it now and every caller passes nullptr. Kept only so the binding
                      // table keeps its shape -- not evidence that temporal accumulation exists.
                      ID3D12Resource* InPrevEdit, ID3D12Resource* OutTarget, ID3D12Resource* OutKeep,
                      // Initialize to UINT32_MAX. Reuse only with identical bindings/constants in one chain.
                      uint32_t* immutableSlot = nullptr);

    // One compute pass of the ResidualAcrossRR v2 shader (dlssnr_residual.hlsl). Same descriptor
    // table shape as DispatchPass; binds _residualPipelineState instead of _pipelineState. t4/u1
    // are bound with a stand-in for parity. Returns false (no-op) if the residual PSO is absent.
    bool DispatchResidualPass(ID3D12GraphicsCommandList* InCmdList, const DlssNrConstants& InConstants,
                              ID3D12Resource* InSource, ID3D12Resource* InModel, ID3D12Resource* InOriginal,
                              ID3D12Resource* InMotion, ID3D12Resource* OutTarget, bool finishedColor = false);

    bool SpatialReady();
    bool DispatchSpatial(ID3D12GraphicsCommandList* cmd, const DlssNr::Spatial::Constants& constants,
                         ID3D12Resource* source, ID3D12Resource* depthOrAnswer, ID3D12Resource* motion,
                         ID3D12Resource* target, ID3D12Resource* secondary = nullptr);
};
