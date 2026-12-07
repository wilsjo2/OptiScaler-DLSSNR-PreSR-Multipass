#pragma once
#include "Gpu.h"
#include "FrameGenerationFocus.h"
#include <sl.h>
#include <sl_dlss_g.h>
#include <sl_reflex.h>
#include <sl_pcl.h>
#include <xefg_swapchain.h>
#include <xefg_swapchain_d3d12.h>
#include <xell.h>
#include <xell_d3d12.h>
namespace nr {
// Streamline / XeFG only wrap this application's own interfaces. Never loads into a captured process.
class FrameGeneration {
public:
    static constexpr unsigned BackendDlssG = 0;
    static constexpr unsigned BackendXeFg = 1;
    explicit FrameGeneration(Gpu& gpu, const std::filesystem::path& directory = {},
        const std::filesystem::path& nrRuntime = {}, unsigned backend = BackendDlssG);
    ~FrameGeneration();
    FrameGeneration(const FrameGeneration&) = delete;
    void CreateSwapchain(HWND window, DXGI_SWAP_CHAIN_DESC1 desc, IDXGISwapChain3** swapchain);
    void Configure(UINT width, UINT height, DXGI_FORMAT format, unsigned multiplier, bool active = true);
    void Disable();
    void Quiesce(IDXGISwapChain3* swapchain);
    void BeginFrame(float targetFps = 0);
    void Tag(ID3D12Resource* colour, ID3D12Resource* depth, ID3D12Resource* motion, bool reset);
    void BeforePresent();
    void AfterPresent();
    uint64_t PresentedFrames() const { return presented; }
    uint64_t InterpolatedFrames() const { return interpolated; }
    unsigned MaximumMultiplier() const { return maximum; }
    bool Enabled() const { return enabled; }
    unsigned Backend() const { return backend; }
    const char* BackendName() const { return backend == BackendXeFg ? "Intel XeFG" : "DLSS FG"; }
private:
    void InitDlssG(const std::filesystem::path& directory, const std::filesystem::path& nrRuntime);
    void InitXeFg(const std::filesystem::path& directory);
    Gpu& gpu;
    unsigned backend = BackendDlssG;
    // Streamline DLSS-G state
    HMODULE module = nullptr;
    std::unique_ptr<FrameGenerationFocus> focus;
    HWND outputWindow = nullptr;
    ComPtr<ID3D12Device> proxyDevice;
    ComPtr<IDXGIFactory4> proxyFactory;
    bool initialized = false, enabled = false, optionsDirty = false;
    unsigned maximum = 1, width = 0, height = 0;
    uint32_t frameIndex = 0;
    uint64_t presented = 0;
    uint64_t interpolated = 0;
    sl::ViewportHandle viewport{0};
    sl::FrameToken* token = nullptr;
    sl::DLSSGOptions options{};
    PFun_slShutdown* shutdown = nullptr;
    PFun_slUpgradeInterface* upgrade = nullptr;
    PFun_slGetNewFrameToken* newToken = nullptr;
    PFun_slSetConstants* setConstants = nullptr;
    PFun_slSetTagForFrame* setTags = nullptr;
    PFun_slDLSSGSetOptions* setOptions = nullptr;
    PFun_slDLSSGGetState* getState = nullptr;
    PFun_slReflexSetOptions* reflexOptions = nullptr;
    PFun_slReflexSleep* sleep = nullptr;
    PFun_slPCLSetMarker* marker = nullptr;
    // Intel XeFG + XeLL state
    HMODULE xellModule = nullptr;
    HMODULE xefgModule = nullptr;
    xell_context_handle_t xellContext = nullptr;
    xefg_swapchain_handle_t xefgContext = nullptr;
    bool xefgSwapChainReady = false;
    bool xefgNeedReset = true;
    uint32_t xefgTargetInterpolated = 1;
    uint32_t xefgAppliedInterpolated = 1;
    decltype(&xellDestroyContext) xellDestroy = nullptr;
    decltype(&xellSetSleepMode) xellSetSleep = nullptr;
    decltype(&xellSleep) xellSleepFn = nullptr;
    decltype(&xellAddMarkerData) xellAddMarker = nullptr;
    decltype(&xellSetLoggingCallback) xellSetLog = nullptr;
    decltype(&xellGetVersion) xellGetVer = nullptr;
    decltype(&xefgSwapChainGetVersion) xefgGetVer = nullptr;
    decltype(&xefgSwapChainGetProperties) xefgGetProps = nullptr;
    decltype(&xefgSwapChainSetLoggingCallback) xefgSetLog = nullptr;
    decltype(&xefgSwapChainSetLatencyReduction) xefgSetLatency = nullptr;
    decltype(&xefgSwapChainSetEnabled) xefgSetEnabled = nullptr;
    decltype(&xefgSwapChainSetNumInterpolatedFrames) xefgSetNumInterp = nullptr;
    decltype(&xefgSwapChainSetPresentId) xefgSetPresentId = nullptr;
    decltype(&xefgSwapChainTagFrameConstants) xefgTagConstants = nullptr;
    decltype(&xefgSwapChainGetLastPresentStatus) xefgGetStatus = nullptr;
    decltype(&xefgSwapChainDestroy) xefgDestroy = nullptr;
    decltype(&xefgSwapChainSetUiCompositionState) xefgSetUiState = nullptr;
    decltype(&xefgSwapChainD3D12InitFromSwapChainDesc) xefgInitFromDesc = nullptr;
    decltype(&xefgSwapChainD3D12GetSwapChainPtr) xefgGetSwapChainPtr = nullptr;
    decltype(&xefgSwapChainD3D12TagFrameResource) xefgTagResource = nullptr;
    static void CheckSl(sl::Result result, const char* operation);
    static void CheckXeFg(xefg_swapchain_result_t result, const char* operation);
    static void CheckXeLl(xell_result_t result, const char* operation);
};
}
