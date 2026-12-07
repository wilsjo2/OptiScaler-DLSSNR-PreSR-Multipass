#include "FrameGeneration.h"
#include "AdaMfgUnlock.h"
#include <DirectXMath.h>
namespace nr {
namespace {
template<class T> T Function(HMODULE module, const char* name, const char* label = "Streamline") {
    auto address = GetProcAddress(module, name);
    if (!address) throw std::runtime_error(std::format("{} export missing: {}", label, name));
    return reinterpret_cast<T>(address);
}
template<class T> T OptionalFunction(HMODULE module, const char* name) {
    return reinterpret_cast<T>(GetProcAddress(module, name));
}
void StreamlineLog(sl::LogType, const char* text) noexcept {
    try { if (text) Log(std::string("Streamline: ") + text); }
    catch (...) { /* Logging must not turn a vendor error into another exception. */ }
}
void XeFgLog(const char* text, xefg_swapchain_logging_level_t level, void* userData) noexcept {
    try {
        const bool verbose = userData != nullptr;
        if (!text || (!verbose && level < XEFG_SWAPCHAIN_LOGGING_LEVEL_WARNING)) return;
        Log(std::string("XeFG: ") + text);
    } catch (...) {}
}
void XeLlLog(const char* text, xell_logging_level_t level) noexcept {
    try {
        if (!text || level < XELL_LOGGING_LEVEL_WARNING) return;
        Log(std::string("XeLL: ") + text);
    } catch (...) {}
}
HMODULE LoadPinnedDll(const std::filesystem::path& path, const char* label) {
    const auto absolutePath = std::filesystem::absolute(path);
    HMODULE mod = LoadLibraryExW(absolutePath.c_str(), nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!mod) Check(HRESULT_FROM_WIN32(GetLastError()), label);
    HMODULE pinned = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
        reinterpret_cast<LPCWSTR>(mod), &pinned)) {
        const auto error = HRESULT_FROM_WIN32(GetLastError());
        FreeLibrary(mod);
        Check(error, label);
    }
    return mod;
}
std::filesystem::path ResolveXeFgFolder(const std::filesystem::path& directory) {
    if (!directory.empty()) return directory;
    const auto base = ExecutableDirectory();
    for (const auto& candidate : {base / L"runtime/xess", base / L"runtime", base}) {
        if (std::filesystem::is_regular_file(candidate / L"libxess_fg.dll") &&
            std::filesystem::is_regular_file(candidate / L"libxell.dll"))
            return candidate;
    }
    return base / L"runtime/xess";
}
}
void FrameGeneration::CheckSl(sl::Result result, const char* operation) {
    if (result == sl::Result::eOk) return;
    const char* detail = "See the Streamline log in the application data folder.";
    if (result == sl::Result::eErrorExceptionHandler)
        detail = "Streamline caught an internal exception. Restart Display Filter before retrying. Crash logs are in %ProgramData%/NVIDIA/Streamline/display_filter.";
    else if (result == sl::Result::eErrorOSDisabledHWS)
        detail = "DLSS Frame Generation requires Hardware-accelerated GPU scheduling in Windows Graphics settings.";
    else if (result == sl::Result::eErrorDriverOutOfDate)
        detail = "The installed NVIDIA driver is too old for this frame-generation runtime.";
    throw std::runtime_error(std::format("{} failed (Streamline {}). {}", operation, int(result), detail));
}
void FrameGeneration::CheckXeFg(xefg_swapchain_result_t result, const char* operation) {
    if (result >= XEFG_SWAPCHAIN_RESULT_SUCCESS) return;
    const char* detail = "See capture.log for XeFG details.";
    if (result == XEFG_SWAPCHAIN_RESULT_ERROR_UNSUPPORTED_DEVICE)
        detail = "This GPU does not support Intel XeSS Frame Generation (Shader Model 6.4+ required).";
    else if (result == XEFG_SWAPCHAIN_RESULT_ERROR_UNSUPPORTED_DRIVER)
        detail = "The installed GPU driver is too old for Intel XeSS Frame Generation.";
    else if (result == XEFG_SWAPCHAIN_RESULT_ERROR_DEVICE_OUT_OF_MEMORY)
        detail = "Not enough GPU memory for Intel XeSS Frame Generation.";
    throw std::runtime_error(std::format("{} failed (XeFG {}). {}", operation, int(result), detail));
}
void FrameGeneration::CheckXeLl(xell_result_t result, const char* operation) {
    if (result == XELL_RESULT_SUCCESS) return;
    throw std::runtime_error(std::format("{} failed (XeLL {}).", operation, int(result)));
}
FrameGeneration::FrameGeneration(Gpu& g, const std::filesystem::path& directory,
    const std::filesystem::path& nrRuntime, unsigned selectedBackend)
    : gpu(g), backend(selectedBackend == BackendXeFg ? BackendXeFg : BackendDlssG) {
    if (backend == BackendXeFg) InitXeFg(directory);
    else InitDlssG(directory, nrRuntime);
}
void FrameGeneration::InitDlssG(const std::filesystem::path& directory, const std::filesystem::path& nrRuntime) {
    wchar_t executable[32768]{}; GetModuleFileNameW(nullptr, executable, DWORD(std::size(executable)));
    const auto folder = directory.empty() ? std::filesystem::path(executable).parent_path() / L"runtime/streamline" : directory;
    for (auto name : {L"sl.interposer.dll", L"sl.common.dll", L"sl.dlss_g.dll", L"sl.reflex.dll", L"sl.pcl.dll", L"nvngx_dlssg.dll"})
        if (!std::filesystem::is_regular_file(folder / name))
            throw std::runtime_error("Frame generation runtime is incomplete: " + Narrow((folder / name).wstring()));
    module = LoadPinnedDll(folder / L"sl.interposer.dll", "Load Streamline");
    try {
        const auto init = Function<PFun_slInit*>(module, "slInit");
        shutdown = Function<PFun_slShutdown*>(module, "slShutdown");
        upgrade = Function<PFun_slUpgradeInterface*>(module, "slUpgradeInterface");
        newToken = Function<PFun_slGetNewFrameToken*>(module, "slGetNewFrameToken");
        setConstants = Function<PFun_slSetConstants*>(module, "slSetConstants");
        setTags = Function<PFun_slSetTagForFrame*>(module, "slSetTagForFrame");
        const auto plugins = folder.wstring(), bundled = folder.parent_path().wstring(), logs = DataDirectory().wstring();
        const auto models = nrRuntime.empty() ? bundled : std::filesystem::canonical(nrRuntime).parent_path().wstring();
        // Keep the same search paths as the application's earlier NGX initialization.
        const wchar_t* paths[]{plugins.c_str(), models.c_str(), bundled.c_str()};
        const sl::Feature features[]{sl::kFeatureDLSS_G, sl::kFeatureReflex, sl::kFeaturePCL};
        sl::Preferences pref{}; pref.pathsToPlugins = paths; pref.numPathsToPlugins = UINT(std::size(paths));
        pref.pathToLogsAndData = logs.c_str(); pref.logMessageCallback = StreamlineLog;
        pref.flags = sl::PreferenceFlags::eUseManualHooking | sl::PreferenceFlags::eUseDXGIFactoryProxy |
            sl::PreferenceFlags::eDisableCLStateTracking | sl::PreferenceFlags::eUseFrameBasedResourceTagging;
        pref.featuresToLoad = features; pref.numFeaturesToLoad = UINT(std::size(features));
        pref.engine = sl::EngineType::eCustom; pref.engineVersion = "OptiScalerNR-1";
        pref.projectId = "969c9e2d-5cbf-4d4a-9693-c2ac4f8f52de";
        pref.renderAPI = sl::RenderAPI::eD3D12;
        CheckSl(init(pref, sl::kSDKVersion), "Streamline initialization"); initialized = true;
        DXGI_ADAPTER_DESC3 desc{}; Check(gpu.adapter->GetDesc3(&desc), "FG adapter");
        sl::AdapterInfo adapter{}; adapter.deviceLUID = reinterpret_cast<uint8_t*>(&desc.AdapterLuid);
        adapter.deviceLUIDSizeInBytes = sizeof(desc.AdapterLuid);
        CheckSl(Function<PFun_slIsFeatureSupported*>(module, "slIsFeatureSupported")(sl::kFeatureDLSS_G, adapter), "DLSS Frame Generation support");
        CheckSl(Function<PFun_slSetD3DDevice*>(module, "slSetD3DDevice")(gpu.device.Get()), "Streamline device");
        const auto featureFunction = Function<PFun_slGetFeatureFunction*>(module, "slGetFeatureFunction");
        void* commonFunction = nullptr;
        CheckSl(featureFunction(sl::kFeatureCommon, "slSetTagForFrame", commonFunction), "Streamline common plugin");
        auto feature = [&](sl::Feature id, const char* name, auto& destination) {
            void* address = nullptr; CheckSl(featureFunction(id, name, address), name);
            destination = reinterpret_cast<std::remove_reference_t<decltype(destination)>>(address);
        };
        feature(sl::kFeatureDLSS_G, "slDLSSGSetOptions", setOptions);
        feature(sl::kFeatureDLSS_G, "slDLSSGGetState", getState);
        AdaMfgUnlock::PreparePlugin(reinterpret_cast<void*>(getState));
        feature(sl::kFeatureReflex, "slReflexSetOptions", reflexOptions);
        feature(sl::kFeatureReflex, "slReflexSleep", sleep);
        feature(sl::kFeaturePCL, "slPCLSetMarker", marker);
        focus = std::make_unique<FrameGenerationFocus>(commonFunction);
        // Register our presenting queue through the documented device proxy.
        proxyDevice = gpu.device; auto* raw = proxyDevice.Detach();
        const auto result = upgrade(reinterpret_cast<void**>(&raw)); proxyDevice.Attach(raw); CheckSl(result, "Streamline device proxy");
        D3D12_COMMAND_QUEUE_DESC q{}; ComPtr<ID3D12CommandQueue> queue;
        Check(proxyDevice->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)), "FG presenting queue");
        gpu.queue = queue;
        sl::ReflexOptions reflex{}; reflex.mode = sl::ReflexMode::eLowLatency;
        // Our interruptible pacer applies target/multiplier. Avoid a second driver FPS limiter.
        CheckSl(reflexOptions(reflex), "Enable Reflex");
        sl::DLSSGState state{}; CheckSl(getState(viewport, state, &options), "DLSS FG capabilities");
        maximum = state.numFramesToGenerateMax + 1;
        if (AdaMfgUnlock::RequestedOnAda())
            maximum = std::min(maximum, AdaMfgUnlock::MaximumMultiplier());
        if (AdaMfgUnlock::RequestedOnAda() && !AdaMfgUnlock::Active()) {
            maximum = std::min(maximum, 2u);
            Log("RTX 40 MFG unlock is incomplete for this runtime; retaining the 2x limit. See earlier MFG diagnostics.");
        }
        Log(std::format("DLSS FG initialized; maximum multiplier {}x (synthetic guides).", maximum));
    } catch (...) {
        focus.reset();
        if (initialized) shutdown(); initialized = false;
        FreeLibrary(module); module = nullptr; throw;
    }
}
void FrameGeneration::InitXeFg(const std::filesystem::path& directory) {
    const auto folder = ResolveXeFgFolder(directory);
    for (auto name : {L"libxell.dll", L"libxess_fg.dll"})
        if (!std::filesystem::is_regular_file(folder / name))
            throw std::runtime_error("Intel XeFG runtime is incomplete: " + Narrow((folder / name).wstring()));
    xellModule = LoadPinnedDll(folder / L"libxell.dll", "Load XeLL");
    xefgModule = LoadPinnedDll(folder / L"libxess_fg.dll", "Load XeFG");
    try {
        const auto xellCreate = Function<decltype(&xellD3D12CreateContext)>(xellModule, "xellD3D12CreateContext", "XeLL");
        xellDestroy = Function<decltype(&xellDestroyContext)>(xellModule, "xellDestroyContext", "XeLL");
        xellSetSleep = Function<decltype(&xellSetSleepMode)>(xellModule, "xellSetSleepMode", "XeLL");
        xellSleepFn = Function<decltype(&xellSleep)>(xellModule, "xellSleep", "XeLL");
        xellAddMarker = Function<decltype(&xellAddMarkerData)>(xellModule, "xellAddMarkerData", "XeLL");
        xellSetLog = OptionalFunction<decltype(&xellSetLoggingCallback)>(xellModule, "xellSetLoggingCallback");
        xellGetVer = OptionalFunction<decltype(&xellGetVersion)>(xellModule, "xellGetVersion");

        const auto xefgCreate = Function<decltype(&xefgSwapChainD3D12CreateContext)>(xefgModule, "xefgSwapChainD3D12CreateContext", "XeFG");
        xefgGetVer = OptionalFunction<decltype(&xefgSwapChainGetVersion)>(xefgModule, "xefgSwapChainGetVersion");
        xefgGetProps = Function<decltype(&xefgSwapChainGetProperties)>(xefgModule, "xefgSwapChainGetProperties", "XeFG");
        xefgSetLog = OptionalFunction<decltype(&xefgSwapChainSetLoggingCallback)>(xefgModule, "xefgSwapChainSetLoggingCallback");
        xefgSetLatency = Function<decltype(&xefgSwapChainSetLatencyReduction)>(xefgModule, "xefgSwapChainSetLatencyReduction", "XeFG");
        xefgSetEnabled = Function<decltype(&xefgSwapChainSetEnabled)>(xefgModule, "xefgSwapChainSetEnabled", "XeFG");
        xefgSetNumInterp = OptionalFunction<decltype(&xefgSwapChainSetNumInterpolatedFrames)>(xefgModule, "xefgSwapChainSetNumInterpolatedFrames");
        xefgSetPresentId = Function<decltype(&xefgSwapChainSetPresentId)>(xefgModule, "xefgSwapChainSetPresentId", "XeFG");
        xefgTagConstants = Function<decltype(&xefgSwapChainTagFrameConstants)>(xefgModule, "xefgSwapChainTagFrameConstants", "XeFG");
        xefgGetStatus = Function<decltype(&xefgSwapChainGetLastPresentStatus)>(xefgModule, "xefgSwapChainGetLastPresentStatus", "XeFG");
        xefgDestroy = Function<decltype(&xefgSwapChainDestroy)>(xefgModule, "xefgSwapChainDestroy", "XeFG");
        xefgSetUiState = OptionalFunction<decltype(&xefgSwapChainSetUiCompositionState)>(xefgModule, "xefgSwapChainSetUiCompositionState");
        xefgInitFromDesc = Function<decltype(&xefgSwapChainD3D12InitFromSwapChainDesc)>(xefgModule, "xefgSwapChainD3D12InitFromSwapChainDesc", "XeFG");
        xefgGetSwapChainPtr = Function<decltype(&xefgSwapChainD3D12GetSwapChainPtr)>(xefgModule, "xefgSwapChainD3D12GetSwapChainPtr", "XeFG");
        xefgTagResource = Function<decltype(&xefgSwapChainD3D12TagFrameResource)>(xefgModule, "xefgSwapChainD3D12TagFrameResource", "XeFG");

        CheckXeLl(xellCreate(gpu.device.Get(), &xellContext), "XeLL context creation");
        if (xellSetLog) xellSetLog(xellContext, XELL_LOGGING_LEVEL_WARNING, XeLlLog);
        xell_sleep_params_t sleepParams{};
        sleepParams.bLowLatencyMode = 1;
        sleepParams.bLowLatencyBoost = 0;
        sleepParams.minimumIntervalUs = 0; // FramePacer handles target FPS cleanly.
        CheckXeLl(xellSetSleep(xellContext, &sleepParams), "Enable XeLL");

        CheckXeFg(xefgCreate(gpu.device.Get(), &xefgContext), "XeFG context creation");
        const bool xefgVerbose = _wgetenv(L"NR_XEFG_DEBUG") != nullptr;
        if (xefgSetLog)
            xefgSetLog(xefgContext,
                xefgVerbose ? XEFG_SWAPCHAIN_LOGGING_LEVEL_DEBUG : XEFG_SWAPCHAIN_LOGGING_LEVEL_WARNING,
                XeFgLog, xefgVerbose ? reinterpret_cast<void*>(1) : nullptr);
        CheckXeFg(xefgSetLatency(xefgContext, xellContext), "XeFG latency reduction binding");

        xefg_swapchain_properties_t props{};
        CheckXeFg(xefgGetProps(xefgContext, &props), "XeFG capabilities");
        maximum = std::max(1u, props.maxSupportedInterpolations + 1u);
        xefg_swapchain_version_t fgVer{};
        if (xefgGetVer) xefgGetVer(&fgVer);
        initialized = true;
        Log(std::format("Intel XeFG {}.{}.{} initialized; maximum multiplier {}x (synthetic guides).",
            fgVer.major, fgVer.minor, fgVer.patch, maximum));
    } catch (...) {
        if (xefgContext) { xefgDestroy(xefgContext); xefgContext = nullptr; }
        if (xellContext) { xellDestroy(xellContext); xellContext = nullptr; }
        throw;
    }
}
FrameGeneration::~FrameGeneration() {
    if (backend == BackendXeFg) {
        if (initialized) {
            try { Disable(); } catch (const std::exception& e) { Log(e.what()); }
            try { gpu.Drain(); } catch (const std::exception& e) { Log(e.what()); }
            if (xefgContext) {
                const auto r = xefgDestroy(xefgContext);
                if (r < XEFG_SWAPCHAIN_RESULT_SUCCESS) Log(std::format("XeFG destroy returned {}.", int(r)));
                xefgContext = nullptr;
            }
            if (xellContext) {
                const auto r = xellDestroy(xellContext);
                if (r != XELL_RESULT_SUCCESS) Log(std::format("XeLL destroy returned {}.", int(r)));
                xellContext = nullptr;
            }
            initialized = false;
        }
        return;
    }
    if (initialized) {
        try { Disable(); } catch (const std::exception& e) { Log(e.what()); }
        focus.reset();
        const auto result = shutdown(); if (result != sl::Result::eOk) Log("Streamline shutdown failed.");
    }
    if (module) FreeLibrary(module);
}
void FrameGeneration::CreateSwapchain(HWND window, DXGI_SWAP_CHAIN_DESC1 desc, IDXGISwapChain3** swapchain) {
    outputWindow = window;
    if (backend == BackendXeFg) {
        xefg_swapchain_d3d12_init_params_t initParams{};
        initParams.initFlags = XEFG_SWAPCHAIN_INIT_FLAG_NONE;
        initParams.maxInterpolatedFrames = XEFG_SWAPCHAIN_USE_MAX_SUPPORTED_INTERPOLATED_FRAMES;
        initParams.uiMode = XEFG_SWAPCHAIN_UI_MODE_AUTO;
        CheckXeFg(xefgInitFromDesc(xefgContext, window, &desc, nullptr, gpu.queue.Get(), gpu.factory.Get(), &initParams),
            "Intel XeFG swapchain");
        CheckXeFg(xefgGetSwapChainPtr(xefgContext, IID_PPV_ARGS(swapchain)), "Intel XeFG swapchain3");
        CheckXeFg(xefgSetEnabled(xefgContext, 0), "Intel XeFG initial disable");
        xefgSwapChainReady = true;
        xefgAppliedInterpolated = maximum > 1 ? maximum - 1 : 1;
        return;
    }
    if (!proxyFactory) {
        Check(gpu.factory.As(&proxyFactory), "FG factory");
        auto* raw = proxyFactory.Detach(); const auto result = upgrade(reinterpret_cast<void**>(&raw)); proxyFactory.Attach(raw);
        CheckSl(result, "Streamline factory proxy");
    }
    ComPtr<IDXGISwapChain1> chain;
    Check(proxyFactory->CreateSwapChainForHwnd(gpu.queue.Get(), window, &desc, nullptr, nullptr, &chain), "DLSS FG swapchain");
    Check(chain->QueryInterface(IID_PPV_ARGS(swapchain)), "DLSS FG swapchain3");
}
void FrameGeneration::Configure(UINT w, UINT h, DXGI_FORMAT format, unsigned multiplier, bool active) {
    if (multiplier < 2 || multiplier > maximum)
        throw std::runtime_error(std::format("{} {}x is unavailable; verified maximum is {}x.", BackendName(), multiplier, maximum));
    width = w; height = h;
    if (backend == BackendXeFg) {
        const uint32_t targetInterp = multiplier - 1;
        if (targetInterp != xefgTargetInterpolated || enabled != active) optionsDirty = true;
        if (active && !enabled) xefgNeedReset = true;
        xefgTargetInterpolated = targetInterp;
        enabled = active;
        return;
    }
    options.mode = active ? sl::DLSSGMode::eOn : sl::DLSSGMode::eOff; options.numFramesToGenerate = multiplier - 1;
    options.numBackBuffers = 3; options.mvecDepthWidth = options.colorWidth = w;
    options.mvecDepthHeight = options.colorHeight = h;
    options.colorBufferFormat = options.hudLessBufferFormat = UINT(format);
    options.depthBufferFormat = DXGI_FORMAT_R32_FLOAT; options.mvecBufferFormat = DXGI_FORMAT_R16G16_FLOAT;
    options.enableUserInterfaceRecomposition = sl::Boolean::eFalse;
    options.flags = sl::DLSSGFlags::eRetainResourcesWhenOff;
    options.queueParallelismMode = sl::DLSSGQueueParallelismMode::eBlockPresentingClientQueue;
    if (active) focus->Enable(outputWindow); else focus->Disable();
    optionsDirty = true; enabled = active;
}
void FrameGeneration::Disable() {
    if (backend == BackendXeFg) {
        xefgNeedReset = true;
        if (!enabled) return;
        if (xefgContext && xefgSwapChainReady)
            CheckXeFg(xefgSetEnabled(xefgContext, 0), "Disable Intel XeFG");
        enabled = false;
        optionsDirty = false;
        return;
    }
    if (focus) focus->Disable();
    if (!enabled) return;
    options.mode = sl::DLSSGMode::eOff; CheckSl(setOptions(viewport, options), "Disable DLSS FG"); enabled = false;
    optionsDirty = false;
}
void FrameGeneration::BeginFrame(float targetFps) {
    if (backend == BackendXeFg) {
        ++frameIndex; // XeFG requires presentId > 0.
        CheckXeLl(xellSleepFn(xellContext, frameIndex), "XeLL sleep");
        CheckXeLl(xellAddMarker(xellContext, frameIndex, XELL_SIMULATION_START), "XeLL simulation start");
        CheckXeLl(xellAddMarker(xellContext, frameIndex, XELL_SIMULATION_END), "XeLL simulation end");
        if (optionsDirty && xefgSwapChainReady) {
            if (xefgSetNumInterp && xefgTargetInterpolated != xefgAppliedInterpolated) {
                CheckXeFg(xefgSetNumInterp(xefgContext, xefgTargetInterpolated), "Intel XeFG interpolation count");
                xefgAppliedInterpolated = xefgTargetInterpolated;
            }
            CheckXeFg(xefgSetEnabled(xefgContext, enabled ? 1u : 0u), "Intel XeFG enable");
            optionsDirty = false;
        }
        CheckXeLl(xellAddMarker(xellContext, frameIndex, XELL_RENDERSUBMIT_START), "XeLL render start");
        return;
    }
    CheckSl(newToken(token, &frameIndex), "Frame generation token"); ++frameIndex;
    // Fixed FG normally ignores this. If NVIDIA App forces Dynamic FG, retain the
    // user's output target rather than silently targeting the monitor refresh rate.
    if (options.dynamicTargetFrameRate != targetFps) {
        options.dynamicTargetFrameRate = targetFps;
        optionsDirty = true;
    }
    CheckSl(sleep(*token), "Reflex sleep");
    CheckSl(marker(sl::PCLMarker::eSimulationStart, *token), "Reflex simulation start");
    CheckSl(marker(sl::PCLMarker::eSimulationEnd, *token), "Reflex simulation end");
    if (optionsDirty) {
        CheckSl(setOptions(viewport, options), "DLSS FG options"); optionsDirty = false;
    }
    CheckSl(marker(sl::PCLMarker::eRenderSubmitStart, *token), "Reflex render start");
}
void FrameGeneration::Quiesce(IDXGISwapChain3* swapchain) {
    if (!enabled) return;
    Disable();
    if (backend == BackendXeFg) {
        if (swapchain) {
            swapchain->GetCurrentBackBufferIndex();
            Check(swapchain->Present(0, 0), "Quiesce Intel XeFG presentation");
        }
        if (!gpu.Drain()) throw std::runtime_error("GPU timeout quiescing Intel XeFG.");
        return;
    }
    // SetOptions takes effect only at Present. Consume Off before manipulating the
    // HWND, so Streamline returns presentation to this thread and flushes its worker.
    if (swapchain) {
        swapchain->GetCurrentBackBufferIndex();
        Check(swapchain->Present(0, 0), "Quiesce DLSS FG presentation");
    }
    if (!gpu.Drain()) throw std::runtime_error("GPU timeout quiescing DLSS FG.");
}
void FrameGeneration::Tag(ID3D12Resource* colour, ID3D12Resource* depth, ID3D12Resource* motion, bool reset) {
    using namespace DirectX;
    if (backend == BackendXeFg) {
        if (!enabled) return;
        xefg_swapchain_frame_constant_data_t c{};
        XMFLOAT4X4 view{}, proj{};
        XMStoreFloat4x4(&view, XMMatrixIdentity());
        XMStoreFloat4x4(&proj, XMMatrixPerspectiveFovRH(XM_PIDIV4, float(width) / height, .1f, 1000.f));
        memcpy(c.viewMatrix, &view, sizeof(view));
        memcpy(c.projectionMatrix, &proj, sizeof(proj));
        c.jitterOffsetX = 0.f; c.jitterOffsetY = 0.f;
        // FrameGenerationOutput provides pixel-space current-to-previous motion vectors.
        c.motionVectorScaleX = 1.f; c.motionVectorScaleY = 1.f;
        c.resetHistory = (reset || xefgNeedReset) ? 1u : 0u;
        xefgNeedReset = false;
        c.frameRenderTime = 0.f;
        CheckXeFg(xefgTagConstants(xefgContext, frameIndex, &c), "Intel XeFG frame constants");

        auto tagRes = [&](xefg_swapchain_resource_type_t type, ID3D12Resource* res) {
            xefg_swapchain_d3d12_resource_data_t data{};
            data.type = type;
            data.validity = XEFG_SWAPCHAIN_RV_UNTIL_NEXT_PRESENT;
            data.resourceBase = {0, 0};
            data.resourceSize = {width, height};
            data.pResource = res;
            data.incomingState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            CheckXeFg(xefgTagResource(xefgContext, gpu.commands.Get(), frameIndex, &data), "Intel XeFG resource tag");
        };
        tagRes(XEFG_SWAPCHAIN_RES_DEPTH, depth);
        tagRes(XEFG_SWAPCHAIN_RES_MOTION_VECTOR, motion);
        CheckXeFg(xefgSetPresentId(xefgContext, frameIndex), "Intel XeFG present ID");
        return;
    }
    sl::Constants c{};
    const auto projection = XMMatrixPerspectiveFovRH(XM_PIDIV4, float(width) / height, .1f, 1000.f);
    XMFLOAT4X4 matrix; XMStoreFloat4x4(&matrix, projection); memcpy(&c.cameraViewToClip, &matrix, sizeof(matrix));
    XMStoreFloat4x4(&matrix, XMMatrixInverse(nullptr, projection)); memcpy(&c.clipToCameraView, &matrix, sizeof(matrix));
    XMStoreFloat4x4(&matrix, XMMatrixIdentity());
    for (auto* target : {&c.clipToLensClip, &c.clipToPrevClip, &c.prevClipToClip}) memcpy(target, &matrix, sizeof(matrix));
    c.cameraPos = {0,0,0}; c.cameraUp = {0,1,0}; c.cameraRight = {1,0,0}; c.cameraFwd = {0,0,-1};
    c.cameraNear = .1f; c.cameraFar = 1000; c.cameraFOV = XM_PIDIV4; c.cameraAspectRatio = float(width) / height;
    c.jitterOffset = {0,0}; c.cameraPinholeOffset = {0,0}; c.mvecScale = {1.f / width, 1.f / height};
    c.depthInverted = sl::eFalse; c.cameraMotionIncluded = sl::eTrue; c.motionVectors3D = sl::eFalse;
    c.motionVectorsDilated = sl::eTrue; c.motionVectorsJittered = sl::eFalse; c.orthographicProjection = sl::eFalse;
    c.reset = reset ? sl::eTrue : sl::eFalse;
    CheckSl(setConstants(c, *token, viewport), "DLSS FG synthetic constants");
    sl::Resource colourTag{sl::ResourceType::eTex2d, colour, nullptr, nullptr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
    sl::Resource depthTag{sl::ResourceType::eTex2d, depth, nullptr, nullptr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
    sl::Resource motionTag{sl::ResourceType::eTex2d, motion, nullptr, nullptr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
    const sl::Extent extent{0,0,width,height};
    sl::ResourceTag tags[]{
        {&colourTag, sl::kBufferTypeHUDLessColor, sl::ResourceLifecycle::eValidUntilPresent, &extent},
        {&depthTag, sl::kBufferTypeDepth, sl::ResourceLifecycle::eValidUntilPresent, &extent},
        {&motionTag, sl::kBufferTypeMotionVectors, sl::ResourceLifecycle::eValidUntilPresent, &extent}};
    CheckSl(setTags(*token, viewport, tags, UINT(std::size(tags)), gpu.commands.Get()), "DLSS FG input tags");
}
void FrameGeneration::BeforePresent() {
    if (backend == BackendXeFg) {
        CheckXeLl(xellAddMarker(xellContext, frameIndex, XELL_RENDERSUBMIT_END), "XeLL render end");
        CheckXeLl(xellAddMarker(xellContext, frameIndex, XELL_PRESENT_START), "XeLL present start");
        return;
    }
    CheckSl(marker(sl::PCLMarker::eRenderSubmitEnd, *token), "Reflex render end");
    CheckSl(marker(sl::PCLMarker::ePresentStart, *token), "Reflex present start");
}
void FrameGeneration::AfterPresent() {
    if (backend == BackendXeFg) {
        CheckXeLl(xellAddMarker(xellContext, frameIndex, XELL_PRESENT_END), "XeLL present end");
        xefg_swapchain_present_status_t st{};
        const auto sr = xefgGetStatus(xefgContext, &st);
        if (sr < XEFG_SWAPCHAIN_RESULT_SUCCESS) CheckXeFg(sr, "Intel XeFG present status");
        if (st.frameGenResult < XEFG_SWAPCHAIN_RESULT_SUCCESS) CheckXeFg(st.frameGenResult, "Intel XeFG frame generation");
        presented += st.framesPresented ? st.framesPresented : 1u;
        if (st.isFrameGenEnabled && st.frameGenResult == XEFG_SWAPCHAIN_RESULT_SUCCESS)
            ++interpolated;
        Check(gpu.queue->Signal(gpu.fence.Get(), ++gpu.serial), "Intel XeFG presentation completion fence");
        return;
    }
    CheckSl(marker(sl::PCLMarker::ePresentEnd, *token), "Reflex present end");
    sl::DLSSGState state{}; CheckSl(getState(viewport, state, nullptr), "DLSS FG state");
    if (state.status != sl::DLSSGStatus::eOk)
        throw std::runtime_error(std::format("DLSS FG reports status 0x{:X}; generation is not working correctly.", unsigned(state.status)));
    presented += state.numFramesActuallyPresented;
    // Chain the SDK's explicit input-consumption fence into our completion fence.
    // Present returning (and our original render submission completing) is insufficient
    // to retire textures/descriptors while the asynchronous FG worker still uses them.
    if (state.inputsProcessingCompletionFence && state.lastPresentInputsProcessingCompletionFenceValue)
        Check(gpu.queue->Wait(static_cast<ID3D12Fence*>(state.inputsProcessingCompletionFence),
            state.lastPresentInputsProcessingCompletionFenceValue), "Wait for FG input consumption");
    Check(gpu.queue->Signal(gpu.fence.Get(), ++gpu.serial), "FG presentation completion fence");
}
}
