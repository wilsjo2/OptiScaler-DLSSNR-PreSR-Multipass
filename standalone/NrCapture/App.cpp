#include "App.h"
#include <commdlg.h>
namespace nr {
void App::ListSources() {
    sources.clear(); SendMessageW(Control(Sources), CB_RESETCONTENT, 0, 0);
    EnumDisplayMonitors(nullptr, nullptr, [](HMONITOR monitor, HDC, LPRECT, LPARAM context) -> BOOL {
        auto& app = *reinterpret_cast<App*>(context); MONITORINFOEXW info{}; info.cbSize = sizeof(info);
        if (!GetMonitorInfoW(monitor, &info)) return TRUE;
        const auto label = std::format(L"Screen: {} — {}×{}{}", info.szDevice,
            info.rcMonitor.right - info.rcMonitor.left, info.rcMonitor.bottom - info.rcMonitor.top,
            info.dwFlags & MONITORINFOF_PRIMARY ? L" (primary)" : L"");
        const auto index = app.sources.size(); app.sources.emplace_back(monitor);
        SendMessageW(app.Control(Sources), CB_ADDSTRING, 0, (LPARAM)label.c_str());
        if (info.dwFlags & MONITORINFOF_PRIMARY) SendMessageW(app.Control(Sources), CB_SETCURSEL, index, 0);
        return TRUE;
    }, (LPARAM)this);
    EnumWindows([](HWND w, LPARAM context) -> BOOL {
        auto& app = *reinterpret_cast<App*>(context); wchar_t title[512]{}; DWORD process = 0;
        GetWindowThreadProcessId(w, &process);
        if (process == GetCurrentProcessId() || !IsWindowVisible(w) || IsIconic(w) ||
            (GetWindowLongPtrW(w, GWL_EXSTYLE) & WS_EX_TOOLWINDOW) || !GetWindowTextW(w, title, 512)) return TRUE;
        RECT client{}; if (!GetClientRect(w, &client) || client.right < 64 || client.bottom < 64) return TRUE;
        const auto label = std::wstring(L"Window: ") + title;
        app.sources.emplace_back(w); SendMessageW(app.Control(Sources), CB_ADDSTRING, 0, (LPARAM)label.c_str()); return TRUE;
    }, (LPARAM)this);
    if (!sources.empty() && SendMessageW(Control(Sources), CB_GETCURSEL, 0, 0) == CB_ERR)
        SendMessageW(Control(Sources), CB_SETCURSEL, 0, 0);
}
void App::ReadControls() {
    Settings next;
    { std::lock_guard lock(mutex); next = settings; }
    wchar_t path[32768]{}; GetWindowTextW(Control(RuntimePath), path, 32768);
    if (next.runtime != path) next.runtimeChosen = path; // Browse or typing: an explicit choice survives restarts.
    next.runtime = path;
    auto number = [&](int id, float low, float high) {
        wchar_t text[64]{}; GetWindowTextW(Control(id), text, 64); wchar_t* end = nullptr;
        float value = wcstof(text, &end);
        if (end == text || *end || !std::isfinite(value) || value < low || value > high)
            throw std::runtime_error(std::format("Enter a number between {} and {}.", low, high));
        return value;
    };
    auto checked = [&](int id) { return SendMessageW(Control(id), BM_GETCHECK, 0, 0) == BST_CHECKED; };
    auto choice = [&](int id) { return (unsigned)SendMessageW(Control(id), CB_GETCURSEL, 0, 0); };
    next.captureBackend = choice(Backend);
    next.frameGenerationBackend = std::min(choice(FgBackend), 1u);
    next.frameGeneration = choice(FgMode) + 1;
    next.presentMode = std::min(choice(PresentModeBox), 1u); next.latencyMode = std::min(choice(LatencyModeBox), 1u);
    next.editSmoothing = number(EditSmoothingBox, 0, .9f); next.motionZeroBias = number(MotionZeroBiasBox, 0, .5f);
    auto model = next.PassModel(selectedPass);
    next.strength = number(Strength, 0, 2); model.intensity = number(Intensity, 0, 2);
    next.referenceWhiteNits = number(ReferenceWhite, 0, 10000);
    next.peakBrightnessNits = number(PeakBrightness, 0, 10000);
    next.blackLevelNits = number(BlackLevel, -5, 5);
    // Quadratic slider spacing gives finer control near ordinary SDR/HDR reference whites.
    SendMessageW(Control(WhiteSlider), TBM_SETPOS, TRUE, (LPARAM)std::lround(std::sqrt(next.referenceWhiteNits * 100)));
    SendMessageW(Control(PeakSlider), TBM_SETPOS, TRUE, (LPARAM)std::lround(std::sqrt(next.peakBrightnessNits * 100)));
    SendMessageW(Control(BlackSlider), TBM_SETPOS, TRUE, (LPARAM)std::lround(next.blackLevelNits * 100));
    const bool inheritResolution = selectedPass && checked(InheritResolution);
    auto resolution = next.PassResolution(selectedPass);
    if (!inheritResolution) {
        resolution.modelScale = (unsigned)SendMessageW(Control(ModelScale), TBM_GETPOS, 0, 0);
        resolution.transfer = choice(Transfer); resolution.upscaler = choice(Upscaler);
        resolution.downscaler = choice(Downscaler);
        auto& spatial = resolution.spatial;
        spatial.enabled = checked(FoveationEnabled);
        spatial.centerX = number(FoveationCenterWidth, 1, 99);
        spatial.centerY = number(FoveationCenterHeight, 1, 99);
        spatial.workX = number(FoveationWorkWidth, 25, 100);
        spatial.workY = number(FoveationWorkHeight, 25, 100);
        spatial.offsetX = number(FoveationPositionX, 0, 100) - 50;
        spatial.offsetY = number(FoveationPositionY, 0, 100) - 50;
        spatial.shiftX = number(FoveationShiftX, -50, 50);
        spatial.shiftY = number(FoveationShiftY, -50, 50);
        if (spatial.enabled) {
            const auto before = spatial;
            const float minimumWork = DlssNr::Spatial::MinimumWorkPercent(resolution.modelScale * .01f);
            // Keep the focus inside the image and reserve a peripheral budget.
            // Commit the adjusted numbers back to the controls so the mapping is explicit.
            auto constrain = [&](float& center, float& work, float& offset, float& shift) {
                work = std::max(work, minimumWork);
                center = std::min(center, work - 1);
                const float maxOffset = DlssNr::Spatial::MaxCenterOffset(center);
                offset = std::clamp(offset, -maxOffset, maxOffset);
                const auto limits = DlssNr::Spatial::WorkShiftLimits(center, work, offset);
                shift = std::clamp(shift, limits.first, limits.second);
            };
            constrain(spatial.centerX, spatial.workX, spatial.offsetX, spatial.shiftX);
            constrain(spatial.centerY, spatial.workY, spatial.offsetY, spatial.shiftY);
            UINT testWidth = 1920, testHeight = 1080;
            const auto source = SendMessageW(Control(Sources), CB_GETCURSEL, 0, 0);
            RECT bounds{};
            if (source >= 0 && size_t(source) < sources.size() && sources[source].Bounds(bounds)) {
                testWidth = UINT(bounds.right - bounds.left); testHeight = UINT(bounds.bottom - bounds.top);
            }
            auto layout = DlssNr::Spatial::Build(spatial, testWidth, testHeight, resolution.modelScale * .01f);
            if (!layout.active && layout.reason == "work shift leaves less than one work pixel on one side") {
                spatial.shiftX = spatial.shiftY = 0;
                layout = DlssNr::Spatial::Build(spatial, testWidth, testHeight, resolution.modelScale * .01f);
            }
            if (!layout.active && layout.reason != "work is 100% on both axes")
                throw std::runtime_error("Foveation: " + layout.reason + ". Increase the working size or reduce the focus width/height.");
            if (spatial != before) {
                for (auto [id, amount] : {std::pair{FoveationCenterWidth, spatial.centerX}, {FoveationCenterHeight, spatial.centerY},
                     {FoveationWorkWidth, spatial.workX}, {FoveationWorkHeight, spatial.workY},
                     {FoveationPositionX, spatial.offsetX + 50}, {FoveationPositionY, spatial.offsetY + 50},
                     {FoveationShiftX, spatial.shiftX}, {FoveationShiftY, spatial.shiftY}})
                    SetWindowTextW(Control(id), std::format(L"{:.2f}", amount).c_str());
                SetWindowTextW(Control(FoveationNote), L"Adjusted the focus/work bounds to keep the selected mapping valid.");
            }
        }
    }
    if (!selectedPass) {
        next.modelScale = resolution.modelScale; next.downscaler = resolution.downscaler;
        next.transfer = resolution.transfer; next.upscaler = resolution.upscaler; next.spatial = resolution.spatial;
    } else if (inheritResolution) next.passResolutionOverrides[selectedPass - 1].reset();
    else next.passResolutionOverrides[selectedPass - 1] = resolution;
    next.showFoveation = checked(ShowFoveation);
    if (next.showFoveation) next.foveationPreviewPass = selectedPass;
    auto slider = [&](int id) { return (float)SendMessageW(Control(id), TBM_GETPOS, 0, 0) / 100; };
    next.colourStrength = slider(Colour); model.skinStructure = slider(SkinStructure);
    next.skinDetail = slider(SkinDetail); next.skinColour = slider(SkinColour);
    next.environmentDetail = slider(EnvironmentDetail); next.environmentColour = slider(EnvironmentColour);
    next.separateSkin = SendMessageW(Control(SeparateSkin), BM_GETCHECK, 0, 0) == BST_CHECKED;
    next.previewSkin = SendMessageW(Control(PreviewSkin), BM_GETCHECK, 0, 0) == BST_CHECKED;
    for (int id = SkinDetail; id <= EnvironmentColour; ++id) {
        EnableWindow(Control(id), next.separateSkin); EnableWindow(Control(id + 1000), next.separateSkin);
    }
    EnableWindow(Control(PreviewSkin), next.separateSkin);
    model.localStructure = number(Structure, 0, 2); model.localTone = number(LocalTone, 0, 2);
    model.style = choice(Style); model.autoMask = checked(AutoMask);
    if (const unsigned c = choice(Preset); c < std::size(ModelChoices)) model.preset = ModelChoices[c]; // none: a saved removed model stays (and is refused: Runtime::Create)
    if (!selectedPass) next.model = model;
    else if (checked(InheritPass)) next.passOverrides[selectedPass - 1].reset();
    else next.passOverrides[selectedPass - 1] = model;
    if (selectedPass) {
        // Disabled borrow boxes keep their saved state; re-apply takes precedence when processing.
        auto& shortcut = next.passShortcuts[selectedPass - 1];
        shortcut.reapply = checked(ReapplyPass);
        shortcut.borrowTransformer = checked(BorrowTransformer); shortcut.borrowBelow = checked(BorrowBelow);
        shortcut.borrowLevel = 2u << std::min(choice(BorrowLevel), 4u);
    }
    next.reapplyGain = number(ReapplyGain, 0, 2);
    next.editInterval = std::min(choice(EditInterval), 3u) + 1;
    next.editLate = checked(EditLate);
    next.unlockPasses = checked(UnlockPasses);
    next.highlightGuard = number(HighlightGuard, 1, 8);
    next.haloSuppression = number(HaloSuppression, 0, 1);
    next.haloBrightSuppression = number(HaloBrightSuppression, 0, 1);
    next.haloRadius = number(HaloRadius, 1, 4);
    EnableWindow(Control(ModelScale), !inheritResolution);
    EnableWindow(Control(Transfer), !inheritResolution);
    EnableWindow(Control(Upscaler), !inheritResolution && resolution.transfer != 2);
    next.holdFrame = checked(HoldFrame); next.applyModel = checked(ApplyModel);
    next.debugView = choice(DebugView);
    next.compareSplit = slider(CompareSplit); next.compareZoom = slider(CompareZoom);
    next.compareSwap = checked(CompareSwap); next.compareLabels = checked(CompareLabels);
    next.labelScale = slider(LabelScale);
    EnableWindow(Control(Downscaler), !inheritResolution && resolution.modelScale > 100);
    next.inputColour = (unsigned)SendMessageW(Control(InputColour), CB_GETCURSEL, 0, 0);
    next.maxFps = (unsigned)std::lround(number(FpsLimit, 0, 360));
    next.enabled = SendMessageW(Control(Enabled), BM_GETCHECK, 0, 0) == BST_CHECKED;
    next.estimateMotion = SendMessageW(Control(MotionMode), BM_GETCHECK, 0, 0) == BST_CHECKED;
    next.nvfp4FeedForward = checked(Nvfp4Box);
    next.nvfp4Swin = (checked(Nvfp4Swin256) ? 8u : 0u) | (checked(Nvfp4Swin128) ? 4u : 0u) | (checked(Nvfp4Swin64) ? 2u : 0u) | (checked(Nvfp4Swin32) ? 1u : 0u);
    const auto mask = [&](int first, unsigned count) { unsigned bits = 0; for (unsigned i = 0; i < count; ++i) if (checked(first + int(i))) bits |= 1u << i; return bits; };
    next.nvfp4Split = mask(Nvfp4SplitFfwd, 6); next.nvfp4Vit = mask(Nvfp4VitQkv, 3); next.nvfp4PrePost = mask(Nvfp4Pre, 2);
    { wchar_t text[512]{}; GetWindowTextW(Control(Nvfp4Options), text, 512); next.nvfp4Net = Narrow(text); } // 511 characters, as the settings file reads
    next.passes = std::clamp(1 + (unsigned)SendMessageW(Control(Passes), CB_GETCURSEL, 0, 0), 1u, next.unlockPasses ? Settings::MaxPasses : 2u);
    if (next.Nvfp4Pass() && !next.Nvfp4Parts()) {
        // "Model A - NVFP4" with no part ticked would be Model A under another name: tick the fastest set at 4K (fused
        // blocks of widths 256 and 128, the split blocks, the transformer and its feed-forward).
        next.nvfp4Swin = 12; next.nvfp4Split = 63; next.nvfp4Vit = 7; next.nvfp4FeedForward = true;
        for (int id : {Nvfp4Swin256, Nvfp4Swin128, Nvfp4Box, Nvfp4SplitFfwd, Nvfp4SplitFfwdProj, Nvfp4SplitQkv, Nvfp4SplitProj, Nvfp4SplitHead,
             Nvfp4SplitDec, Nvfp4VitQkv, Nvfp4VitAttention, Nvfp4VitProjection})
            SendMessageW(Control(id), BM_SETCHECK, BST_CHECKED, 0);
    }
    next.tone = (unsigned)SendMessageW(Control(Codec), CB_GETCURSEL, 0, 0);
    next.passes = 1 + (unsigned)SendMessageW(Control(Passes), CB_GETCURSEL, 0, 0);
    next.compare = (unsigned)SendMessageW(Control(Compare), CB_GETCURSEL, 0, 0);
    {   // 0: the original picture; then the models in the order of ModelChoices.
        const auto other = SendMessageW(Control(CompareModelBox), CB_GETCURSEL, 0, 0);
        next.compareModel = other >= 1 && size_t(other) <= std::size(ModelChoices) ? int(ModelChoices[other - 1]) : -1;
    }
    next.passes = std::clamp(next.passes, 1u, next.unlockPasses ? Settings::MaxPasses : 2u);
    SaveSettings(next);
    { std::lock_guard lock(mutex); settings = next; settingsVersion.fetch_add(1, std::memory_order_release); }
}
std::wstring App::Chosen(int combo) {
    const auto index = SendMessageW(Control(combo), CB_GETCURSEL, 0, 0);
    if (index == CB_ERR) return {};
    std::wstring name(size_t(SendMessageW(Control(combo), CB_GETLBTEXTLEN, index, 0)) + 1, L'\0');
    name.resize(size_t(SendMessageW(Control(combo), CB_GETLBTEXT, index, (LPARAM)name.data())));
    return name;
}
void App::ListPresetNames(const std::wstring& select) {
    const auto names = ListPresets();
    for (int combo : {PresetList, CalibrateGoal}) {
        const auto wanted = combo == PresetList && !select.empty() ? select : Chosen(combo);
        SendMessageW(Control(combo), CB_RESETCONTENT, 0, 0);
        for (const auto& name : names) SendMessageW(Control(combo), CB_ADDSTRING, 0, (LPARAM)name.c_str());
        const auto found = std::find_if(names.begin(), names.end(), [&](const std::wstring& name) { return !_wcsicmp(name.c_str(), wanted.c_str()); });
        if (found != names.end()) SendMessageW(Control(combo), CB_SETCURSEL, found - names.begin(), 0);
        else if (!names.empty()) SendMessageW(Control(combo), CB_SETCURSEL, 0, 0);
    }
}
void App::PresetCommand(int id) {
    const auto selected = Chosen(PresetList);
    wchar_t typed[128]{}; GetWindowTextW(Control(PresetName), typed, 128);
    const auto need = [&] { if (selected.empty()) throw std::runtime_error("Select a preset in the list first."); };
    const auto valid = [&](const std::wstring& name) { if (const auto error = PresetNameError(name); !error.empty()) throw std::runtime_error(Narrow(error)); };
    if (id == PresetSaveAs) {
        valid(typed);
        if (PresetExists(typed)) throw std::runtime_error("A preset with that name exists already. Select it and use Overwrite, or type another name.");
        ReadControls(); Settings value; { std::lock_guard lock(mutex); value = settings; }
        SavePreset(typed, value); ListPresetNames(typed);
        SetWindowTextW(Control(PresetName), L""); Say(std::format(L"Saved the current settings as preset \"{}\".", Chosen(PresetList)));
    } else if (id == PresetOverwrite) {
        need(); ReadControls(); Settings value; { std::lock_guard lock(mutex); value = settings; }
        SavePreset(selected, value); Say(std::format(L"Preset \"{}\" now holds the current settings.", selected));
    } else if (id == PresetLoad) {
        need(); Settings value; { std::lock_guard lock(mutex); value = settings; }
        value = LoadPreset(selected, value);
        SaveSettings(value);
        { std::lock_guard lock(mutex); settings = value; settingsVersion.fetch_add(1, std::memory_order_release); }
        ShowSettings(); Say(std::format(L"Loaded preset \"{}\".", selected));
    } else if (id == PresetRename) {
        need(); valid(typed);
        RenamePreset(selected, typed); ListPresetNames(typed);
        SetWindowTextW(Control(PresetName), L""); Say(std::format(L"Renamed preset \"{}\" to \"{}\".", selected, Chosen(PresetList)));
    } else if (id == PresetDelete) {
        need();
        if (MessageBoxW(window, std::format(L"Delete the preset \"{}\"?", selected).c_str(), L"Display Filter", MB_YESNO | MB_ICONQUESTION) != IDYES) return;
        DeletePreset(selected); ListPresetNames(); Say(std::format(L"Deleted preset \"{}\".", selected));
    }
}
void App::StartCalibration() {
    if (!capturing) throw std::runtime_error("Start capture first: the calibrator works on the captured picture.");
    const auto name = Chosen(CalibrateGoal);
    if (name.empty()) throw std::runtime_error("Save the look to match as a preset first, then choose it as the preset to match.");
    ReadControls(); Settings value; { std::lock_guard lock(mutex); value = settings; }
    Calibration::Request request{LoadPreset(name, value), name, selectedPass,
        SendMessageW(Control(CalibrateSkin), BM_GETCHECK, 0, 0) == BST_CHECKED};
    { std::lock_guard lock(mutex); calibrationRequest = std::move(request); calibrationCancel = false; calibrationResult.reset(); settingsVersion.fetch_add(1, std::memory_order_release); }
    EnableWindow(Control(CalibrateStart), FALSE); EnableWindow(Control(CalibrateCancel), TRUE);
    EnableWindow(Control(CalibrateSkin), FALSE);
    SetWindowTextW(Control(CalibrateNote), L"Calibrating...");
}
void App::FinishCalibration() {
    std::optional<Calibration::Result> result; Settings value;
    { std::lock_guard lock(mutex); result = std::move(calibrationResult); calibrationResult.reset(); value = settings; }
    if (!result) return;
    EnableWindow(Control(CalibrateStart), TRUE); EnableWindow(Control(CalibrateCancel), FALSE);
    EnableWindow(Control(CalibrateSkin), TRUE);
    SetWindowTextW(Control(CalibrateNote), result->text.c_str());
    if (!result->success) return;
    // The best values go onto the settings as they are now (other controls may have been changed meanwhile).
    value = Calibration::Applied(value, result->pass, result->values, result->skin, result->regions);
    SaveSettings(value);
    { std::lock_guard lock(mutex); settings = value; }
    ShowSettings();
}
void App::StartCapture() {
    if (restartRequired) throw std::runtime_error("Restart the application after the GPU timeout.");
    ReadControls();
    const auto selection = SendMessageW(Control(Sources), CB_GETCURSEL, 0, 0);
    if (selection < 0 || (size_t)selection >= sources.size() || !sources[selection].Exists())
        throw std::runtime_error("Select an available screen or window; use Refresh if it has changed.");
    if (SendMessageW(Control(Backend), CB_GETCURSEL, 0, 0) == 1 && !sources[selection].monitor)
        throw std::runtime_error("DXGI captures whole screens. Select a Screen source or choose Windows Graphics Capture.");
    if (worker.joinable()) { SetEvent(stop.value); worker.join(); }
    ResetEvent(stop.value); Settings current; { std::lock_guard lock(mutex); current = settings; }
    for (int id : {Sources, Refresh, RuntimePath, Browse, Start, Backend, FgBackend, FgMode, PresentModeBox}) EnableWindow(Control(id), FALSE);
    worker = std::jthread([this, source = sources[selection], current] { Run(source, current); });
}
LRESULT App::Message(UINT m, WPARAM w, LPARAM l) {
    try {
        if (m == WM_CREATE) { CreateControls(); return 0; }
        if (m == WM_NOTIFY && reinterpret_cast<NMHDR*>(l)->idFrom == Tabs && reinterpret_cast<NMHDR*>(l)->code == TCN_SELCHANGE) {
            ShowPage(); return 0;
        }
        if (m == StatusMessage) {
            std::lock_guard lock(mutex); SetWindowTextW(Control(Status), status.c_str());
            if (w) for (int id : {Sources, Refresh, RuntimePath, Browse, Start, Backend, FgBackend, FgMode, PresentModeBox}) EnableWindow(Control(id), TRUE);
            char borrow[256]{}; NrPassBorrow::Status(borrow, sizeof(borrow));
            SetWindowTextW(Control(BorrowStatus), Wide(borrow).c_str());
            return 0;
        }
        if (m == CalibrationMessage) { FinishCalibration(); return 0; }
        if (m == WM_HOTKEY || (m == WM_COMMAND && LOWORD(w) == Stop)) { SetEvent(stop.value); return 0; }
        if (m == WM_HSCROLL && l) {
            const int id = GetDlgCtrlID((HWND)l);
            const auto position = SendMessageW((HWND)l, TBM_GETPOS, 0, 0);
            if (id == WhiteSlider || id == PeakSlider) {
                SetWindowTextW(Control(id == WhiteSlider ? ReferenceWhite : PeakBrightness), std::format(L"{:.0f}", position * position / 100.0).c_str());
            } else if (id == BlackSlider) {
                SetWindowTextW(Control(BlackLevel), std::format(L"{:.2f}", position / 100.0).c_str());
            } else if (id == ModelScale) {
                SetWindowTextW(Control(ScaleLabel), std::format(L"Pass {} resolution: {}% per dimension", selectedPass + 1, position).c_str());
            } else if (id >= Colour && id <= EnvironmentColour) {
                SetWindowTextW(Control(id + 1000), std::format(L"{}: {:.2f}", AppearanceNames[id - Colour], position / 100.0).c_str());
            } else if (id == CompareSplit || id == CompareZoom || id == LabelScale) {
                const auto label = id == CompareSplit ? L"Wipe split" : id == CompareZoom ? L"Side-by-side zoom" : L"Label size";
                SetWindowTextW(Control(id + 1000), std::format(L"{}: {:.2f}", label, position / 100.0).c_str());
            } else return 0;
            // Rebuild only after releasing the thumb; keyboard and page changes also apply.
            if (LOWORD(w) != TB_THUMBTRACK) ReadControls();
            return 0;
        }
        if (m == WM_COMMAND) {
            const int id = LOWORD(w), event = HIWORD(w);
            if (id == Refresh) ListSources();
            else if (id == Start) StartCapture();
            else if (id >= PresetLoad && id <= PresetDelete && event == BN_CLICKED) PresetCommand(id);
            else if (id == CalibrateStart && event == BN_CLICKED) StartCalibration();
            else if (id == CalibrateCancel && event == BN_CLICKED) { std::lock_guard lock(mutex); calibrationCancel = true; settingsVersion.fetch_add(1, std::memory_order_release); }
            else if ((id == EditPass || id == ResolutionPass || id == FoveationPass || id == ShortcutPass) && event == CBN_SELCHANGE) {
                const auto nextPass = (unsigned)SendMessageW(Control(id), CB_GETCURSEL, 0, 0);
                try { ReadControls(); }
                catch (...) {
                    for (int selector : {EditPass, ResolutionPass, FoveationPass, ShortcutPass})
                        SendMessageW(Control(selector), CB_SETCURSEL, selectedPass, 0);
                    throw;
                }
                selectedPass = std::min(nextPass, Settings::MaxPasses - 1);
                { std::lock_guard lock(mutex); if (settings.showFoveation) settings.foveationPreviewPass = selectedPass; }
                ShowPass();
            } else if ((id == InheritPass || id == ReapplyPass || id == BorrowTransformer || id == BorrowBelow || id == EditLate) && event == BN_CLICKED) {
                ReadControls(); ShowPass();
            }
            else if ((id == InheritResolution || id == InheritFoveation) && event == BN_CLICKED) {
                const auto state = SendMessageW(Control(id), BM_GETCHECK, 0, 0);
                SendMessageW(Control(id == InheritResolution ? InheritFoveation : InheritResolution), BM_SETCHECK, state, 0);
                ReadControls(); ShowPass();
            }
            else if (id == UnlockPasses && event == BN_CLICKED) {
                ReadControls(); Settings value; { std::lock_guard lock(mutex); value = settings; }
                SendMessageW(Control(Passes), CB_RESETCONTENT, 0, 0);
                for (unsigned i = 1; i <= (value.unlockPasses ? Settings::MaxPasses : 2); ++i)
                    SendMessageW(Control(Passes), CB_ADDSTRING, 0, (LPARAM)std::to_wstring(i).c_str());
                SendMessageW(Control(Passes), CB_SETCURSEL, value.passes - 1, 0); ShowPass();
            }
            else if (id == Browse) {
                wchar_t file[32768]{}; OPENFILENAMEW picker{sizeof(picker)}; picker.hwndOwner = window;
                picker.lpstrFilter = L"NVIDIA NR runtime\0nvngx_dlssnr.dll\0";
                picker.lpstrFile = file; picker.nMaxFile = 32768; picker.Flags = OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;
                if (GetOpenFileNameW(&picker)) SetWindowTextW(Control(RuntimePath), file);
            } else if ((((id >= Strength && id <= LocalTone) || id == ReferenceWhite || id == FpsLimit || id == HighlightGuard ||
                         id == PeakBrightness || id == BlackLevel || id == HaloSuppression ||
                         id == HaloBrightSuppression || id == HaloRadius || id == ReapplyGain || id == EditSmoothingBox || id == MotionZeroBiasBox ||
                         id == Nvfp4Options || (id >= FoveationCenterWidth && id <= FoveationShiftY)) && event == EN_KILLFOCUS) ||
                       ((id == Codec || id == Compare || id == Passes || id == Transfer || id == Upscaler || id == InputColour ||
                         id == Downscaler || id == Style || id == Preset || id == DebugView || id == Backend || id == FgBackend || id == FgMode ||
                         id == BorrowLevel || id == EditInterval || id == PresentModeBox || id == LatencyModeBox || id == CompareModelBox) && event == CBN_SELCHANGE) ||
                       ((id == Enabled || id == MotionMode || id == SeparateSkin || id == PreviewSkin || id == AutoMask ||
                         id == HoldFrame || id == ApplyModel || id == CompareSwap || id == CompareLabels ||
                         id == FoveationEnabled || id == ShowFoveation || id == Nvfp4Box || (id >= Nvfp4Swin256 && id <= Nvfp4Post)) && event == BN_CLICKED)) {
                ReadControls();
                // Preset: the NVFP4 tab says whether it is in use; the motion and pacing boxes: the pacing tab's note.
                if (id == Passes || id == FoveationEnabled || id == Preset || id == MotionMode || id == EditSmoothingBox ||
                    id == MotionZeroBiasBox || id == Transfer || id == FgBackend || id == FgMode || id == PresentModeBox || id == LatencyModeBox ||
                    id == EditInterval) ShowPass();
            }
            return 0;
        }
        if (m == WM_CLOSE) {
            SetEvent(stop.value); if (worker.joinable()) worker.join();
            UnregisterHotKey(window, 1); DestroyWindow(window); return 0;
        }
        if (m == WM_DESTROY) { PostQuitMessage(0); return 0; }
    } catch (const std::exception& e) { SetWindowTextW(Control(Status), Wide(e.what()).c_str()); Log(e.what()); }
    return DefWindowProcW(window, m, w, l);
}
LRESULT CALLBACK App::Procedure(HWND hwnd, UINT m, WPARAM w, LPARAM l) {
    auto* self = reinterpret_cast<App*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (m == WM_NCCREATE) {
        self = static_cast<App*>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams); self->window = hwnd;
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, (LONG_PTR)self);
    }
    return self ? self->Message(m, w, l) : DefWindowProcW(hwnd, m, w, l);
}
int App::Main(HINSTANCE instance) {
    INITCOMMONCONTROLSEX commonControls{sizeof(commonControls), ICC_BAR_CLASSES | ICC_TAB_CLASSES};
    Check(InitCommonControlsEx(&commonControls) ? S_OK : E_FAIL, "Slider controls");
    WNDCLASSW wc{}; wc.lpfnWndProc = Procedure; wc.hInstance = instance; wc.lpszClassName = L"OptiScalerNR.Control";
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW); wc.hbrBackground = (HBRUSH)(COLOR_BTNFACE + 1);
    if (!RegisterClassW(&wc)) Check(HRESULT_FROM_WIN32(GetLastError()), "Control window class");
    InstallPassBorrow(); // Before any NR runtime resolves NvAPI; failure only disables borrowing (see its status).
    window = CreateWindowW(wc.lpszClassName, L"Display Filter v0.10.3.3 - screen and window overlay", WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
        CW_USEDEFAULT, CW_USEDEFAULT, 986, 785, nullptr, nullptr, instance, this);
    if (!window) Check(HRESULT_FROM_WIN32(GetLastError()), "Control window");
    if (!RegisterHotKey(window, 1, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, VK_END))
        throw std::runtime_error("Ctrl+Alt+End is already reserved. Close the other application using it, then retry.");
    ShowWindow(window, SW_SHOWDEFAULT);
    Log("Display Filter v0.10.3.3 controls ready.");
    MSG message{};
    while (GetMessageW(&message, nullptr, 0, 0) > 0)
        if (!IsDialogMessageW(window, &message)) { TranslateMessage(&message); DispatchMessageW(&message); }
    return 0;
}
}
int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    try {
        winrt::init_apartment(winrt::apartment_type::single_threaded);
        int result; { nr::App app; result = app.Main(instance); }
        winrt::uninit_apartment(); return result;
    }
    catch (const winrt::hresult_error& e) { MessageBoxW(nullptr, e.message().c_str(), L"Display Filter", MB_ICONERROR); return 1; }
    catch (const std::exception& e) { MessageBoxW(nullptr, nr::Wide(e.what()).c_str(), L"Display Filter", MB_ICONERROR); return 1; }
}
