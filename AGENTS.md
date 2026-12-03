# AGENTS.md — OptiScaler DLSS-NR Workspace Guide

High-signal reference for agents working in `c:\Users\jorda\Optiscaler DLSS5`. Covers repo layout, custom D3D12/Vulkan NR pass hosts, CUDA kernel suites (including git-ignored INT8 sources), build/test/bench commands, and GPU safety invariants.

---

## 1. Repository Layout

| Path | Role |
| --- | --- |
| `OptiScaler/` | Core OptiScaler proxy DLL (`OptiScaler.sln`, `OptiScaler.ini`), upscaler/FG hooks, menu, shaders. |
| `OptiScaler/dlssnr/` | In-game DLSS-NR integration: D3D12 + DX11-bridge + native Vulkan pipelines, `NrNvfp4.*`, `NrHost_Vk.*`, `NrFp8_Vk.*`, `NrPassBorrow.*`, GPU lifetime (`DlssNr_GpuLifetime.*`), direct compatibility loader (`DlssNr_CompatibilityRuntime.*`). |
| `standalone/NrCapture/` | Standalone Display Filter app (`display_filter.exe`), CMake (`CMakeLists.txt`, `build.ps1`), test/probe binaries (`NrCaptureCheck.exe`, `NrModelProbe.exe`, `NrKernelLab.exe`). |
| `standalone/NrCapture/nvfp4/` | Shared custom NR host (`NrHost.*`, `NrHostPlan.h`, `NrFourBitPlan.h`, `NrLayerDevice.h`, `NrPassRuntime.h`, `NrWeightUpload.h`), replacement layers (`NrSwin4`, `NrNet4`, `NrFfnV2`, `NrFp8`, `NrAmpere`), and **tracked** NVFP4 & Ampere FP16/FP8 CUDA kernels (`kernels/`). |
| `standalone/NrCapture/out-model-map/nvfp4-20261113/v2/` | **Git-ignored** lab workspace (`/out-*/` in `standalone/NrCapture/.gitignore`): offline NVRTC wrappers, **INT8 & bottleneck CUDA kernel sources**, model plans, PyTorch training (`sim/`), benchmarks, and staged ship assets (`assets/ship-public/`). |
| `tests/` | Unit/WARP/GPU smoke tests, `run_nr_prerelease.ps1`, `run_nr_vulkan_host.ps1`, `nr_compatibility/run.ps1`, `nr_nvfp4_host/run.ps1`. |
| `docs/` | Architecture, diagnostics, GPU lifetime, Vulkan, and release notes (`NR-*.md`, `RELEASE-*.md`). |
| `release/` | **Git-ignored** staged release folders and zips built by `package_release.ps1` (e.g. `release/v0.10.1/`). |

---

## 2. Custom NR Runtime & Host Architecture

### D3D12 Custom Pass Host & Glue
- `standalone/NrCapture/nvfp4/NrHost.h`, `NrHost.cpp` — Records a complete Model A pass via NvAPI CUDA-on-D3D12 (`NvAPI_D3D12_CreateCuModule`, `CreateCuFunction`, `LaunchCuKernelChain`, `GetCudaMergedTextureSamplerObject`, `GetCudaIndependentDescriptorObject`) without loading `nvngx_dlssnr.dll`. Calls the driver's unhooked `nvapi_QueryInterface` trampoline (`NrHost::SetDriverQuery`) so hook layers do not intercept host launches. Owns resolution-specific arena, temporal `history`/`netout`/`inputcopy` surfaces, and weight record uploads. Throws on any error (`"... Nothing was shown."`); **never** silently falls back to NVIDIA's runtime.
- `standalone/NrCapture/nvfp4/NrHostPlan.h` — Plan & manifest parser (`modelA_fp8.plan` / `modelA_i8.plan`, `*_manifest.txt`, launch indices `-1..156`), geometry rules (`We`, `He`, `R[0..6]`, `C[0..6]`, `tokens`, `T`, `Gp`), grid/block dispatch rules, flag/counter offsets, barrier-respecting first-fit tensor arena layout, and static/per-frame parameter binding.
- `standalone/NrCapture/nvfp4/NrFourBitPlan.h` — Thread-local logical operation dispatch (`NrFourBitPlan::Operation`, `Scope`, `Submit`) binding `NrNet4`, `NrSwin4`, and `NrFfnV2` directly into the native host's launch table (bypassing NvAPI hook pattern matching).
- `standalone/NrCapture/nvfp4/NrLayerDevice.h` — Cross-API memory/barrier context (`NrLayer::Context`, `Scope`, `Buffer`, `Upload`) enabling `NrSwin4`, `NrNet4`, and `NrFfnV2` to run on both D3D12 and Vulkan.
- `standalone/NrCapture/nvfp4/NrPassRuntime.h` — Shared preset-to-backend routing (`Select()` -> `Backend::{Nvidia, Nvfp4, Fp8, Host, Unavailable}`), tracked host creation (`CreateTrackedHost`), weight-set synchronization (`BindFourBitWeights`), and per-layer completion/fault counters (`ReadWork`).
- `standalone/NrCapture/nvfp4/NrWeightUpload.h` — Private D3D12 copy/direct queue uploader with fence-tracked registry; keeps pending transfers alive across teardown and collects safely on completion.
- `OptiScaler/dlssnr/NrNvfp4.h`, `NrNvfp4.cpp` — OptiScaler D3D12 facade: defines `DlssNr::Nvfp4::kModels`, builds the NvAPI wrap chain (`NrFp8 -> NrNet4 -> NrSwin4 -> NrFfnV2`), creates/runs native hosts (`CreateHost`, `RunHost`), and enforces strict `OursRan()` verification (any missing asset or partial-pass fault aborts presentation of that pass).

### Native Vulkan Custom Pass Host
- `OptiScaler/dlssnr/NrHost_Vk.h`, `NrHost_Vk.cpp` — `DlssNr::VulkanHost` implements `NrLayer::Context` on `VK_NVX_binary_import` (`vkCreateCuModuleNVX` with `VkCuModuleTexturingModeCreateInfoNVX{ use64bitTexturing = VK_TRUE }`, `vkCreateCuFunctionNVX`, `vkCmdCuLaunchKernelNVX`), `VK_NVX_image_view_handle` (`vkGetImageViewHandle64NVX`), and buffer device addresses (`VK_KHR_buffer_device_address` / `EXT`). Runs INT8 (`sm86`/`sm120`) and NVFP4 (`sm120`) directly on the game's Vulkan command buffer without `nvngx_dlssnr.dll`. Requires `[DlssNr] Enabled=true` in `OptiScaler.ini` before game startup so extensions are requested at `vkCreateDevice`.
- `OptiScaler/dlssnr/NrFp8_Vk.h`, `NrFp8_Vk.cpp` — Hooks `vkCmdCuLaunchKernelNVX` for FP8 pass-in-one presets (`23`, `24`) running on NVIDIA's signed NR runtime; validates kernel name/param size and swaps weight record pointers without ever dropping launches.
- `OptiScaler/dlssnr/DlssNrFeature_Vk.cpp`, `DlssNrFeature_Vk_Model.cpp`, `DlssNrFeature_Vk_Resources.cpp`, `DlssNrFinished_Vk.cpp` — Vulkan NR feature integration, owned colour/history image management, and finished-picture NR.

### Replacement & Support Layers
| Layer | Files | Purpose |
| --- | --- | --- |
| `NrSwin4` | `standalone/NrCapture/nvfp4/NrSwin4.{h,cpp}` | 4-bit fused Swin blocks (44 blocks; widths `32/64/128/256`; fastest mix `widths=12` = 128+256; switches to two-window 256 kernel above 340 windows). |
| `NrNet4` | `standalone/NrCapture/nvfp4/NrNet4.{h,cpp}` | Manifest-driven 4-bit layer covering `split4` (66 launches, `groups=63`), `vit4` (24 launches, `groups=7`), and `prepost4` (2 launches). |
| `NrFfnV2` | `standalone/NrCapture/nvfp4/NrFfnV2.{h,cpp}` | 4-bit ViT FFN triple (pack, expand, contract via `ffn_v2.cubin`). |
| `NrFp8` | `standalone/NrCapture/nvfp4/NrFp8.{h,cpp}` | D3D12 NvAPI wrapper swapping weight records on NVIDIA's signed FP8 kernels (`fp8/fp8_set<n>.{txt,bin}`). |
| `NrAmpere` | `standalone/NrCapture/nvfp4/NrAmpere.{h,cpp}` | Lab launch-replacement layer running `sm_86`/`sm_120` FP16 kernels inside NVIDIA's runtime (`NR_AMP_*`). |
| `NrPassBorrow` | `OptiScaler/dlssnr/NrPassBorrow.{h,cpp}`, `NrPassBorrowTables.h` | Multi-pass tensor snapshot & cut skipping (D3D12). Wraps outside `NrNvfp4::WrapNvapi` (`SetInnerLayer` in standalone, `WrapInterface` in OptiScaler). |

### Model Preset IDs & Asset Mapping (`DlssNr::Nvfp4::kModels`)
Assets live under `<OptiScaler.dll dir>/OptiScaler/nvfp4/` (or `<display_filter.exe dir>/nvfp4/`).

| Preset | Menu Name (`kModels`) | Backend | Weight Set | Target GPUs | Assets Used |
| --- | --- | --- | --- | --- | --- |
| `0` | Automatic | `Nvidia` | — | RTX 50* | `nvngx_dlssnr.dll` |
| `1` | FP8 Original | `Nvidia` | — | RTX 50* | `nvngx_dlssnr.dll` (Model A) |
| `2` | FP8 Optimized | `Nvidia` | — | RTX 50* | `nvngx_dlssnr.dll` (Model B) |
| `23` | FP8 2xPass-in-one | `Fp8` (or `Host` in standalone) | `fp8_set5` | RTX 40, 50 | `nvngx_dlssnr.dll` + `fp8/fp8_set5.{txt,bin}` |
| `24` | FP8 3xPass-in-one | `Fp8` (or `Host` in standalone) | `fp8_set6` | RTX 40, 50 | `nvngx_dlssnr.dll` + `fp8/fp8_set6.{txt,bin}` |
| `25` | INT8 Original | `Host` (`NrHost` / `VulkanHost`) | `int8_set1` | RTX 30, 40, 50 | `int8/` (`modelA_i8.plan`, `int8_set1.{txt,bin}`, cubins) |
| `26` | INT8 2xPass-in-one | `Host` (`NrHost` / `VulkanHost`) | `int8_set2` | RTX 30, 40, 50 | `int8/` (`int8_set2.{txt,bin}`) |
| `27` | INT8 Original - Alternate training | `Host` (`NrHost` / `VulkanHost`) | `int8_set3` | RTX 30, 40, 50 | `int8/` (`int8_set3.{txt,bin}`) |
| `28` | INT8 2xPass-in-one - Alternate training | `Host` (`NrHost` / `VulkanHost`) | `int8_set4` | RTX 30, 40, 50 | `int8/` (`int8_set4.{txt,bin}`) |
| `4` | NVFP4 Original | `Nvfp4` (`NrHost` / `VulkanHost`) | `0` (trained) | RTX 50 | `host4/` + `swin4/` + `split4/` + `vit4/` + `modelA/` + `ffn_v2.cubin` |
| `21` | NVFP4 2xPass-in-one | `Nvfp4` (`NrHost` / `VulkanHost`) | `10` | RTX 50 | Same + `*_set10.*` + `net4_set10.txt` |
| `22` | NVFP4 3xPass-in-one | `Nvfp4` (`NrHost` / `VulkanHost`) | `11` | RTX 50 | Same + `*_set11.*` + `net4_set11.txt` |

Notes:
- Legacy preset aliases normalized by `DlssNr::Nvfp4::Current()`: `15 -> 22` (set 12), `16 -> 21` (set 13), `17/19 -> 23` (fp8 sets 1/3), `18/20 -> 24` (fp8 sets 2/4). Presets `5..14` were removed and are explicitly refused.
- `*` RTX 20/30/40 can run NVIDIA compatibility DLLs on D3D12 via `DlssNr_CompatibilityRuntime` (see `docs/NR-DIRECT-RUNTIME.md`); standalone also supports `NR_HOST=1` for FP8 on RTX 30/40.
- `host4/` holds `modelA_fp8.plan`, `amp_helpers_base.sm120.cubin`, `amp_prepost_{pre,post}.sm120.cubin`, `amp_fused_{32,64}_*.sm120.cubin`, `amp_vit_base.sm120.cubin`, and manifests for the non-4-bit launches of NVFP4 passes.

---

## 3. Custom CUDA Kernel Suites & Source Locations

> **CRITICAL:** Many active INT8 and bottleneck kernel sources live under **git-ignored** `standalone/NrCapture/out-model-map/nvfp4-20261113/v2/` (`build/i8src/` and `collab/claude/bn/`). Do not assume `standalone/NrCapture/nvfp4/kernels/` contains the INT8 sources.

### A. INT8 Kernel Suite (git-ignored under `standalone/NrCapture/out-model-map/nvfp4-20261113/v2/`)
- **Fused Swin & Pre/Post (`v2/build/i8src/`):**
  - `v2/build/i8src/amp_fi8s.cu` — Width-32 INT8/FP16 hybrid fused Swin block.
  - `v2/build/i8src/amp_fi8t.cu` — Widths 64/128/256 tile-warp INT8/FP16 fused Swin blocks.
  - `v2/build/i8src/amp_fi8_core.cuh` — Shared Swin parameter block, record offsets, INT8/FP16 helpers, `amp_prepare_fi8`.
  - `v2/build/i8src/amp_prepost_i8.cu` — INT8 input/output pre/post blocks (`i8_prepost_pre_x`, `i8_prepost_post_n`).
- **Bottleneck Split-512 & ViT (`v2/collab/claude/bn/`):**
  - `v2/collab/claude/bn/bn_split.cu` — Split-512 Swin FFWD/QKV/projection & decoder-input upsample (`bn_split.{sm86,sm120}.cubin`).
  - `v2/collab/claude/bn/amp_split_int8.cuh` — INT8 split projections (`amp_i8_proj`, `amp_i8_ffwd_proj`, `amp_i8_final_head`).
  - `v2/collab/claude/bn/amp_split_qkv_pair.cuh` — Paired INT8 split QKV + attention.
  - `v2/collab/claude/bn/bn_vit.cu` — ViT QKV, attention, FFN expand/contract, `i8_clear` (`bn_vit.{sm86,sm120}.cubin`).
  - `v2/collab/claude/bn/vit_columns15.cuh` — ViT FFN contraction & column projections.
  - `v2/collab/claude/bn/vit_gemm15.cuh` — Int32-accumulating ViT GEMM core.
  - `v2/collab/claude/bn/bytes15.cuh` — FP16-pair epilogues for signed INT8 matrix products.
- **Shared host helpers (tracked):** `standalone/NrCapture/nvfp4/kernels/amp_helpers.cu` (`amp_clear`, `amp_copy`, `amp_grade`).
- **Build & staging drivers:** `v2/collab/claude/i8_bn.py` (`build`, `plan`), `v2/collab/claude/i8_host.py` (`stage`), `v2/i8_build.py`, `v2/i8_prepost_build.py`, `v2/i8_ffwd_build.py`, `v2/i8_vit_build.py`.

### B. `host4` & Ampere FP16/FP8 Suite (tracked in `standalone/NrCapture/nvfp4/kernels/`)
- `standalone/NrCapture/nvfp4/kernels/amp_common.cuh` — Shared `sm_86`-legal FP16/E4M3 helpers; compile with `-DNR_NATIVE_FP8=1` on `sm_120` for `host4/` to emit hardware E4M3 conversion and MMA instructions.
- `standalone/NrCapture/nvfp4/kernels/amp_fused.cu` — Fused Swin blocks (widths 32/64/128/256; 5 variants each).
- `standalone/NrCapture/nvfp4/kernels/amp_prepost.cu` — Input/output pre/post blocks (uses `NR_NATIVE_FP8=1` on `sm_120`).
- `standalone/NrCapture/nvfp4/kernels/amp_helpers.cu` — Host flag clear, input copy, and Natural/Cinematic colour grading.
- `standalone/NrCapture/nvfp4/kernels/amp_split.cu`, `amp_vit.cu` — Ampere FP16 split-512 and ViT kernels.

### C. NVFP4 4-Bit Suite (tracked in `standalone/NrCapture/nvfp4/kernels/`, target `sm_120a`)
- `standalone/NrCapture/nvfp4/kernels/swin4_once.cu` — Two-window width-256 fused Swin (`-DONCE_W2H=1`, 512 threads, byte-identical to `swin4.cu`).
- `standalone/NrCapture/nvfp4/kernels/swin4.cu` — Standard 4-bit fused Swin (`-DHEADS=1|2|4|8`, 5 variants).
- `standalone/NrCapture/nvfp4/kernels/split4.cu` — 4-bit split-512 Swin & decoder-input projection (`-DKIND=1..6`).
- `standalone/NrCapture/nvfp4/kernels/vit4.cu` — 4-bit ViT QKV, attention, and projection (one module, 3 entries).
- `standalone/NrCapture/nvfp4/kernels/ffn_v2.cu` — 4-bit ViT FFN triple (pack, expand, contract -> `ffn_v2.cubin`).
- `standalone/NrCapture/nvfp4/kernels/prepost4.cu` — 4-bit input/output blocks (`-DBLOCK=1|2`; generated by `v2/prepost_make_cu.py` from `v2/prepost4_template.cu`).
- `standalone/NrCapture/nvfp4/kernels/vit_pool.cu` — ViT 2D-to-1D / 1D-to-2D repacks.

### Target Architectures
| Arch | Used For | Notes |
| --- | --- | --- |
| `sm_86` | RTX 30 (Ampere) & RTX 40 (Ada) | Default binary loaded by `NrHost` and `VulkanHost` on both Ampere (8.6) and Ada (8.9). Enforced by `v2/amp_legal.py`. |
| `sm_89` | RTX 40 (Ada) optional override | Supported by `NrHost`/`NrHostPlan` (`NR_HOST_CODE=sm89` -> `.sm89.cubin`); shipped packs currently run `.sm86.cubin` on Ada. |
| `sm_120` | RTX 50 (Blackwell) INT8 & `host4` | **Not** `sm_120a` — keeps Ampere/INT8 sources free of arch-accelerated Blackwell-only opcodes (except opt-in `NR_NATIVE_FP8=1` in `host4`). |
| `sm_120a` | RTX 50 (Blackwell) NVFP4 4-bit | Required for block-scaled FP4 tensor-core MMA (`mma.sync ... kind::mxf4nvf4.block_scale.scale_vec::4X`). |

---

## 4. Toolchain, Build, Test & Benchmark Workflows

### Python & Offline NVRTC Compiler
- **Python CUDA venv:** `standalone/NrCapture/out-model-map/function-map/venv-cuda/Scripts/python.exe -I` (use `-I` isolated mode).
- **Offline CPU-only NVRTC/nvJitLink:** `standalone/NrCapture/out-model-map/nvfp4-20261113/toolchain/nvrtc_tool.py`
  - Uses PyTorch cu130 DLLs (`nvrtc64_130_0.dll`, `nvJitLink_130_0.dll`), preloads inert `toolchain/guard/nvcuda.dll`, passes `--no-cache` + `CUDA_CACHE_DISABLE=1`, and asserts `'cuInit_calls_on_stub': 0` with zero GPU driver modules loaded.
- **Ampere legality checker:** `PY -I v2/amp_legal.py [filter] [-j 6]` (builds `sm_86` + `sm_120` with `--fmad=false`, checks `.target`, forbidden opcodes, regs `<= 255`, static smem `<= 48 KB`, spills).
- **Kernel micro-lab:** `v2/lab.py` drives `NrKernelLab.exe` via `lab.compile_kernel()`, `lab.Job`, and `lab.gpu_lock()`.

> **Binary path gotcha:** The latest standalone build lives in `standalone/NrCapture/out-current/Release/` (`NrCaptureCheck.exe`, `NrKernelLab.exe`, `NrModelProbe.exe`, `display_filter.exe`). However, `v2/host_check.py` defaults to `out-host/Release/NrCaptureCheck.exe` (override with `NR_CHECK_EXE`), and `v2/lab.py` / `v2/bench_native.py` default to `out-perf/Release/`. Rebuild the target folder or set `NR_CHECK_EXE` explicitly before testing C++ changes.

### C++ Build & Packaging Commands
```powershell
# OptiScaler.dll (Release x64; run from VS x64 Developer Shell or locate MSBuild via vswhere)
MSBuild.exe OptiScaler.sln /p:Configuration=Release /p:Platform=x64 /p:PostBuildEventUseInBuild=false /v:minimal /m

# Release package zip (builds DLL unless -SkipBuild; stages assets from v2/assets/ship-public by default)
powershell -File package_release.ps1 -Version <tag> [-SkipBuild] [-EnableRtx40Mfg] [-Nvfp4Assets <path>]

# Standalone NrCapture (display_filter.exe, NrCaptureCheck.exe, NrKernelLab.exe, NrModelProbe.exe)
powershell -File standalone/NrCapture/build.ps1 -BuildDirectory standalone/NrCapture/out-current
```

### Tests & Benchmarks
```powershell
# Prerelease C++/WARP/shader smoke suite (from VS x64 Developer Shell; no game or NVIDIA NR DLL needed)
powershell -File tests/run_nr_prerelease.ps1

# Native Vulkan custom host smoke (run after Release x64 build, from VS x64 Developer Shell)
powershell -File tests/run_nr_vulkan_host.ps1 -Assets standalone/NrCapture/out-model-map/nvfp4-20261113/v2/assets/ship-public -Preset 25,26
```

From `standalone/NrCapture/out-model-map/nvfp4-20261113/v2/` (with `$PY = "..\..\function-map\venv-cuda\Scripts\python.exe"`):
```powershell
# Point host_check.py / host_time.py at the newest NrCaptureCheck.exe
$env:NR_CHECK_EXE = (Resolve-Path "..\..\..\out-current\Release\NrCaptureCheck.exe").Path

# Custom host correctness vs FP8 reference (history enabled; --kernels loopback verifies host against NVIDIA cubins)
& $PY -I host_check.py <tag> --kernels <folder[@code];...> --plan <plan> --host-records <records> --frame portrait1440 --frames 12

# Interleaved per-launch GPU timing (--barriers all = isolated per-launch; --barriers plan = real overlapping pass)
# Use --frames 40 --skip 32 for steady-state GPU clocks
& $PY -I host_time.py <tag> --sets ours=<folder>@sm120|plan=<plan>|records=<rec>,nvidia=loopback --frame wow95 --frames 40 --skip 32 --rounds 3 --barriers plan

# Multi-regime quality matrix (first frame + 26th frame with history across default/user/odd/usermv)
& $PY -I regime_matrix.py <tag> "<mode1>" "<mode2>"

# Whole-pass NrModelProbe timing (interleaved; warm up clocks with 300+300)
$env:NR_PROBE_WARMUP="300"; $env:NR_PROBE_TIMED="300"
& $PY -I bench_native.py 3109 3840 2160 1 2 <tag> fp8 "net:split=all:vit=qkv+projection:widths=12:ffn=1"
```

### Key Environment Variables
| Variable | Purpose |
| --- | --- |
| `NR_HOST` | `1` force own pass host, `0` off; unset auto-enables on RTX 30/40 where NVIDIA's runtime refuses the GPU. |
| `NR_HOST_ASSETS` | Semicolon-separated kernel folder(s) for `NrHost`, each optionally suffixed `@sm86`/`@sm89`/`@sm120`/`@sm86ptx`/`@nvidia`. |
| `NR_HOST_PLAN` | Path to `.plan` file (default `<exe>/nvfp4/host/modelA_fp8.plan`). |
| `NR_HOST_CODE` | Default architecture code override (`sm86`, `sm89`, `sm120`, or lab `sm86ptx`, `nvidia`; INT8 allows `sm86`/`sm120`). |
| `NR_HOST_TIMING` | Output CSV path for per-launch GPU timestamp microseconds (lab). |
| `NR_HOST_BARRIERS` | `all` inserts a UAV barrier before every launch (isolated timing/debug); `inferred` uses plan barriers. |
| `NR_HOST_LAB` | `1` permits lab-only codes (`sm86ptx`, `nvidia`). Also see `NR_HOST_TRACE`, `NR_HOST_TRACE_RUNTIME`, `NR_HOST_REPORT`. |
| `NR_INT8_ASSETS` | Override folder for standalone INT8 `int8/` assets. |
| `NR_NVFP4_ASSETS` | Override root folder for `nvfp4/` assets (standalone & tests). |
| `NR_SWIN4_ASSETS` | Override folder for `swin4/` assets (`NrModelProbe` / standalone). |
| `NR_NET4_ASSETS` | Override root folder containing `split4/`, `vit4/`, `prepost4/` (`NrModelProbe` / standalone). |
| `NR_FP8_ASSETS` | Override folder containing `fp8_set<n>.{txt,bin}`. |
| `NR_CHECK_EXE` | Overrides `NrCaptureCheck.exe` path used by `host_check.py` and `host_time.py` (set to `out-current/Release/NrCaptureCheck.exe`). |
| `NR_STUDENT_CHECK_HISTORY` | `1` keeps temporal history across frames in `NrCaptureCheck --student-check` (required for realistic evaluation). |

---

## 5. Critical GPU Safety & Correctness Invariants

Breaking the first three rules causes D3D12 device removal or a Windows 2 s TDR GPU reset across the entire system:

1. **Every flag/producer wait must be bounded (`WAIT_BUDGET_NS`):** Custom kernels polling memory flags must time out in ~30–80 ms (`v2/test_timeout.py`), well under Windows' 2 s TDR. Give in-flight async copies a separate, larger bound (never share the producer-flag budget). Never swallow/drop a producer launch while letting an NVIDIA runtime consumer launch run — runtime waits are unbounded and will hang the GPU.
2. **Shared memory caps:**
   - **Dynamic shared memory <= `101,376` B (99 KB) per CTA** (`NrHostPlan::kMaxShared`, `amp_legal.py::MAX_DYNAMIC_SHARED`). Exceeding removes the device.
   - **Static shared memory <= `48` KB (`49,152` B) per CTA** for `sm_86` (RTX 30/40) compatibility.
3. **Register file cap:** `threads_per_CTA * registers_per_thread <= 65,536` per SM, and `<= 255` registers/thread. Larger CTAs fail/remove the device at launch.
4. **64-bit raw texture handles (`tex`):** CUDA-on-D3D12 (and Vulkan `use64bitTexturing`) packs texture index (low 32) + sampler index (high 32) in a 64-bit handle. Every kernel using `tex` **must** compile with `--ptxas-options=--set-texmode-raw=true` (nvJitLink: `-Xptxas=--set-texmode-raw -Xptxas=true`) and pass `v2/tex_handles.py <cubin> <entry>`. Without it, plain CUDA tests pass while real D3D12/Vulkan runs silently fetch `(0,0)` on every pixel.
5. **`sm_86` PTX legality:** Always validate Ampere/INT8 kernels with `v2/amp_legal.py` (verifies `.target sm_86`, forbids FP8/FP4/TMA/wgmma/sm_90 vector atomics/`mbarrier.try_wait`/`elect.sync`/etc., checks regs/smem/spills). Always pass `--fmad=false` when building kernels whose FMA placement is explicit.
6. **Serialize GPU access with `lab.gpu_lock()`:** Every GPU benchmark, `NrKernelLab` run, `NrCaptureCheck` run, or trainer must acquire `v2/work/gpu.lock` via `lab.gpu_lock()` (OS byte-range lock, auto-released on crash) to keep timings clean and faults attributable.
7. **Timing noise & clock warm-up:** An idle GPU sits in low clock states, reading 13–20% slow for the first ~16–60 evaluations. Always warm up clocks (`host_time.py --frames 40 --skip 32`, `bench_native.py` with `NR_PROBE_WARMUP=300 NR_PROBE_TIMED=300`), interleave A/B rounds, and ensure no other GPU apps/trainers are running.
8. **No silent fallback & strict temporal validation:** Custom hosts and replacement layers must fail visibly rather than silently running NVIDIA's weights or mixing two models in one pass. Never judge trained/quantized weights on first-frame default controls alone — always verify 26th-frame temporal history and Cinematic/Natural/motion regimes (`regime_matrix.py`, `NR_STUDENT_CHECK_HISTORY=1`).
9. **GPU resource retirement:** Never destroy buffers, hosts, or uploaded weight sets while recorded command lists may still execute (`DlssNr_GpuLifetime`, `NrWeightUpload`, `NrPassBorrow::TakeRetired`, `NrNvfp4::RetireIdle`/`FreeRetired`).

---

## 6. Key Reference Docs & Prior Reviews

- `standalone/NrCapture/nvfp4/README.md` — Deep guide to NVFP4 layers (`NrFfnV2`, `NrSwin4`, `NrNet4`), trained weights, student sets, 64-bit texture handles, safety rules, and bandwidth/latency floors.
- `standalone/NrCapture/out-model-map/nvfp4-20261113/v2/collab/neon/REVIEW-16.md` — Detailed `sm_86` & RTX 5090 INT8 kernel audit (ELF/SASS/spill findings and ranked optimization plan across `amp_fi8s`, `amp_fi8t`, `amp_prepost_i8`, `bn_split`, `bn_vit`).
- `docs/NR-VULKAN.md` — Native Vulkan NR architecture, independent INT8/NVFP4 hosts, and FP8 Vulkan hook.
- `docs/NR-DIRECT-RUNTIME.md` — Direct compatibility runtime loader for RTX 20/30/40 without hash allowlists.
- `docs/NR-GPU-RETIREMENT.md` — Command-list lifetime tracking, reentrant teardown safety, and concurrent reset locking.
- `docs/NR-COMPATIBILITY.md`, `docs/NR-FINISHED-BRIDGES.md`, `docs/NR-RESTRICTION-AUDIT.md`, `docs/NR-INITIALIZATION-DIAGNOSTICS.md`, `docs/NR-MOTION-METADATA.md`, `docs/NR-PIPELINE-UI.md`, `docs/NR-UPSTREAM-REVIEW.md` — Supporting NR design and diagnostic references.
