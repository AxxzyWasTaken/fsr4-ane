# OptiScaler FSR 4-ANE Integration — Build & Cross-Compilation Notes

## Can OptiScaler Cross-Compile with MinGW / Host Clang Here?

**No — not with stock MinGW or bare host Linux Clang.** Direct inspection of `OptiScaler/OptiScaler.sln` and `OptiScaler/OptiScaler/OptiScaler.vcxproj` confirms:

1. **Build system:** Visual Studio 2022 MSBuild (`PlatformToolset = v143`, `WindowsTargetPlatformVersion = 10.0`, C++23 `/std:c++latest`, precompiled header `pch.h`, `Source.def` module exports, and PowerShell pre/post-build scripts). There is no CMakeLists.txt or Meson build.
2. **MSVC-ABI static libraries:** `OptiScaler.vcxproj` links prebuilt x64 MSVC `.lib` archives checked into the repository (`ffx_fsr2_api_x64.lib`, `ffx_fsr3_x64.lib`, `ffx_fsr3upscaler_x64.lib`, `ffx_frameinterpolation_x64.lib`, `freetype.lib`, Microsoft `detours`, `WindowsApp.lib`, `d3dcompiler.lib`, `bcrypt.lib`) with `/DELAYLOAD` (`vulkan-1.dll;dxgi.dll;d3d12.dll;D3DCOMPILER_47.dll`). MinGW's GNU/Itanium C++ ABI cannot link MSVC C++ `.lib` symbols cleanly.
3. **MSVC & Win32 SDK extensions:** The codebase uses `MIDL_INTERFACE`, `__declspec(align(8))`, `Microsoft::WRL::ComPtr`, `_ReturnAddress()`, `sscanf_s`, and `d3dx12.h`.
4. **Local container toolchain status:** This Debian 13 x86_64 container has host `clang++`, `cmake`, `ninja`, and `glslangValidator`, with neither `x86_64-w64-mingw32-*` nor a Windows SDK sysroot installed.

## Exact Build Setups Required for Full `OptiScaler.dll`

### Option A — Native Windows Build (Official / Recommended)
1. Windows 10/11 x64 with **Visual Studio 2022 (`v143` C++ Desktop Workload)** + **Windows 10/11 SDK**.
2. Clone submodules: `git submodule update --init --recursive` (pulls `FidelityFX-SDK`, `simpleini`, `spdlog`, `unordered_dense`, `magic_enum`, `xess`, `nvapi`, `Vulkan-Headers`).
3. Copy `optiscaler-patch/fsr4/*` into `OptiScaler/OptiScaler/fsr4/` and `optiscaler-patch/shaders/fsr4_ane/*` into `OptiScaler/OptiScaler/shaders/fsr4_ane/`.
4. Apply `optiscaler-patch/patches/optiscaler-fsr4-ane-integration.patch` and add the new `.h`/`.cpp` entries (and `bcrypt.lib` in `AdditionalDependencies`) to `OptiScaler.vcxproj`.
5. (Optional) Precompile the sentinel shader with OptiScaler's bundled `fxc.exe`:
   ```bat
   OptiScaler\shaders\shader_tools\build_precompiled_shader_fxc.bat fsr4_ane_sentinel
   ```
   (Not strictly required: `FSR4AneSentinel_Dx12` falls back cleanly to runtime `D3DCompile` via `FSR4AneSentinel_Common.h`.)
6. Build `Release|x64` in MSBuild / Visual Studio (`msbuild OptiScaler.sln /p:Configuration=Release /p:Platform=x64`).

### Option B — Linux Cross-Compile via `clang-cl` + `lld-link` + `xwin` (MSVC-Compatible ABI)
If building `OptiScaler.dll` headless on Linux is desired later:
1. Install `clang`, `lld`, `llvm`, and fetch Windows 10/11 CRT + SDK headers/libs using [`xwin`](https://github.com/Jake-Shadle/xwin) (`xwin --accept-license splat --output ~/.cache/xwin`).
2. Compile with `clang-cl --target=x86_64-pc-windows-msvc /std:c++latest /EHsc /MD /imsvc ~/.cache/xwin/crt/include /imsvc ~/.cache/xwin/sdk/include/{ucrt,um,shared}` and link with `lld-link /DEF:Source.def /DLL /DELAYLOAD:...` against `OptiScaler/library/*/*.lib` + `~/.cache/xwin/{crt,sdk}/lib/x86_64`.

## Local Linux Verification Included Here

1. **C++20 ABI & State-Machine Unit Tests:**
   ```bash
   clang++ -std=c++20 -Wall -Wextra -Werror optiscaler-patch/tests/test_fsr4_ane_state.cpp -o /tmp/test_fsr4_ane_state && /tmp/test_fsr4_ane_state
   ```
2. **HLSL Sentinel Shader Syntax & SPIR-V Validation:**
   ```bash
   glslangValidator -D -e CSMain -S comp optiscaler-patch/shaders/fsr4_ane/fsr4_ane_sentinel.hlsl
   ```
3. **Unified Patch Dry-Run Check:**
   ```bash
   git -C OptiScaler apply --check ../optiscaler-patch/patches/optiscaler-fsr4-ane-integration.patch
   ```
