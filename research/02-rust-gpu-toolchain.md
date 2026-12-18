# 02 — Rust GPU toolchain for a single RX 7900 XTX (gfx1100) inference engine

Desk research, written 2026-12-04. No GPU workloads were run and nothing was installed.

Evidence tags used throughout:

- **[L]** verified locally on this machine today (read-only commands: `pacman -Q`, `vulkaninfo`, sysfs, header greps, `llvm-mc` assembling to stdout).
- **[S]** stated by a cited source (date/version given). Not re-measured here.
- **[D]** derived by me from cited numbers (arithmetic shown).
- **[U]** unverified: my inference, recollection, or a claim whose source gives no methodology. Treat as a hypothesis.

---

## 0. Bottom line

1. **Primary backend: hand-written HIP C++ kernels, precompiled to gfx1100 code objects, loaded with `hipModuleLoadData` and launched with `hipModuleLaunchKernel` from Rust through a thin FFI layer we own.** Every AMD-specialised engine found (hipEngine, hipfire, Talus) uses this kernel layer, and it is the only route to the full RDNA3 instruction set (WMMA iu4/iu8/f16/bf16, `v_dot8_i32_iu4`, inline control of LDS/VGPR/occupancy).
2. **Fallback and mandatory spike competitor: Vulkan compute on RADV via `ash` + GLSL.** The evidence against HIP is real: on this exact card llama.cpp's Vulkan backend decodes about 20% faster than its HIP backend, HIP is wave32-only, and a pre-recorded Vulkan command buffer gives "one submission per token" for free. The question is not settled by published data; a 1–2 day spike (section 8) settles it.
3. **Not recommended for the hot path:** CubeCL/Burn, wgpu/WGSL, rust-gpu, Rust `std::offload`, OpenCL, SYCL. Reasons in section 2.
4. **The task brief's "ROCm 7.x" is out of date.** This machine has ROCm **10.1.0** (HIP runtime **7.16.0**) [L]; ROCm 10.2.0 (HIP 7.17.0) was released 2026-11-18 [S]. The "7.x" number is now the HIP version, not the ROCm version.

The biggest risks are listed in section 9.

---

## 1. What is installed here [L]

| Item | Version / fact |
|---|---|
| ROCm | 10.1.0 in `/opt/rocm` (Arch `extra`): `hip-runtime-amd 10.1-2`, `rocm-llvm 2:10.1-4`, `rocblas 10.1-2`, `hipblas 10.1-1`, `rocwmma 10.1-1`, `rocm-opencl-runtime 10.1-1`, roctracer libs |
| HIP | `hipconfig`: `7.16.0-0000000` (note the all-zero patch field, see 2.1) |
| ROCm compiler | AMD clang 24.0.0git, targets include `amdgcn`; `llvm-mc`, `llvm-objdump`, `llvm-readelf`, `clang-offload-bundler` present in `/opt/rocm/lib/llvm/bin` |
| Not installed (available in `extra`) | `rocprofiler-sdk 10.1-3` (provides `rocprofv3`), `hipblaslt 10.1-1`, `miopen-hip 10.1-1`, `amdgpu_top 0.11.5-1`, `renderdoc 1.46-1` |
| Mesa / RADV | 26.2.7, device API 1.4.354, conformance 1.4.5.3, device `AMD Radeon RX 7900 XTX (RADV NAVI31)` |
| Shader tools | `glslang 1:1.4.363.0-1`, `shaderc 2026.4-1`, `spirv-tools 1:1.4.363.0-1`. No `slangc` (the Arch `slang 2.3.3` package is the unrelated S-Lang library) |
| Rust | rustc/cargo 1.99.1 stable. `rustc --print target-list` includes `amdgcn-amd-amdhsa` and `nvptx64-nvidia-cuda` |
| Host | Ryzen 9 7950X, 64 GB RAM, kernel 7.3.4, THP = `always`, a Wayland compositor |
| Monitoring | `radeontop 1.4`, `nvtop 3.4.0`, `lact 0.10.1` |

Machine-state observations that affect the project [L]:

- **Both displays are connected to the 7900 XTX** (`card1`). The Raphael iGPU (`card0`) has nothing connected. The compositor therefore shares the compute GPU.
- **CPU-visible VRAM is only 1 GiB** (`mem_info_vis_vram_total` = 1 GiB; PCI Region 0 size 1G). With full Resizable BAR this would be the whole 24 GB. Worth checking the UEFI settings (Above 4G Decoding / Re-Size BAR). Effect: RADV's host-visible device-local heap is 1024 MiB, so bulk weight upload must go through staging copies. This does not limit decode speed [U].
- `power_dpm_force_performance_level` on the card is currently **`high`**, not `auto`. Published results on whether this helps are contradictory (section 4.6).
- VRAM was almost full when checked (24.65 of 25.75 GB used; RADV heap budget 115 MiB). The spike needs the card emptied first.
- The model on disk is `Qwen4-35B-A3B-UD-IQ4_XS`, split in two shards, `general.architecture = qwen4exp`, 41 blocks, 256 experts with 8 used, embedding 2048, and `nextn_predict_layers = 1` (an MTP head is present).

---

## 2. Backend options, state in late 2026

### 2.1 HIP kernels in C++, driven from Rust via FFI — **recommended primary**

**Maturity on RDNA3.** gfx1100 (RX 7900 XTX/XT/GRE, W7900/W7800) is in the supported-GPU tables of ROCm 10.1.0 (2026-10-05) and 10.2.0 (2026-11-18) [S: [10.1 notes](https://rocm.docs.amd.com/en/docs-10.1.0/about/release-notes.html), [10.2 notes](https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html)]. Official OS support is Ubuntu/RHEL; Arch packages are community builds. Neither release lists a HIP known issue specific to gfx1100.

**How to build and load kernels.** Two patterns:

| | A. Precompiled code object + module API (**recommended**) | B. Static C++ library via `cc`/`cmake` crate |
|---|---|---|
| Build | `build.rs` runs ROCm clang on each `.hip` file and emits a `.hsaco` | `hipcc` compiles host+device "fat" objects, linked into the Rust binary |
| Load | `include_bytes!` or read from disk → `hipModuleLoadData` → `hipModuleGetFunction` | Kernels registered at process start by generated C++ constructors |
| Launch | `hipModuleLaunchKernel(f, gx,gy,gz, bx,by,bz, shmem, stream, void** args, extra)` | C++ wrapper calls `hipLaunchKernelGGL`; Rust calls the wrapper |
| Pros | No C++ host code, hot-reload of kernels, per-kernel flags, kernels cacheable by hash, exactly what hipfire ships | Type-checked launch sites in C++, simplest first kernel |
| Cons | Argument marshalling is manual and unchecked (must be wrapped) | Whole build depends on hipcc; C++ shim grows with every kernel; no hot reload |

All of these functions exist in the local HIP 7.16 headers: `hipModuleLoadData`, `hipModuleLoadDataEx`, `hipModuleGetFunction`, `hipModuleLaunchKernel`, `hipExtModuleLaunchKernel` (adds start/stop events for timing), `hipGraphCreate`/`hipGraphInstantiate`/`hipGraphLaunch`, `hipStreamBeginCapture`, `hipGraphExecKernelNodeSetParams`, `hipHostMalloc`, `hipMemcpyAsync`, `hipExtStreamCreateWithCUMask`, `hipMemAddressReserve`/`hipMemMap`, `hipLaunchCooperativeKernel`, `hipMemGetHandleForAddressRange` [L].

hipfire's documented compile recipe (v0.4.x, 2026) is `hipcc --genco --offload-arch=<arch> -O3 --no-offload-compress -fuse-cuid=none -mcode-object-version=6` plus per-kernel flags, with objects cached under a content hash and SHA-256 verified before load [S: [hipfire ARCHITECTURE.md](https://raw.githubusercontent.com/warpfront/hipfire/master/docs/ARCHITECTURE.md)]. hipEngine uses three flag profiles: `decode` = `-mllvm -amdgpu-unroll-threshold-local=600 -mcumode`, `prefill` = unroll flag only, `baseline` = none, and reports that `-mcumode` helps some kernels and hurts others [S: [hipEngine PLAN.md](https://raw.githubusercontent.com/shisa-ai/hipEngine/main/docs/PLAN.md), [KERNELS.md](https://raw.githubusercontent.com/shisa-ai/hipEngine/main/docs/KERNELS.md)]. Kernels must be declared `extern "C"` so `hipModuleGetFunction` finds an unmangled name [U, standard practice].

**Rust crates for the HIP runtime.**

| Crate | State (as found 2026-12-04) | Verdict |
|---|---|---|
| [`cubecl-hip-sys`](https://lib.rs/crates/cubecl-hip-sys) | 7.14.6085002, released 2026-11-18. Bindgen output for `amdhip64` + `hiprtc`, loads via `libloading ^0.8`. Feature list ends at `hip_60850` (ROCm 7.14). No feature for HIP 7.16/7.17 (ROCm 10.x) listed | Usable as reference. On this machine `hipconfig` reports patch `0000000`, so its version auto-detection will probably not match any feature [U] |
| [`hip-runtime-sys`](https://lib.rs/crates/hip-runtime-sys) | Last release about 898 days before the search (mid-2024) | Stale |
| `oxicuda-rocm`, `ironaccelerator-rocm-sys` | Exist on crates.io; `oxicuda-rocm` loads `libamdhip64.so` at runtime via libloading | Not evaluated; unverified quality |
| hipfire's `hip-bridge` | "dlopen HIP FFI (libamdhip64); VMM arenas" inside the hipfire workspace (Apache-2.0) | Best design reference; not a published general crate [U] |

No source found describes a HIP equivalent of `cudarc` (a mature safe wrapper). **Recommendation: write our own `hip-sys` module** — roughly 40 `extern "C"` declarations (or `bindgen` over `/opt/rocm/include/hip/hip_runtime_api.h` at build time), loaded with `libloading` so the binary starts without ROCm for CPU-only tooling.

**Safe wrapping.**

- One dedicated GPU thread owns device, stream, modules and all device buffers; the async server talks to it over a channel. HIP's "current device" is per-thread state, so this removes a whole class of bugs.
- RAII types: `Module`, `Function<'m>`, `DeviceBuf<T>`, `PinnedBuf<T>`, `Stream`, `Event`.
- Each kernel gets a generated typed launcher: a `#[repr(C)]` argument struct mirrored by a C header that the `.hip` file includes, so Rust and C++ cannot disagree on layout. All `unsafe` stays inside that module.
- Bounds are checked on the host when buffers are bound, never in the kernel.

**Pros.** Full instruction-set access (section 4), `__launch_bounds__`, LDS and occupancy control, `rocprofv3`, rocBLAS/hipBLASLt on the same pointers, hipGraph, and (if ever needed) the PM4-replay technique both specialised engines use. Proven: the fastest published numbers on gfx1100 are HIP engines (section 6).

**Cons.** Wave32 only (section 4.2). ROCm's LLVM backend sometimes schedules worse than Mesa's ACO (section 3). ROCm version coupling, Arch packaging quirks, and a multi-GB dependency for end users.

### 2.2 Vulkan compute from Rust — **fallback, and the spike competitor**

**Rust API crates.**

| Crate | Version found | Notes |
|---|---|---|
| [`ash`](https://lib.rs/crates/ash) | 0.38.0+1.3.281, released 2024-04-01; still the newest on crates.io | Raw, zero-overhead. Headers 1.3.281 already contain everything needed here (cooperative matrix, integer dot product, BDA, subgroup size control, timeline semaphores, external memory host). **Recommended** |
| ash forks | `jay-ash` 0.3.0+1.4.344 (2026-03-02); `tracel-ash` 0.39.0+sdk1.4.131 (2026-02-04) | Only if a Vulkan 1.4-only struct is needed |
| `vulkano` | Not researched (no 2026 data found) | Safe wrapper adds validation on the dispatch path; not needed |
| [`wgpu`](https://lib.rs/crates/wgpu) | 30.0.2, released 2026-11-12 | See 2.2 "shader languages" and the rule-out below |

**What this card exposes through RADV 26.2.7** [L, from `vulkaninfo`]:

| Capability | Value |
|---|---|
| `shaderFloat16`, `shaderInt8`, `shaderInt16`, `shaderInt64`, `shaderFloat64` | all true |
| 8-bit and 16-bit storage buffer access | true |
| `VK_KHR_shader_integer_dot_product` | present; 8-bit unsigned, signed and mixed-sign all report **accelerated = true** |
| `VK_KHR_cooperative_matrix` | present (rev 2), feature `cooperativeMatrix = true`, compute stage only |
| `VK_KHR_shader_bfloat16`, `VK_EXT_shader_float8` | **absent** |
| Subgroups | `subgroupSize = 64`, min 32, max 64, `subgroupSizeControl = true` |
| Buffer device address | true (core 1.2) |
| `VK_EXT_descriptor_buffer`, `VK_EXT_shader_object`, `VK_KHR_pipeline_binary`, `VK_EXT_device_generated_commands` | present |
| `VK_EXT_external_memory_host` | present, 4 KiB import alignment |
| Timestamps | 64 valid bits on compute queues; `VK_KHR_calibrated_timestamps` present |
| Queues | 1 graphics+compute, **4 dedicated compute+transfer queues** |
| **`maxBufferSize`, `maxMemoryAllocationSize`** | **0xfffffffc (4 GiB − 4)** |
| `maxStorageBufferRange` | 4 GiB − 1 |
| `maxComputeSharedMemorySize` | 65,536 bytes |
| `maxComputeWorkGroupInvocations` / size | 1024 / 1024×1024×1024 |
| Memory heaps | 23.00 GiB device-local, 30.95 GiB system, 1024 MiB device-local host-visible |

Consequences:

- **Weights must be split across at least six allocations** (about 20 GB at under 4 GiB each). With buffer device address the shader holds 64-bit pointers, so each tensor can live in any chunk; no single tensor in this model approaches 4 GiB [D].
- Which cooperative-matrix component types and sizes RADV reports on gfx11 was **not verified**. Mesa 23.3 release notes introduce the extension for "RADV/GFX11+" [S: [Mesa 23.3.0 notes](https://docs.mesa3d.org/relnotes/23.3.0.html), 2023-11-29]; a third-party reference says RADV on RDNA4 reports 16×16×16 for FP16, BF16 and I8 [S: [zolotukhin.ai GPU reference](https://zolotukhin.ai/zinc/docs/amd-gpu-reference/), 2026-05-18]. On RDNA3 I expect f16 and 8-bit integer only, since the bfloat16 extension is absent here [U]. Enumerate with `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` in the spike.
- **4-bit WMMA (`iu4`) has no SPIR-V representation** and is reachable only from HIP [U, high confidence: SPIR-V has no 4-bit integer type].
- The same reference says `RADV_PERFTEST=bfloat16` enables BF16 on RDNA3, but that option is not in Mesa's current [environment-variable list](https://docs.mesa3d.org/envvars.html), which for compute lists `cswave32` (force wave32 for compute shaders) among others. Treat the BF16 flag as unverified.

**Shader languages.**

| Language | Toolchain here | fp16 | int8 dot | Coop matrix | Subgroups | BDA / 64-bit | Verdict |
|---|---|---|---|---|---|---|---|
| GLSL | glslang, shaderc installed [L] | yes | yes (`GL_EXT_integer_dot_product` [U: name from memory]) | yes (`GL_KHR_cooperative_matrix`, used by llama.cpp since [PR #10597](https://github.com/ggml-org/llama.cpp/pull/10597), Dec 2024) | yes | yes | **Use this.** Same language and compiler as the best-tuned existing RADV LLM shaders |
| Slang | Not installed. Upstream v2026.23.1 (2026-12-03) | yes | "generic builtin vector dot products" added in v2026.18.2; packed int8 form unverified | `CoopMat` exists (release notes v2026.18–20) | yes | pointers supported [U] | Viable later for generics/modules; no HIP target |
| WGSL (naga) | via wgpu | `f16` with feature | `dot4I8Packed` | **no** | yes | **no BDA**, WebGPU buffer limits | Rule out |
| rust-gpu | community project; maintainer presented a prototype direction at RustConf 2026 ([LWN, 2026-09-29](https://lwn.net/Articles/1095731/)) | no evidence of f16/coopmat support found | — | — | — | — | Rule out for hot kernels |

**Dispatch batching.** A `VkCommandBuffer` holding the whole token's dispatches can be recorded once and resubmitted every token, provided all per-token values (position, routed expert indices, sampling state) live in GPU buffers rather than push constants. That is one `vkQueueSubmit` and one fence per token. RADV translates commands to PM4 at record time, so this is structurally the same thing hipfire and hipEngine build by hand on top of ROCr ("retained PM4 replay", section 3) [U for the equivalence; hipfire's own notes mention a "historical RADV 1.14x result" as the baseline they chase]. Use narrow compute-to-compute buffer barriers only where a real dependency exists; one measurement on other hardware found 1.3–2.2 µs per dispatch with narrow barriers against 7.6–9 µs with `ALL_COMMANDS` barriers [S: [Halide PR #9677](https://github.com/halide/Halide/pull/9677), hardware not RADV].

**Pros.** ACO code generation, wave64 available and selectable per pipeline, no ROCm dependency, replayable command buffers, mature driver that is exercised daily by games.

**Cons.** 4 GiB buffers, no iu4 WMMA, no inline assembly, no direct control of VGPR count or occupancy, no vendor BLAS, coarser profiling of kernel internals, bf16 unavailable here.

### 2.3 CubeCL / Burn — rule out for the hot path

- Burn 0.21.0 was released 2026-05-07 and depends on `cubecl ^0.10.0`; `burn-rocm 0.21.0` documents a requirement of "ROCm 6.2.2 or a compatible version" [S: [Burn 0.21 blog](https://burn.dev/blog/release-0.21.0/), [docs.rs burn-rocm](https://docs.rs/crate/burn-rocm/0.21.0)].
- CubeCL's README states "CubeCL is currently in alpha" with breaking changes between minor versions. Its HIP runtime now lowers through LLVM to AMDGPU (with a `hip-cpp` alternative), and it has a `tile` DSL for tensor-core paths [S: [tracel-ai/cubecl](https://github.com/tracel-ai/cubecl), fetched 2026-12-04, no version shown].
- Kernels are written in a Rust subset (`#[cube]`). No way was found to emit specific instructions (`v_dot8_i32_iu4`, VOPD pairs), control LDS layout, or pin VGPR budgets. No benchmark against hand-written HIP was found [U: absence of evidence].
- Its bindings lag ROCm (2.1) and an issue records breakage on ROCm 7.1.1 [S: [cubecl #1147](https://github.com/tracel-ai/cubecl/issues/1147)].

Useful as reading material and as a source of bindings, not as the kernel layer.

### 2.4 OpenCL and SYCL — rule out

- Rusticl (Mesa 26.3-dev) ran at about 66% of ROCm 10's OpenCL across Phoronix's suite on Strix Halo (October 2026) [S: [Phoronix](https://www.phoronix.com/review/rocm-10-opencl-rusticl)]. ROCm's OpenCL shares HIP's compiler, so it offers nothing HIP lacks while losing HIP's tooling [U].
- AdaptiveCpp (SYCL) adds a JIT layer over HIP; no 2026 release information was found. No control advantage.

### 2.5 New in 2026

| Item | State | Use for us |
|---|---|---|
| **Rust `std::offload`** | Dev guide: "This feature is work-in-progress, and not ready for usage." Needs a custom `+offload` toolchain, `-Zoffload`, `-Zbuild-std=core`, target `amdgcn-amd-amdhsa`, several unstable features. An August 2026 paper reports results "generally competitive" with native HIP on MI250X [S: [rustc-dev-guide](https://rustc-dev-guide.rust-lang.org/offload/usage.html), [Phoronix summary](https://www.phoronix.com/news/LLVM-Offload-Rust-Performance)]. The brief's `core::intrinsics::offload` path was not found; the documented names are `#[offload_kernel]` and `core::offload::offload!` | Not now. Revisit in a year |
| **`amdgcn-amd-amdhsa` in stable rustc** | Listed by rustc 1.99.1 [L]; building for it still needs nightly `-Zbuild-std` [S] | Curiosity only |
| **Direct machine-code emission from Rust** | hipfire's `peacemaker-*` crates build RDNA kernels "directly, without hipcc" and ship them as embedded modules, keeping hipcc versions as test oracles [S: [hipfire README](https://github.com/warpfront/hipfire)] | Proof that it is possible; far too much work for a new project |
| **AMD HRX ("HIP Runtime eXtended") and Loom** | Early-access alternative HIP runtime with a C ABI, usable via `LD_PRELOAD` of its `libamdhip64.so`; "not an official component within the ROCm stack"; build options carry `IREE_` prefixes. Lemonade 11.9 ships an experimental llama.cpp HRX backend for gfx1100 and gfx1151. No latency or throughput numbers found [S: [hrx-system README](https://github.com/mjkvaak-amd/hrx-system), [Phoronix](https://www.phoronix.com/news/Lemonade-11.9-ROCm-HRX)] | Because it preloads under the HIP ABI, it can be tried under our FFI layer with no code change. Watch, do not depend |
| Slang → HIP | No such target found | — |
| ROCm 10.1 "kernel replay" | A `rocprofv3` profiling feature (beta), not a launch-overhead feature [S: 10.1 notes] | Profiling only |

---

## 3. Launch and dispatch overhead: the evidence

No source measures an empty-kernel launch on HIP and on RADV on the same RDNA3 card. What exists:

**HIP / ROCr**

| Claim | Source and caveat |
|---|---|
| "Kernel launch latency is ~3–5 µs each on ROCm" | [S] hipEngine PLAN.md (single developer, method not given) |
| llama.cpp's HIP backend issues about 1,600 dispatches per token for a 35B-A3B MoE | [S] hipEngine PLAN.md |
| hipfire's tuned tapes: 833 launches/token (Qwen3.6-35B-A3B), 973 (Qwen4 Flash-Next), 899 (27B dense) | [S] [hipfire REDLINE.md](https://raw.githubusercontent.com/warpfront/hipfire/master/docs/REDLINE.md), measured on gfx1201 |
| **Retained PM4 replay on gfx1100, Qwen3.6-35B-A3B MQ4R: 219.649 → 251.798 tok/s (×1.146)** | [S] hipfire REDLINE.md, "sealed fixture" |
| Same technique in hipEngine on gfx1100: 2.5–7.1% faster than hipGraph depending on concurrency | [S] hipEngine PLAN.md |
| hipGraph capture took one hipEngine chain from 6.511 to 11.515 tok/s; "ROCm graphs are weaker than CUDA graphs" | [S] hipEngine KERNELS.md / PLAN.md |
| Publishing one AQL packet per dispatch directly was performance-neutral against tuned hipGraph; only the single-PM4-buffer transport gained | [S] hipfire graft notes |
| HIP graphs cut MI300-class latency about 2× on short sequences | [S] [Spheron blog, 2026](https://www.spheron.network/blog/triton-on-amd-rocm-vs-nvidia-cuda-same-kernel-different-perf/), Triton-level, Instinct hardware |
| "Fixed GPU launch floor of roughly 35–36 µs at small sizes" | [S] [arXiv 2609.24628](https://arxiv.org/pdf/2609.24628); includes synchronisation, hardware not confirmed from the snippet |

Derived [D]: at 219.6 tok/s a token takes 4.55 ms, at 251.8 tok/s 3.97 ms. If the gfx1100 tape is near the 833 launches reported for gfx1201, replay saved about 0.58 ms per token, roughly **0.7 µs per launch**, and the *average launch including its work* lasts only about **4.8 µs**. At 2.66 GB of weights per token that is about 3 MB of weights per launch. Kernels this short are comparable in duration to the gap between them, so **fusing launches is worth more than making each launch cheaper**. This matches hipEngine's rule: no further dispatch work unless `rocprofv3` shows dispatch above about 3% of decode time.

**Vulkan**

| Claim | Source and caveat |
|---|---|
| RADV: 1–3 µs host recording per `vkCmdDispatch`, plus 5–20 µs GPU-side launch for LLM-sized dispatches | [S] [zolotukhin.ai blog, 2026-04-22](https://zolotukhin.ai/blog/2026-04-22-why-rdna4-prefill-wants-a-32-column-dmmv-before-a-gemm/), RDNA4, **no methodology** — weakest evidence |
| 3.1–3.4 µs per dispatch in a single pass of 2,000 dispatches; 5.9–16.4 µs when passes are short and 30,000 buffers are alive | [S] a wgpu fork PR, RTX 5090, not RADV |
| 24–36 µs per dispatch through WebGPU-on-Vulkan when issued sequentially; submission dominates, not barriers; "dispatch count, not kernel quality" is the bottleneck at batch 1 | [S] [arXiv 2608.08730](https://arxiv.org/abs/2608.08730), v3 2026-10-26 |
| llama.cpp Vulkan on RDNA4 reaches 71–81% of peak bandwidth on a dense 27B but only 56–61% on a 35B MoE; the author attributes the gap to dispatch overhead from expert routing | [S] [llama.cpp discussion #21043](https://github.com/ggml-org/llama.cpp/discussions/21043), R9700; the attribution is the author's hypothesis |

**HIP versus Vulkan on this card (whole-engine, not launch-only)**

- llama.cpp, RX 7900 XTX, same commit, flash attention on: Vulkan pp512 2415 / tg128 **176.7** t/s; ROCm pp512 3691 / tg128 **137.4** t/s. Vulkan decodes 20–22% faster, ROCm prefills faster [S: [llama.cpp issue #20934](https://github.com/ggml-org/llama.cpp/issues/20934), March 2026, ROCm 6.4.4–7.9].
- The maintainer's stated reasons: the HIP backend reuses CUDA-designed kernels; nobody tunes it for RDNA; "wave64 is not available through HIP, while Vulkan runs in wave64"; vendor BLAS is not tuned for RDNA. Launch overhead is not mentioned.
- A user who forced wave64 in HIP on a W7800 reported up to about 16% better tg128; the maintainer declined it because AMD does not support the flag (same issue, June 2026).
- hipEngine's notes: for small-K expert-down shapes "Vulkan's 64-thread wave64 shape beats HIP on W7900, and RADV/ACO schedules better than ROCm LLVM for that shape."

Conclusion: published data shows a **kernel-design and code-generation** gap in favour of RADV for the generic llama.cpp kernels, and a **launch-path** advantage that Vulkan gets structurally and HIP engines recover with PM4 replay. Neither tells us which wins for kernels we write ourselves. Hence the spike.

**Persistent kernel.** No source was found that ships a single long-lived polling kernel on RDNA. The nearest HIP facility is `hipLaunchCooperativeKernel` with cooperative-groups grid sync (headers present [L]); whether grid-wide sync works and what it costs on gfx1100 is unverified. With the desktop on the same GPU, a kernel that holds all CUs indefinitely is also a usability risk. Treat as an optional spike item, not a design assumption.

---

## 4. RDNA3 hardware facts for kernel design

### 4.1 Geometry and limits

| Fact | Value | Tag |
|---|---|---|
| Compute units | 96 (48 work-group processors of 2 CUs) | [S] [ROCm 10.2 GPU specs](https://rocm.docs.amd.com/en/docs-10.2.0/reference/gpu-specs.html) |
| Wavefront size | "32 or 64" in the spec table; HIP uses 32 | [S] |
| LDS | 128 KiB (spec table); Vulkan limit per workgroup 64 KiB | [S] / [L] |
| Caches | L0 vector 32 KiB, L0 scalar 16 KiB, L0 instruction 32 KiB, graphics L1 256 KiB, L2 6 MiB, Infinity Cache 96 MiB | [S] |
| Register files | VGPR 768 KiB, SGPR 32 KiB | [S] |
| Per-thread registers | 256 VGPR, 106 SGPR | [S] [HIP hardware features](https://rocm.docs.amd.com/projects/HIP/en/develop/reference/hardware_features.html) |
| Resident limits | 32 wavefronts and 1024 threads per CU; block ≤ 1024 threads | [S] |
| Occupancy | 768 KiB ÷ 4 B ÷ 32 lanes = 6,144 wave32 VGPRs per CU, i.e. 1,536 per SIMD if a CU has 4 SIMDs; hipfire uses "1536 VGPRs per SIMD, cap 16 waves/SIMD" | [D] / [S] |
| Clock | 2300 MHz game, 2500 MHz boost; local sysfs top state 2526 MHz | [S] / [L] |
| Memory | 24 GB GDDR6, 384-bit, 960 GB/s theoretical | [S] |

Practical reading: a kernel using up to 96 VGPRs keeps 16 waves per SIMD; hipEngine's WMMA tiles at 248 VGPRs or hipfire's at 178 drop to 6–8 [D]. Measure occupancy against bandwidth rather than assuming more waves are better; hipEngine found 128-thread blocks faster than 256 for one long kernel (5.58 ms against 7.93 ms) [S].

The W7900 used in most hipEngine tables has slower memory (hipEngine cites 864 GB/s) than the RX 7900 XTX (960 GB/s), so bandwidth-bound W7900 numbers understate this card by up to about 11% [D].

### 4.2 Wave32 versus wave64

- HIP: wave32. `-mwavefrontsize64` exists as an "experimental compiler option" and "is not supported by the HIP runtime" [S: HIP hardware features page].
- RADV: compute shaders default to wave64 on this card (`subgroupSize = 64` [L]); wave32 can be requested per pipeline through subgroup size control or globally with `RADV_PERFTEST=cswave32` [S].
- WMMA builtins documented for gfx11 are `_w32` only in AMD's 2026 optimisation guide; GPUOpen's older article also lists `_w64` forms [S]. Locally, `__has_builtin` is true for the `_w32` forms and false for `_w64` under default gfx1100 features [L].
- RDNA3 has dual-issue VOPD instructions (for example `v_dual_fmac_f32`, assembles for gfx1100 [L]). hipEngine found the compiler emits them on its own but rejected hand-forced pairing with "src0 operands must use different VGPR banks" [S]. The llama.cpp maintainer says RDNA3's packed FP32 gains are rarely realised by the compiler in wave32 [S].

### 4.3 WMMA

| Property | Value | Tag |
|---|---|---|
| Tile | 16×16×16 only | [S] [GPUOpen, updated 2024-02-06](https://gpuopen.com/learn/wmma_on_rdna3/) |
| Inputs / outputs | f16, bf16, iu8, iu4 in; f32, f16, bf16, i32 out | [S] |
| Throughput per clock per CU | FP16 512, BF16 512, IU8 512, IU4 1024 | [S] |
| Cost per instruction | 8,192 ops in 32 cycles; iu4 in 16 cycles | [S] [ROCm optimization guide](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna3-dense-wmma-builtins.html) |
| Theoretical peak | 512 × 96 × 2.5 GHz ≈ 123 TFLOPS f16; iu4 double | [D]; hipfire labels the same figure "a model, not a measurement" |
| Layout rule | lanes 0–15 and 16–31 must hold identical A/B data; accumulator is 8 VGPRs per lane | [S] |
| Builtins | `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`, `..._f32_16x16x16_bf16_w32`, `..._f16_16x16x16_f16_w32` (+`_tied`), `..._bf16_16x16x16_bf16_w32` (+`_tied`), `..._i32_16x16x16_iu8_w32`, `..._i32_16x16x16_iu4_w32` | [S]; f16 and iu4 forms confirmed present in local clang [L] |
| Assembler | `v_wmma_f32_16x16x16_f16`, `_bf16`, `v_wmma_i32_16x16x16_iu8`, `_iu4` all assemble for `-mcpu=gfx1100` | [L] |
| rocWMMA | 2.2.1 in ROCm 10.1; installed here; documents f16, bf16 and int8 configurations for gfx11; iu4 through rocWMMA not confirmed | [S] / [L] |
| From Vulkan | via `VK_KHR_cooperative_matrix` (exposed here); component types unverified; iu4 unreachable | [L] / [U] |

Doc conflict to be aware of: the HIP hardware-features page lists "Matrix Cores" and "bfloat16" as *not supported* on RDNA3. That table describes CDNA MFMA and HIP's bf16 type support; the WMMA and bf16 dot instructions do exist on gfx1100, as the assembler check shows [L].

Both specialised engines call the builtins directly rather than through rocWMMA, and decode packed weights to f16 in registers so that each weight tile is decoded once per macro tile [S: hipEngine KERNELS.md]. A compiler regression in GFX11 WMMA lowering for compute kernels was fixed upstream in October 2025 (LLVM PR #164036) [S].

### 4.4 Dot products and fp16

All of these assemble for gfx1100 with the local ROCm `llvm-mc` [L]: `v_dot4_i32_iu8`, `v_dot8_i32_iu4`, `v_dot2_f32_f16`, `v_dot2_f32_bf16`, `v_dot2_f16_f16`, `v_pk_fma_f16`, `v_cvt_f32_f16`, `v_permlanex16_b32`. Local clang reports these builtins as available: `__builtin_amdgcn_sudot4`, `__builtin_amdgcn_sudot8`, `__builtin_amdgcn_fdot2`, `__builtin_amdgcn_fdot2_f32_bf16` [L]. The HIP docs list float16 arithmetic and packed 16-bit float math as supported on RDNA3 [S].

Measured lessons from hipEngine on gfx1100/gfx1151 [S]:

- Dense Q4 via DP4A (int8 dot) decode was 1.11–1.44× **slower** than its tiled float route; integer MMQ prefill reached only 0.2–0.5× of the float WMMA route.
- A per-load `select` "defeated memory-level parallelism" (406 µs against 122 µs).
- AMD clang placed `s_waitcnt vmcnt(0)` after each load group so loads did not overlap the FMAs; hand-pipelining the loads still lost about 5%.
- Replacing generic `bpermute` with `permlanex16` + DPP adds cut VGPR use from 136–168 to 112–144.

### 4.5 Achievable bandwidth

- No direct measurement of the 7900 XTX's attainable fraction of 960 GB/s was found.
- RDNA4 (R9700, 640 GB/s peak), llama.cpp Vulkan: dense 27B reaches about 71% stock and 79–81% tuned; 35B MoE 56–61% [S: discussion #21043].
- Estimate for this card [D]: llama.cpp Vulkan generates about 175 t/s on Llama-2-7B Q4_0 (issue #20934). That file is roughly 3.8 GB [U: size from memory], giving about 660 GB/s, **near 70% of 960**. hipfire's 251.8 tok/s on Qwen3.6-35B-A3B would be a similar fraction if that model also reads about 2.7 GB per token [U].
- Planning figure: **65–80% of 960 GB/s for long streaming kernels**. For this model the ceiling is 960 ÷ 2.66 = 361 tok/s; 70% gives about 250 tok/s [D].
- Weight block layout matters: the R9700 author points out Q4_K's 144-byte blocks waste part of each 192-byte access pattern (a hypothesis, not measured) [S]. Both specialised engines repack weights into their own layouts (hipfire MQ4/MQ4R, hipEngine pack8/T16).

### 4.6 Power, clocks, desktop sharing

- Cold first forward pays compile plus GPU clock ramp; hipfire adds a 10 s DPM warm-up and an unrecorded throwaway forward before timing, and treats thermal throttling as a confounder (heat soak alone moved prefill 2–5% on Strix Halo) [S: [hipfire perf-benchmarking](https://raw.githubusercontent.com/warpfront/hipfire/master/docs/methodology/perf-benchmarking.md)].
- Forcing `power_dpm_force_performance_level=high`: one R9700 tester saw prefill drop 8–9% because `high` pins the clock below real boost; another reported a decode gain. Contradictory [S: #21043]. This card is currently set to `high` [L]; test both.
- Power limit: no gain from 305 W to 402 W on a 7900 XTX in one report [S: [llama.cpp discussion #15021](https://github.com/ggml-org/llama.cpp/discussions/15021)]; +6–8% from raising a dual-R9700 limit in another [S].
- PCIe ASPM `performance` gave +10.8% decode in one RDNA4 setup and was not reproducible by others [S].
- ROCm on this card showed "bursty" GPU utilisation during generation where Vulkan was steady [S: #20934].
- Navi 31 supports all amdgpu performance levels including MANUAL and STABLE_* [S: [AMD SMI docs 10.2](https://rocm.docs.amd.com/projects/amdsmi/en/docs-10.2.0/conceptual/perf-determinism.html)].
- Desktop compositing: no source quantifies its cost. Here the compositor runs on the same card [L]. Moving the monitors to the motherboard outputs (iGPU) would dedicate the 7900 XTX and free its compositor VRAM; whether that changes token rate is unverified.

---

## 5. HIP/ROCm specifics on RDNA3

| Topic | Finding |
|---|---|
| Version | ROCm 10.1.0: HIP 7.16.0, LLVM 24.0.0, rocBLAS 5.7.0, hipBLASLt 1.4.1, rocWMMA 2.2.1, rocprofiler-sdk 1.4.1. ROCm 10.2.0: HIP 7.17.0, rocBLAS 5.8.0, hipBLASLt 1.5.0, rocWMMA 2.2.2 [S] |
| HIP 7.17 items that matter | "Faster graph execution updates"; **"Priority streams are currently not supported"**; fix for host blocking in `hipMemcpyBatchAsync` behind long kernels; fix for a `hipMallocAsync`/`hipEventSynchronize` deadlock; segfault fix for `hipLaunchKernel` with unloaded handles; new `hipModuleEnumerateFunctions`, `hipKernelSetAttributeForDevice` [S] |
| Known bugs relevant to us | ROCm crash in llama.cpp at 32,768-token prompt without flash attention on this card [S: #20934]. VMM: on ROCm 7.14+ (gfx1201) an unmapped-then-remapped virtual range kept translating to its first backing; hipfire never reuses released ranges [S]. `rocprof` reported 248 runtime VGPRs for a kernel whose metadata said 54 [S: hipEngine] |
| Graphs | hipGraph works and helps (section 3) but both engines moved past it to PM4 replay |
| PM4 replay | Record a normal HIP forward, lower the launch tape to one PM4 indirect buffer, submit as one vendor AQL packet on a public ROCr queue. Default-on in hipfire for gfx1100 with its `.mq4r` models. Constraints: exact code-object identity, kernels with scratch or implicit SGPR contracts need extra handling, any mismatch falls back to HIP [S] |
| Pinned / zero-copy | `hipHostMalloc` flags present locally: `Mapped`, `WriteCombined`, `Coherent`, `NonCoherent`, `NumaUser`; `hipDeviceScheduleSpin` available for low-latency waits [L]. On a discrete card "mapped" host memory is reached over PCIe, so it suits mailboxes and logits, not weights [U] |
| `hipMemcpyAsync` cost | No per-call latency figure found. hipEngine loads weights with `mmap` + pinned memory + `hipMemcpyAsync` and cites PCIe 4 at about 16 GB/s and NVMe at about 7 GB/s as the tiers [S]. Measure small-copy latency in the spike |
| Multi-stream | No RDNA3 data found beyond the 10.2 note on priorities and the existence of CU-mask streams. Plan on one compute stream plus one upload stream [U] |
| HIP ↔ Vulkan sharing | `hipMemGetHandleForAddressRange` (dma-buf export) and `VK_KHR_external_memory_fd` both exist [L]; interop on gfx1100 is unverified |

---

## 6. BLAS/GEMM for prefill, and prior art

### 6.1 GEMM options

| Option | Evidence | Verdict |
|---|---|---|
| **Own WMMA kernels with in-register weight decode** | hipEngine's production prefill is "mostly the in-house WMMA kernels": Q6 shared-weight WMMA 2.96–3.55× over its previous route; W7900 prefill 2,924 tok/s on Qwen3.6-35B-A3B Q4_K_M. hipfire uses `gemm_f16_wmma.hip` and an iu4 MoE prefill path default-on for gfx1100 [S] | **Primary.** Avoids materialising dequantised weights, which do not fit in 24 GB anyway |
| rocBLAS (installed) | hipEngine: an F16 rocBLAS leaf was 12.2× faster than its then-current kernel (174.4 → 14.3 ms) but was rejected because dequantising to F16 failed its quality gate (KL 0.339 against a 0.05 limit). A rocBLAS issue comment puts practical RDNA3 FP32 GEMM near 30 TFLOPS against a 61 TFLOPS headline [S: hipEngine PLAN.md, [rocBLAS #1380](https://www.github.com/ROCm/rocBLAS/issues/1380), date not captured] | Baseline and oracle. Call the C API (`rocblas_gemm_ex`, `rocblas_set_stream`) through bindgen; `rocblas-bench` is already in `/opt/rocm/bin` [L] |
| hipBLASLt (not installed) | hipEngine: F32 leaf 1.75× faster than its kernel on W7900, also rejected on quality. Official gfx1100 support status not confirmed in the docs found; a 2024 forum thread reports an "unsupported architecture" error on gfx1100 [S / U] | Optional comparison only |
| MIOpen | Convolution/DNN primitives; no GEMM role here | Rule out |
| Vulkan cooperative matrix | llama.cpp uses it for prompt processing on RX 7000 since Dec 2024; on AMDVLK disabling it sped up dense prefill 17%, i.e. driver codegen matters [S] | The Vulkan-side prefill path; types unverified |

For a MoE, prefill GEMMs are per-expert batches with small M, so "is it GEMV or GEMM" should be decided by tokens routed to each expert, not by prompt length (hipEngine's rule) [S]. llama.cpp on RADV gained 29% MoE prefill just from larger micro-batches (`-ub 2048`) [S].

### 6.2 Engines worth reading

| Engine | What it is | Why read it |
|---|---|---|
| **[hipfire](https://github.com/warpfront/hipfire)** | Rust + HIP, Apache-2.0, v0.4.8 (latest dated item 2026-11-11), 859 stars. Crates: `hip-bridge` (dlopen FFI), `rdna-compute` (Gpu type, kernel cache, launch families, replay), `hipfire-dispatch`, engine/daemon crates, `redline-*`, `peacemaker-*`. Lists the RX 7900 XTX as gfx1100 | **Closest prior art to this project.** `docs/ARCHITECTURE.md`, `REDLINE.md`, `QUANTIZATION.md`, `methodology/perf-benchmarking.md`. Reported on 7900 XTX: Qwen3.6-35B-A3B MQ4R 219.6 tok/s (HIP) / 251.8 (PM4 replay); Qwen3.8-27B with native MTP 136–141 tok/s at 1K context |
| **[hipEngine](https://github.com/shisa-ai/hipEngine)** | Python host + custom HIP kernels, AGPL-3.0, v0.8.3 (2026-10-23), 99 stars. About 120 `__global__` kernels, JIT with hipcc, cached by hash. Has Qwen4Exp-specific kernels | Enormous kernel log with rejected experiments. W7900: Qwen3.6-35B-A3B Q4_K_M prefill 2,924.5 / decode 95.0 tok/s (122.7 with MTP); ParoQuant W4 115.6 tok/s decode. **AGPL: read for ideas, do not copy code** |
| [Talus](https://github.com/nsbradley88/talus-public) | Rust host/server over llama.cpp-derived HIP kernels, MIT, announced 2026-10-28, Strix Halo only | Rust host around C++ kernels; quality gates (KL, needle, agentic) before enabling a speed-up |
| [Gufo](https://github.com/gufo-org/gufo) | MIT, Strix Halo only, Cargo + CMake tree; a PR integrates HRX | Per-model kernels, prefix cache for coding agents |
| [ZINC](https://github.com/zolotukhin/zinc) | Vulkan engine for RDNA4 (Zig, inferred), v0.2.0, docs 2026-05-18 | RADV-specific notes; its blog shows column-batched mat-vec beating per-token prefill by an order of magnitude in weight traffic |
| llama.cpp Vulkan / HIP backends | Reference behaviour and the benchmark baseline | `GGML_VK_PERF_LOGGER` (+ `_CONCURRENT`) as a model for per-op timers; GLSL shaders for Q4_K mat-vec on RADV |
| candle 0.11.1 (2026-10-31), mistral.rs 0.8.1 (2026-04-02), Burn 0.21.0 | General Rust frameworks; CUDA/Metal/CPU (Burn also HIP/wgpu). No AMD-tuned path | Host-side structure only (GGUF reading, sampling, server). Nothing found for "ratchet" in 2026 |

All benchmark figures in this table are self-reported by the projects and use different quantisation formats, fixtures and contexts; they are not comparable with each other or with llama.cpp numbers.

Design ideas that recur across these projects: repack GGUF into an engine-native layout at load; gate every faster kernel on a CPU reference and a KL threshold; keep stateful parts outside replayed graphs; do expert selection on the GPU; use the MTP head for speculative decoding (large gain on dense models, about 6–7% on a 35B MoE in one RDNA4 report, 95 → 122.7 tok/s in hipEngine's W7900 table) [S].

---

## 7. Rust host-side building blocks

| Need | Choice | Version found | Notes |
|---|---|---|---|
| GGUF parsing | **Write our own** (about 300 lines) | — | Format is simple; we need split-shard support, IQ4_XS and the repack step anyway. Existing crates: `gguf-rs-lib` 0.3.0 (mmap "preview"), `gguf-rs` 0.1.8 (metadata only), candle's reader. Maintenance of these not checked |
| File mapping | `memmap2` | 0.9.11 (2026-06-22) | Plus `madvise` via `rustix`/`libc`. THP is already `always` here [L]. Hugepages made no difference to inference speed in the R9700 tests [S] |
| Pinned upload | `hipHostMalloc` staging + `hipMemcpyAsync` (HIP) or staging buffer + copy (Vulkan) | — | Disk is the bound, not PCIe |
| Tokenizer | HF `tokenizers` to start; own BPE from GGUF vocab later | 0.23.2 stable (2026-09-03); 1.0.0-rc.5 (2026-11-20) | BPE is a default feature; `http` feature is off by default. Tokenisation is not on the critical path |
| Chat template | `minijinja` | 3.1.0 (2026-11-07 on GitHub; docs.rs showed 3.0.0) | Confirm on crates.io before pinning. HF templates need Python-style string methods [U: via `minijinja-contrib`] |
| HTTP | `axum` + `tokio` + SSE | axum 0.8.9 (2026-04-14); 0.9 in progress on main | OpenAI-compatible `/v1/chat/completions` with `data:` chunks and `[DONE]` |
| JSON | `serde`, `serde_json` | not checked | — |
| HIP FFI | own `hip-sys` + `libloading` | libloading 0.8 line | Optionally `bindgen` in `build.rs` (version not checked) |
| Kernel build | `build.rs` invoking ROCm clang / `glslangValidator` via `std::process::Command` | — | `cc`/`cmake` crates not needed for pattern A |
| Vulkan | `ash` | 0.38.0+1.3.281 | No allocator crate needed for a handful of large allocations |
| GPU thread | std thread + channel (`crossbeam-channel` or tokio mpsc) | not checked | One owner for all GPU state |

Profiling tools:

| Tool | Status here | Use |
|---|---|---|
| `rocprofv3` (rocprofiler-sdk 1.4.1) | package available, not installed | Kernel dispatch traces, CSV/JSON/Perfetto output; thread trace on gfx1100 is "Trace-only" [S: [rocprofiler-sdk docs 10.2](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/docs-10.2.0/how-to/using-thread-trace.html)] |
| `hipExtModuleLaunchKernel` start/stop events | header present [L] | In-engine per-kernel timers. Profiling modes that sync after each kernel are invalid for A/B (hipfire's rule) |
| `llvm-objdump`, `llvm-readelf` from ROCm LLVM | installed [L] | Disassemble `.hsaco`, read VGPR/LDS/scratch metadata |
| Vulkan timestamp queries, calibrated timestamps | supported [L] | Per-dispatch GPU timing, as llama.cpp's perf logger does |
| `RADV_DEBUG=cs,asm,shaderstats` | Mesa env [S] | Dump ACO assembly and statistics for compute shaders |
| Radeon GPU Profiler via RADV thread trace (`RADV_THREAD_TRACE_*` variables) | Mesa env [S] | Wave-level timing of dispatches; exact capture trigger not verified |
| RenderDoc 1.46 | available, not installed | Limited value for pure compute |
| `radeontop`, `nvtop`, `lact`; `amdgpu_top` available | installed [L] | Utilisation, clocks, power limit; sysfs `gpu_metrics` |
| `perf` | not checked | Host-side overhead in the launch path |

---

## 8. Recommendation

### 8.1 Choice and reasoning

**Primary: HIP.** Reasons, in order of weight:

1. **Instruction-set reach.** A 4-bit quantised model is exactly what `v_wmma_i32_16x16x16_iu4` (double the WMMA rate) and `v_dot8_i32_iu4` exist for, and only HIP can emit them. Whether integer paths beat float paths is open (hipEngine's DP4A attempts lost), but only HIP lets us try all of them.
2. **Control.** `__launch_bounds__`, LDS sizing up to the hardware limit, VGPR budgets visible in code-object metadata, `-mcumode`, builtins or inline assembly where the compiler disappoints.
3. **Proof.** The two engines with the best published gfx1100 numbers are HIP engines, and one of them (hipfire) is a Rust host over HIP exactly as planned here.
4. **Libraries and tooling.** rocBLAS as a prefill oracle, `rocprofv3`, hipGraph as a first replay mechanism.

**Fallback: Vulkan on RADV via ash + GLSL**, promoted to primary if the spike shows it ahead. Its real advantages are wave64 with ACO scheduling, replayable command buffers, and independence from ROCm. Its real limits are no iu4, 4 GiB buffers, and less control.

**Architecture rule that keeps both doors open:** define kernels by a backend-neutral contract (buffers in, buffers out, a fixed argument struct, a CPU reference implementation) and keep all per-token values in GPU memory, so a token is a fixed launch sequence in either backend. Do expert routing and top-k sampling on the GPU so nothing returns to the host mid-token.

**Launch-count target.** State of the art is about 830–970 launches per token after fusion (hipfire) and about 1,600 unfused (llama.cpp HIP). A realistic first target is 2–4 fused launches per block, about 100–160 per token, replayed as one hipGraph (later one PM4 buffer) or one Vulkan command buffer. "A handful per token" or a persistent kernel would need grid-wide synchronisation inside a kernel, which is unverified on this hardware.

### 8.2 Minimal toolchain on Arch

Already present [L]: `rocm-hip-runtime`, `hip-runtime-amd`, `rocm-llvm`, `rocm-device-libs`, `rocblas`, `rocwmma`, `hipblas`, `vulkan-radeon`, `vulkan-headers`, `vulkan-tools`, `glslang`, `shaderc`, `spirv-tools`, Rust 1.99.1 stable.

To add when work starts (not installed by this research):

- `rocprofiler-sdk` — required for `rocprofv3`.
- `amdgpu_top` — per-process GPU and VRAM view.
- `hipblaslt` — optional, only for the GEMM comparison.
- `renderdoc` — optional.

Not needed: Slang, a nightly Rust toolchain, the `cc`/`cmake` crates, MIOpen.

### 8.3 Crate list

Versions as found on 2026-12-04; confirm on crates.io before pinning.

- Core: `libloading` 0.8.x, `memmap2` 0.9.11, `rustix` or `libc`, `bytemuck`, `thiserror`/`anyhow`.
- Server: `axum` 0.8.9, `tokio`, `tokio-stream`, `serde`, `serde_json`, `tower-http`.
- Text: `tokenizers` 0.23.2, `minijinja` 3.x.
- Vulkan backend: `ash` 0.38.0.
- Build-time: optional `bindgen`.
- Reference only: `cubecl-hip-sys` 7.14.6085002.

### 8.4 Spike: settle HIP versus Vulkan in 1–2 days

Rules for every test: empty VRAM, fixed and recorded clock/power settings, 10 s warm-up plus a discarded run, fresh process per sample, at least 5 samples, report min / median / max (hipfire's methodology). Repeat the key numbers with `power_dpm_force_performance_level` at `auto` and `high`.

**Day 1 — launch path and bandwidth**

| # | Test | HIP variant | Vulkan variant | Metric |
|---|---|---|---|---|
| A1 | Empty kernel, back-to-back | 10,000 `hipModuleLaunchKernel` calls on one stream, one sync at the end | 1,000 `vkCmdDispatch` in one pre-recorded command buffer, resubmitted 10× | µs per launch: host time and GPU time separately (HIP events / Vulkan timestamps) |
| A2 | Empty kernel, round trip | launch + `hipStreamSynchronize` each, spin scheduling | submit + fence spin-poll each | µs median and p99 |
| A3 | Replay | same 1,000 launches captured in a hipGraph, `hipGraphLaunch` | already covered by A1 | µs per launch, compare with A1 |
| A4 | Dependent chain | each kernel writes a buffer the next reads | with no barrier, narrow buffer barrier, `ALL_COMMANDS` barrier; with and without pipeline rebinding | µs per launch |
| A5 | Small copies | `hipMemcpyAsync` of 4 KiB and 1 MiB, pinned host memory, both directions | mapped host-visible buffer read/write | µs per copy |
| B1 | Bandwidth roof | kernel that streams and sums about 2.7 GB of bytes | same | GB/s, % of 960 |
| B2 | Quantised mat-vec | 4-bit packed weights with per-block scales, N×2048 with total weights about 2.7 GB, f16 accumulate; sweep threads per row (32/64/128/256), rows per block, `-mcumode` on/off | same layout; wave64 default and wave32 | GB/s, % of roof |
| B3 | Integer variant | int8 activations with `sudot4` and `sudot8` builtins | `dotPacked4x8` only | GB/s; note iu4 is HIP-only |
| B4 | Many small kernels | split B2 into 800 launches of about 3 MB each | 800 dispatches in one command buffer | effective GB/s against B2 — this is the real decode regime |

Also on day 1: enumerate `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` and record the types RADV offers on this card.

**Day 2 — fusion and GEMM**

| # | Test | What | Metric |
|---|---|---|---|
| C1 | Unfused MoE FFN block | router (2048→256) → top-8 → gate/up for 8 experts (512×2048 each) → SiLU·mul → down (2048×512) → weighted sum + residual + RMSNorm, as separate launches | µs per block |
| C2 | Fused version | fewest launches each backend allows, expert indices read from a GPU buffer | µs per block, launches used |
| C3 | Grid sync (HIP) | `hipLaunchCooperativeKernel` with one grid-wide sync between two phases | does it work on gfx1100; µs per sync |
| C4 | Persistent kernel (HIP, optional) | kernel polling a coherent host-mapped mailbox for a few seconds | wake latency, desktop responsiveness, any driver reset |
| D1 | GEMM baseline | `rocblas-bench` hgemm and sgemm at about 512×2048×2048 | TFLOPS |
| D2 | WMMA f16 kernel | AMD's `matrix_multiply_rdna3_wmma.hip` example from the optimisation guide | TFLOPS against the 123 TFLOPS model |
| D3 | Vulkan coopmat | minimal GLSL `coopMatMulAdd` kernel, same shape | TFLOPS |
| D4 | iu4 WMMA (HIP) | same shape with 4-bit operands | TOPS against D2 |

**Decision rule.** Compare on B4 and C2, the two tests that resemble real decode, then D2/D3 for prefill.

- Keep HIP as primary if it is within 5% of Vulkan on B4 and C2, or ahead.
- Switch the primary to Vulkan if it wins B4 or C2 by more than 10% and D3 is within about 20% of D2.
- If HIP wins B2 (long kernels) but loses B4 (short kernels), the launch path is the problem: stay on HIP, fuse harder, and plan for hipGraph then PM4 replay.
- If D4 clearly beats D2, the weight repack format should be built around iu4 WMMA, which fixes HIP as primary regardless.

---

## 9. Main risks

1. **The HIP-versus-Vulkan choice is not decided by published evidence.** Whole-engine data on this card favours Vulkan for decode by about 20% (llama.cpp); specialised-engine data favours HIP. Section 8.4 exists to remove this risk before any architecture is committed.
2. **Wave32 and ROCm code generation.** HIP cannot use wave64, and three independent sources report ROCm's LLVM scheduling worse than ACO for some shapes. Mitigation: builtins, careful load/compute structure, per-kernel flag profiles, inspect assembly.
3. **Launch count.** The best engines still issue 800–1,000 launches per token and needed PM4 replay through ROCr internals to claw back about 15%. Reaching far fewer launches requires fused kernels nobody has published for this architecture.
4. **ROCm coupling.** ROCm 10.x is new, Arch packages are unofficial (HIP patch field is `0000000` here), third-party bindings lag at ROCm 7.14, and at least one VMM bug is known on recent releases. Mitigation: own minimal FFI, avoid VMM remapping, pin a ROCm version.
5. **Vulkan limits if we fall back.** 4 GiB buffers, no iu4, no bf16 on this driver build, unverified cooperative-matrix types.
6. **Quantisation format.** The model on disk is IQ4_XS (codebook-style 4-bit), not Q4_K. Fast decode almost certainly means repacking into our own layout, and every repack or precision change must pass a quality gate; both reference engines rejected faster kernels on KL grounds.
7. **Shared GPU and machine state.** Compositor on the same card, 1 GiB CPU-visible VRAM, performance level forced to `high`. Each can distort benchmarks; none is known to cap decode speed.
8. **Licensing.** hipEngine is AGPL-3.0. Use it as a source of measured lessons only; hipfire (Apache-2.0) and Talus (MIT) are safe to study closely.

---

## 10. Not verified

- Component types and sizes RADV reports for cooperative matrix on gfx1100.
- Any empty-kernel launch latency on this card, for either API.
- Achievable fraction of 960 GB/s on this card (only an estimate from llama.cpp throughput).
- `hipMemcpyAsync` small-copy latency; multi-stream behaviour on RDNA3.
- Whether grid-wide sync or a persistent kernel works on gfx1100.
- Whether `cubecl-hip-sys` builds against the local ROCm 10.1.
- hipBLASLt support and performance on gfx1100.
- Cost of desktop compositing; effect of the 1 GiB BAR.
- HRX performance; HIP↔Vulkan memory sharing on this card.
- The GLSL integer-dot-product extension name, `minijinja-contrib` API, and `bindgen`/`vulkano` current versions.
- All third-party benchmark numbers (self-reported, mixed fixtures).
- Phoronix pages returned HTTP 403 to the fetcher; statements attributed to them come from search summaries.
