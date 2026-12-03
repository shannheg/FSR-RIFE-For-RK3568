# RK3568B2 Android 12L 全局视频 RIFE 实时插帧 + AMD FSR 1.0 超分方案技术总结

> 文档路径：`d:\900692\Desktop\gemini工程\rife\RIFE_FSR_RK3568B2_SUMMARY.md`  
> 目标平台：Rockchip RK3568B2（4×Cortex-A55 + Mali-G52 2EE + RKNPU2 0.8~1.0 TOPS）  
> 目标系统：Android 12L（`v909`，32 位 Codec2 HAL 服务 + 64 位系统运行环境）  
> 实现语言：核心模块采用纯 C11，仅在 Android 强 C++ ABI 边界保留 2 个最小桥接文件（Codec2 插件与 SurfaceControl 桥接）。

---

## 1. 项目总览与目录结构

本项目最终打包为**单个自包含可执行文件** `out/rife_memc_bundle`（当前约 `6.20 MB`），无需修改系统分区镜像即可通过 ADB 推送到 `/data/local/tmp/rife_memc` 一键运行，完成以下能力：

- **全局 Android 视频解码拦截**：通过 Android 12 Codec2 `FilterPlugin_V1` 拦截硬件解码器（如 `c2.rk.avc.decoder`、`c2.rk.hevc.decoder`）输出帧。
- **RIFE 实时 AI 运动补偿插帧（MEMC）**：在 RK3568 RKNPU2 上执行单阶段 RIFE 光流与遮罩推理，在 Mali-G52 上完成双向前向/后向 Warp 合成中间帧（`t = 0.5`）。
- **AMD FSR 1.0 亮度域超分与锐化**：在 Mali-G52 上通过 `mediump` FP16 Fragment Shader 直接渲染到目标 `EGLImage` FBO，结合硬件双线性缩放与 5-tap Luma-Only RCAS（带视频防噪点 Coring 与分屏对比）。
- **顶层点击穿透悬浮 HUD**：在屏幕顶部居中显示实时状态、分辨率、NPU/GPU 耗时。

```text
rife/
├── Android.bp                          # Soong 构建脚本（32位插件 + 64位主程序）
├── RIFE_FSR_RK3568B2_SUMMARY.md        # 本文档
├── out/rife_memc_bundle                # 单文件自包含产物（ELF64 + SO32 + RKNN + 56B Footer）
├── models/
│   ├── weights/                        # RIFE v4.6 / v4.25_lite 预训练权重
│   └── (Linux端) rife_v46_block0_256x160_rk3568.rknn
├── tools/
│   ├── export_rife_rknn.py             # PyTorch -> ONNX -> RK3568 RKNN 混合量化导出脚本
│   ├── pack_bundle.py                  # 单文件打包与 CRC32 校验脚本文档
│   └── build_and_pack.sh               # Linux 端编译与打包辅助脚本
├── third_party/
│   ├── rknpu2_rk356x/                  # RKNN Runtime 头文件与库
│   ├── rknn_toolkit2/                  # RKNN 模型转换工具包
│   ├── fsr1/                           # AMD FidelityFX FSR 1.0 参考头文件
│   ├── Practical-RIFE/                 # Practical-RIFE 参考实现
│   └── codec2_headers/                 # AOSP Codec2 FilterPlugin 参考头文件
└── src/
    ├── main.c                          # 入口、CLI、OverlayFS 挂载/卸载、Codec2 重启、遥测循环
    ├── common/
    │   ├── bundle_format.{h,c}         # 单文件自解压、CRC32 校验、原子安装与回滚
    │   └── rife_ipc.{h,c}              # Binder IPC 协议、Parcel 序列化、native_handle 传递
    ├── plugin/
    │   └── rife_filter_plugin.cpp      # 32位 Codec2 FilterPlugin_V1 插件（C++17 ABI 边界）
    ├── engine/
    │   ├── rknn_flow.{h,c}             # RKNPU2 光流推理、双槽环形缓冲、场景切换 SAD 检测
    │   ├── mali_gles.{h,c}             # Mali-G52 EGL/GLES 3.0 渲染线程、FBO 流水线、异步重叠、Bench
    │   └── rife_service.{h,c}          # 64位 Binder 服务端、AHardwareBuffer 导入、NPU+GPU 编排
    ├── shaders/
    │   └── rife_fsr_shaders.h          # GLES 3.0 mediump FP16 Fragment Shader（Downscale/Warp/RCAS）
    └── hud/
        ├── hud_surface_bridge.{h,cpp}  # SurfaceComposerClient 顶层透明图层桥接（C++17 ABI 边界）
        └── rife_hud.{h,c}              # 悬浮胶囊 HUD 渲染、SDF 背景缓存、8×8 字体与呼吸灯
```

---

## 2. 依赖库与构建环境说明

### 2.1 64 位引擎主程序 `rife_memc`（AArch64 PIE）

在 [Android.bp](file:///d:/900692/Desktop/gemini工程/rife/Android.bp) 中定义为 `cc_binary`（`compile_multilib: "64"`，C11 + C++17）：

| 依赖库 / 头文件 | 链接方式 | 来源 / 路径 | 用途说明 |
| :--- | :--- | :--- | :--- |
| `libEGL.so` | `shared_libs` | Android 系统 / Mali-G52 驱动 | 创建无窗口 Pbuffer EGL 上下文；加载 `eglCreateImageKHR`、`eglDestroyImageKHR`、`eglGetNativeClientBufferANDROID` |
| `libGLESv3.so` | `shared_libs` | Android 系统 / Mali-G52 驱动（实机 OpenGL ES 3.2 `v1.g7p1-01bet0`） | 执行 GLES 3.0 Fragment Shader、FBO 渲染、`glEGLImageTargetTexture2DOES`、`glInvalidateFramebuffer` |
| `libbinder_ndk.so` | `shared_libs` | Android NDK Binder | 注册全局 Binder 服务 `rife.memc.engine`，处理跨进程 `AParcel` 与 DMA-BUF fd 传递 |
| `libnativewindow.so` | `shared_libs` | Android NativeWindow / VNDK | `AHardwareBuffer_createFromHandle`（零拷贝导入解码帧与输出帧）、`ANativeWindow_lock/unlockAndPost`（绘制 HUD） |
| `libgui.so`、`libui.so`、`libutils.so` | `shared_libs` | Android Framework 私有库 | 供 `hud_surface_bridge.cpp` 调用 `SurfaceComposerClient` 创建顶层 `SurfaceControl` 并查询屏幕分辨率 |
| `libcutils.so`、`liblog.so` | `shared_libs` | Android 系统基础库 | `native_handle_t` 分配/释放、`__android_log_print` 输出 `RifeService` / `RifeGles` / `RifeRknn` 日志 |
| `/vendor/lib64/librknnrt.so` | 运行时 `dlopen` | Rockchip RKNPU2 运行时（实机 SDK 1.6.0 / Driver 0.8.2） | 动态加载 `rknn_init/query/inputs_set/run/outputs_get/outputs_release/destroy`，解耦编译期硬依赖 |
| `third_party/rknpu2_rk356x/include` | `local_include_dirs` | 项目内自带 | 提供 `rknn_api.h` 结构体与宏定义 |

### 2.2 32 位 Codec2 过滤插件 `libc2filterplugin.so`（ARM EABI5）

在 [Android.bp](file:///d:/900692/Desktop/gemini工程/rife/Android.bp) 中定义为 `cc_library_shared`（`vendor: true`，`compile_multilib: "32"`，`defaults: ["libcodec2-impl-defaults"]`）：

| 依赖库 / 头文件 | 链接方式 | 用途说明 |
| :--- | :--- | :--- |
| `libcodec2-impl-defaults`（隐含 `libcodec2.so`、`libcodec2_vndk.so`、`libbase.so`） | `defaults` | 提供 `C2Component`、`C2ComponentStore`、`C2InterfaceHelper`、`C2BlockPool`、`GetCodec2BlockPool`、`UnwrapNativeCodec2GrallocHandle`、`_UnwrapNativeCodec2GrallocMetadata` |
| `libcodec2_hidl_plugin_headers` | `header_libs` | 提供 `FilterPlugin_V1` 接口定义及 `GetFilterPluginVersion` / `CreateFilterPlugin` 导出契约 |
| `libhardware_headers` | `header_libs` | 提供 `GRALLOC_USAGE_HW_RENDER / HW_TEXTURE / HW_COMPOSER` 等标志定义 |
| `libbinder_ndk.so` | `shared_libs` | 客户端通过 `/dev/binder` 连接 64 位 `rife.memc.engine` 服务并发送 `native_handle_t` |
| `libcutils.so`、`liblog.so`、`libutils.so` | `shared_libs` | `native_handle_delete`、Android Logcat（标签 `RifeFilterPlugin`） |

### 2.3 离线模型导出与打包依赖

- **模型导出**（[tools/export_rife_rknn.py](file:///d:/900692/Desktop/gemini工程/rife/tools/export_rife_rknn.py)）：Linux x86_64、Python 3.8+、PyTorch、ONNX、`rknn-toolkit2`（目标平台 `rk3568`）、`numpy`、`ruamel.yaml`、`Pillow/OpenCV`。
- **单文件打包**（[tools/pack_bundle.py](file:///d:/900692/Desktop/gemini工程/rife/tools/pack_bundle.py)）：仅需标准库 Python 3（`argparse`、`struct`、`zlib`），Windows/Linux 均可直接执行。

### 2.4 Android 12L `v909` 编译树前置注意事项

- `v909` 精简快照缺少 `external/elfutils/include/elfutils/version.h` 软链目标，需在 Linux 编译机从 `config/version.h.in` 生成（`@eu_version@ = 183`）。
- Android 12L 的 `<android/binder_parcel.h>` 在纯 C11 编译下未包含 `<uchar.h>`，已在 [src/common/rife_ipc.h](file:///d:/900692/Desktop/gemini工程/rife/src/common/rife_ipc.h#L6) 显式前置 `#include <uchar.h>` 解决 `char16_t` 报错。
- 增量编译命令：`ALLOW_MISSING_DEPENDENCIES=true m libc2filterplugin rife_memc`。

---

## 3. 核心方案选择与架构权衡

### 3.1 为什么选择 Codec2 `FilterPlugin_V1` + 保留 `/vendor/lib/hw` 的 OverlayFS

| 候选方案 | 优点 | 缺陷 / 否决原因 |
| :--- | :--- | :--- |
| SurfaceFlinger / HWC2 层截帧 | 覆盖所有图层 | 拿不到视频帧原始 PTS/帧边界，无法区分 UI 刷新与视频帧，容易产生字幕/控件拖影 |
| `LD_PRELOAD` / Inline Hook 解码库 | 无需框架接口 | 侵入性强、版本脆弱、不同 App 进程隔离难以统一管理 |
| **Android 12 原生 Codec2 `FilterPlugin_V1`（最终方案）** | AOSP `libcodec2_hidl_plugin.so` 原生支持在所有视频解码器后端透明挂载过滤器；天然拿到解码帧 `C2Buffer`、精确 PTS 与 crop；退出时无缝回退透传 | 需将 `libc2filterplugin.so` 放入 `/vendor/lib/` 并重启 `android.hardware.media.c2@1.1-service` |

**OverlayFS 挂载关键设计（规避 `mediaserver` Gralloc4 崩溃）**：  
直接把 OverlayFS 覆盖挂载在 `/vendor/lib` 上会改变子目录 `/vendor/lib/hw` 的设备号 `st_dev`。Android 动态链接器依据 `(st_dev, st_ino)` 判断共享库是否已加载，导致 `mediaserver` 再次 `dlopen("/vendor/lib/hw/android.hardware.graphics.mapper@4.0-impl-bifrost.so")` 时加载出**第二份** `mali_gralloc` 实例，两份 `gRegisteredHandles` 哈希表互不相通，立即引发 `Buffer has not been registered with Gralloc`。  
**解决方案**：挂载前先把原 `/vendor/lib/hw` bind mount 备份到 `/data/local/tmp/rife_ovl/orig_hw`，挂载 OverlayFS 到 `/vendor/lib` 后，立即将 `orig_hw` 反向 bind mount 回 `/vendor/lib/hw`；实测 `/vendor/lib/hw/android.hardware.graphics.mapper@4.0-impl-bifrost.so` 挂载前后始终保持相同 `(dev, ino)`，彻底消除 Gralloc 双实例崩溃。

### 3.2 为什么采用「32 位插件 + 64 位独立引擎」跨进程零拷贝架构

- 板端 `android.hardware.media.c2@1.1-service` 是 **32 位** 进程（`mediacodec` 用户），因此 `libc2filterplugin.so` 必须是 32 位。
- RKNPU2 驱动库 `/vendor/lib64/librknnrt.so`、GPU 渲染与顶层 `SurfaceControl` HUD 需要 **64 位** 及 root 权限，且需要独立进程防止影响系统解码服务稳定性。
- 两者通过 `/dev/binder`（服务名 `rife.memc.engine`）通信，帧数据仅传递 `native_handle_t` 内的 **DMA-BUF fd** 和 `RifeBufferMeta` 元数据，全程零 CPU 像素拷贝。

### 3.3 为什么采用单文件自包含 Bundle

- 现场部署仅需推送 1 个文件 `/data/local/tmp/rife_memc`，免去手动管理 `.so`、`.rknn` 与路径参数。
- 文件尾附 56 字节小端 `RifeBundleFooter`（Magic `RIFEBNDL`，含偏移、长度与整包 CRC32），运行时自解压到 `/data/local/tmp/rife_extract/` 并通过目录 `flock` + `mkstemp` + `rename` 实现原子安装与失败回滚，退出时自动清理。

### 3.4 RIFE 光流模型选择

- **RK3568 NPU 约束**：RKNPU2 不支持 `GridSample` 算子，且峰值算力约 `0.8~1.0 TOPS`。
- **方案**：提取预训练 `RIFE v4.6` 的首阶段 `block0`（无内部 warp/GridSample），将固定插帧时刻 `t=0.5` 折叠进首层卷积偏置（7ch → 6ch），拆成双输入 `(img0, img1)` NHWC `uint8` 便于环形槽复用；量化采用 **Hybrid（INT8 卷积主干 + FP16 输出头）**，兼顾吞吐与亚像素光流精度。Warp 阶段完全交给 Mali-G52 硬件双线性采样执行。

### 3.5 Mali-G52 GPU 渲染架构选择（Wave 1-4 → Wave 5 演进）

- **早期 Wave 1-4 瓶颈实测**：Compute Shader 无法对 `EGLImage` 直接 `imageStore`（触发 `fsr_scratch_tex` + `glBlitFramebuffer` 额外拷贝），加之 Mali-G52 Bifrost 无独立 Shared SRAM，`shared sLuma[18][18]` + `barrier()` + 12-tap `highp` EASU 导致单次 FSR 耗时高达 **95~144 ms**（整对帧 195~342 ms）。
- **Wave 5 最终方案**：
  1. 全面改用 **GLES 3.0 Direct-to-EGLImage FBO Fragment Shader**，利用 Mali TBDR 片上 Tile SRAM 直接输出 AFBC 压缩帧，零 scratch 纹理、零 `glBlitFramebuffer`。
  2. 色彩与 RCAS 计算全面切为 **`mediump` FP16**（Bifrost 双倍 ALU 吞吐），坐标保持 `highp`。
  3. 用硬件双线性缩放 + **5-tap 亮度域 AMD FSR 1.0 RCAS**（含 `-0.1875` 视频限幅、自适应防振铃、`smoothstep` 降噪 Coring 和分屏对比）替代 12-tap 软件 EASU。
  4. 每次 FBO 绑定后调用 **`glInvalidateFramebuffer`**，消除无意义的旧帧 Tile 回读带宽；初始化期缓存全部 Uniform Location。
  5. **NPU + GPU 异步并行重叠**：`RKNPU2` 推理光流期间，GL 工作线程同步执行不依赖光流的 `FSR(orig)`，将原帧超分耗时完全隐藏在 NPU 推理窗口内。

### 3.6 Rockchip Android 12L 平台专项适配方案

1. **绕过 `RockitPlayer`**：板端默认 `MediaPlayer` 走 `RockitPlayer`（直连 `rk_mpp` 绕过 Codec2），需设置 `setprop use_nuplayer true` 切到 `NuPlayer → c2.rk.avc.decoder`。
2. **绕过 `GetCodec2BlockPool` 符号劫持**：板端 `/vendor/bin/hw/android.hardware.media.c2@1.1-service` 静态编入了旧版 `C2Store.cpp`，主程序导出的 `GetCodec2BlockPool` 覆盖了 `libcodec2_vndk.so` 的同名符号，而 `FilterWrapper::createBlockPool` 调用的是 `libcodec2_vndk.so` 中的多组件重载，导致插件查询平台 `poolId` 返回 `C2_NOT_FOUND (2)`。方案：优先查请求 `poolId`，遇到失败自动回退到 `C2BlockPool::BASIC_GRAPHIC` 并按 `poolId` 缓存复用，由 `CCodecBufferChannel / OutputBufferQueue::attachToBufferQueue` 自动附着渲染（实机已验证走 HWC2 `Device | Device` 直出）。
3. **适配 `C2RKMpiDec` 异步空 Work 与分离时间戳**：
   - `C2RKMpiDec` 会在真实帧（`inBuf=1`）间穿插输入包回收空 work（`inBuf=0`），插件对其直接透传且不重置 `prevBuffer` / `emaDeltaUs`。
   - `C2RKMpiDec` 输出帧携带 `frameIndex=INT64_MAX`、`inFlags=0x8 (FLAG_INCOMPLETE)`、`customOrdinal=0`，经过 `FilterWrapper::PassingListener` 后会导致 `CCodecBufferChannel` 把输出 PTS 算成 `0` 或负值；插件检测到该特征时自动对齐 `customOrdinal = timestamp`。
4. **适配 Mali Gralloc4 `stride == 0` 校验**：Rockchip Mali Gralloc4（`mapper.cpp:617`）在 `private_handle_t` 中保存 `stride = 0`，`validateBufferSize` 仅在 `in_stride == 0` 时放行，因此服务端原样透传 `out_meta->stride`。

---

## 4. 具体模块与函数实现详解

### 4.1 主控与 OverlayFS 注入 — [src/main.c](file:///d:/900692/Desktop/gemini工程/rife/src/main.c)

| 函数 | 职责与实现要点 |
| :--- | :--- |
| `parse_options()` | 解析全部 CLI 参数（`--rife/--no-rife`、`--fsr/--no-fsr`、`--hud/--no-hud`、`--hud-pos`、`--fsr-sharpness/coring`、`--max-fsr-scale`、`--max-size`、`--demo-split`、`--passthrough`、`--no-inject`、`--plugin`、`--model`、`--bench` 等）。 |
| `overlay_setup()` | 在 `/data/local/tmp/rife_ovl` 创建并挂载可执行 `tmpfs`（`MS_NOSUID,size=64M,mode=0755`），拷贝 `libc2filterplugin.so` 到 `ovl_upper`，依次执行：`bind /vendor/lib/hw -> orig_hw` → `mount overlay /vendor/lib` → `bind orig_hw -> /vendor/lib/hw`；兼容已存在目录并显式 `chmod(0755)`。 |
| `overlay_teardown()` | 按严格逆序 `umount2(..., MNT_DETACH)` 卸载 4 层挂载点并删除临时目录。 |
| `restart_codec2_service()` | 遍历 `/proc/*/cmdline` 定位 `android.hardware.media.c2@1.1-service` 并发送 `SIGTERM`，触发 `init` 自动重启加载新插件。 |
| `run_live_loop()` | 以 100ms 步进响应 `SIGINT/SIGTERM`，每 2 秒拉取 `rife_service_get_telemetry()` 打印 `[LIVE]` 遥测行。 |
| `main()` | 串联：参数解析 → `rife_extract_self_bundle()` 自解压 → `rknn_flow_create()` → `mali_gles_create()` →（若 `--bench` 执行离线压测并退出）→ `rife_service_create/register()` → `rife_hud_start()` → `overlay_setup()` + `restart_codec2_service()` → `run_live_loop()` → 优雅收尾与卸载。 |

### 4.2 单文件 Bundle 自解压 — [src/common/bundle_format.c](file:///d:/900692/Desktop/gemini工程/rife/src/common/bundle_format.c)

| 函数 | 职责与实现要点 |
| :--- | :--- |
| `rife_crc32_update()` | 标准 IEEE 802.3（`0xEDB88320`）增量 CRC32 计算。 |
| `rife_extract_self_bundle()` | 打开 `/proc/self/exe`，读取末尾 56B `RifeBundleFooter`，验证魔数 `RIFEBNDL`、版本与偏移边界，校验 `plugin + model` 联合 CRC32；经 `stage_payload()` 写临时文件，再由 `install_payloads()` 持目录 `flock(LOCK_EX)` 原子 `rename` 安装（若插件替换失败自动回滚模型）。 |

### 4.3 跨进程 Binder IPC 协议 — [src/common/rife_ipc.c](file:///d:/900692/Desktop/gemini工程/rife/src/common/rife_ipc.c)

| 函数 | 职责与实现要点 |
| :--- | :--- |
| `rife_engine_config_init_default()` | 默认配置：`enabled=1, rife=1, fsr=1, demo_split=0, max_out=1920x1080, sharpness=0.65, coring=0.025, max_fsr_scale=2.0, fps=[15, 36]`。 |
| `rife_engine_config_compute_output_size()` | 依据源尺寸、`max_fsr_scale`、`max_out_width/height` 计算 16 像素对齐的目标输出分辨率（如 `672×512 → 1344×1024`，`1920×1088 → 1920×1088`）。 |
| `rife_parcel_{write,read}_{buffer_meta,config,result,native_handle}()` | 完整 `AParcel` 编解码；`native_handle_t` 逐个通过 `AParcel_write/readParcelFileDescriptor` 传递 DMA-BUF fd 并校验数量上下界（`fds<=64, ints<=512`）。 |
| `rife_ipc_client_{init,disconnect,ensure_connected,get_config,process_pair,reset_stream,unregister_stream}()` | 封装 `AServiceManager_checkService("rife.memc.engine")` 懒连接与断线重连，支撑 `RIFE_TX_PING/GET_CONFIG/PROCESS_PAIR/RESET_STREAM/UNREGISTER_STREAM` 5 种事务。 |

### 4.4 32 位 Codec2 过滤插件 — [src/plugin/rife_filter_plugin.cpp](file:///d:/900692/Desktop/gemini工程/rife/src/plugin/rife_filter_plugin.cpp)

| 类 / 函数 | 职责与实现要点 |
| :--- | :--- |
| `GetFilterPluginVersion()` / `CreateFilterPlugin()` | 导出 `FilterPlugin_V1` 标准 C 符号供 `libcodec2_hidl_plugin.so` 加载。 |
| `RifeFilterPlugin` | 实现 `getComponentStore()`、`describe()`（声明受影响的 `PictureSize`/`CropRect`）、`isFilteringEnabled()`（查 64 位引擎开关）、`queryParamsForPreviousComponent()`（向上游解码器请求 `HW_TEXTURE_READ` usage）。 |
| `FilterInterface` | 注册组件名 `c2.rife.memc.fsr`（`DOMAIN_VIDEO` / `KIND_OTHER`）、输入/输出参数及 `C2PortBlockPoolsTuning::output`；提供 `getPoolId()` 与 `setOutputGeometry()`。 |
| `ScopedUnwrappedHandle` | RAII 封装 `UnwrapNativeCodec2GrallocHandle` + `_UnwrapNativeCodec2GrallocMetadata`，自动 `native_handle_delete`。 |
| `fetchGraphicBlockWithRetry()` | 从 `C2BlockPool` 请求 `HAL_PIXEL_FORMAT_RGBA_8888` 块（usage = `HW_RENDER \| HW_TEXTURE \| HW_COMPOSER`），遇 `C2_BLOCKING` 自动退避重试并响应 flush/stop。 |
| `processPair()` | 按请求 `poolId` 缓存并查询 `C2BlockPool`（遇 `C2_NOT_FOUND` 回退至 `BASIC_GRAPHIC`）；裁剪并校验 `srcCrop`；等待 `currBlock.fence()`；分配 `origBlock` 和可选 `midBlock`；调用 `rife_ipc_client_process_pair()`；按比例 `scaleCrop()` 共享生成输出 `C2Buffer` 对。 |
| `RifeFilter::processLoop()` | 独立工作线程：每 250ms 刷新引擎配置；空 `inputs`（非 flush/EOS）直接透传且保护 `prevBuffer`/`emaDeltaUs` 历史；对 `frameIndex==INT64_MAX && customOrdinal==0` 异步帧对齐 `customOrdinal=timestamp`；计算帧间隔 EMA 与 FPS 门限决定 `wantRife`；产出 `midWork`（带 `FLAG_INCOMPLETE` 与 `prevTsUs + dtUs/2`）和 `work` 并回调 `listener->onWorkDone_nb()`；内置限频 `RifeFilterPlugin` 诊断日志。 |

### 4.5 64 位 Binder 服务与调度编排 — [src/engine/rife_service.c](file:///d:/900692/Desktop/gemini工程/rife/src/engine/rife_service.c)

| 函数 | 职责与实现要点 |
| :--- | :--- |
| `read_ahb_from_parcel()` | 从 `AParcel` 读取元数据与 `native_handle_t`，透传 `out_meta->stride` 调用 `AHardwareBuffer_createFromHandle(..., METHOD_REGISTER)` 零拷贝注册为 64 位 `AHardwareBuffer*`。 |
| `prepare_curr_slot()` | 管理 NPU 双槽历史：无前帧时重置历史；需要 RIFE 但历史未就绪时先下采样 `prev`；再通过 `mali_gles_downscale_to_rgb888()` 填充当前帧低分 RGB 槽。 |
| `render_pair()` | **核心异步重叠流水线**：当同时需要 `RIFE` 和 `orig` 输出时，先用 `mali_gles_begin_orig_stage()` 将原帧 `FSR(orig)` 异步投递给 Mali GL 线程，主线程同步做 `rknn_flow_compute_scene_sad()` 场景切换检测与 `rknn_flow_estimate()` NPU 推理；推理结束立即 `mali_gles_finish_orig_stage()` 汇合（无论成功与否必回收防悬垂）；若光流有效再调用 `mali_gles_process_gpu_stage()` 渲染 `Warp + FSR(mid)`；更新遥测 EMA 与计数。 |
| `process_frames()` / `dispatch_transaction()` | 持 `process_mutex` 实现单活跃流互斥（超时 `STREAM_IDLE_MS = 1500ms` 自动切换流），分发 5 类 Binder 事务并限频打印 `RifeService` 日志。 |
| `rife_service_register()` / `rife_service_destroy()` | 通过 `AServiceManager_addService()` 注册 `rife.memc.engine` 并启动 `ABinderProcess_startThreadPool()`；析构时等待全部 `in_flight` 事务安全退出。 |

### 4.6 RKNPU2 光流推理引擎 — [src/engine/rknn_flow.c](file:///d:/900692/Desktop/gemini工程/rife/src/engine/rknn_flow.c)

| 函数 | 职责与实现要点 |
| :--- | :--- |
| `load_runtime()` / `query_model()` | `dlopen("/vendor/lib64/librknnrt.so")` 动态绑定全部 API；查询 SDK/Driver 版本及双输入/5通道输出张量形状（自动适配任意分辨率模型及 NHWC/NCHW 输出布局）。 |
| `rknn_flow_create()` | 以 `RKNN_FLAG_PRIOR_HIGH` 初始化 RKNN 上下文，预分配双槽 RGB888 缓冲 `rgb_slots[2]` 和浮点输出缓冲 `raw_out_float`。 |
| `rknn_flow_compute_scene_sad()` | 以步长 4 采样计算相邻两帧低分 RGB 平均绝对差（SAD），超过 `SCENE_SAD_THRESHOLD = 42.0` 判定为场景切换并跳过插帧防鬼影。 |
| `run_internal()` / `rknn_flow_estimate()` | 零拷贝提交两槽 `RKNN_TENSOR_UINT8 NHWC` 输入，执行 `rknn_run()`，将 5 通道结果拆分为 `flow[out_w*out_h*4]`（`RGBA32F`）与 `mask[out_w*out_h]`（`R32F`），完成后翻转环形槽位 `curr_slot ^= 1`。 |

### 4.7 Mali-G52 GLES 3.0 渲染与着色器 — [src/engine/mali_gles.c](file:///d:/900692/Desktop/gemini工程/rife/src/engine/mali_gles.c) & [src/shaders/rife_fsr_shaders.h](file:///d:/900692/Desktop/gemini工程/rife/src/shaders/rife_fsr_shaders.h)

| 函数 / 着色器 | 职责与实现要点 |
| :--- | :--- |
| `RIFE_SHADER_FULLSCREEN_TRI_VERT` | GLES 3.0 全屏单三角形顶点着色器（无 VBO，`gl_VertexID` 生成 `vUv`，底边映射 Android 第 0 行）。 |
| `RIFE_SHADER_DOWNSCALE_{OES,2D}_FRAG` | `mediump` 下采样着色器，将解码器 NV12 `samplerExternalOES` 直接转 RGB 输出到 `downscale_tex`。 |
| `RIFE_SHADER_WARP_BODY` | `mediump` FP16 光流 Warp 片段着色器：采样 `uFlow`（`RGBA16F`）和 `uMask`（`R16F`），双线性采样 `uImg0`/`uImg1` 后执行 `mix(c1, c0, m)`。 |
| `RIFE_SHADER_FSR1_BODY` | `mediump` FP16 直写 FBO 片段着色器：支持 `--demo-split` 青色分屏线；硬件双线性缩放 + 5-tap BT.709 亮度域 AMD FSR 1.0 RCAS（`uTapStep = max(1/dst, 0.65/src)` 自适应采样跨度，`-0.1875` 视频限幅 + `smoothstep` 降噪 Coring）。 |
| `init_gl()` / `init_programs()` | 在独立 `gl_worker` 线程创建 EGL 3.2/3.0 Pbuffer 上下文，一次性关闭深度/模板/混合/裁剪，编译链接 6 个 Program 并缓存全部 Uniform Location。 |
| `attach_color()` | 绑定目标纹理（内部纹理或输出 `EGLImage`）到 FBO 后立即调用 `glInvalidateFramebuffer(target, 1, &GL_COLOR_ATTACHMENT0)` 避免 Mali TBDR 回读旧帧。 |
| `import_image()` / `release_image()` | 通过 `eglGetNativeClientBufferANDROID` + `eglCreateImageKHR` + `glEGLImageTargetTexture2DOES` 零拷贝绑定输入（`GL_TEXTURE_EXTERNAL_OES`）与输出（`GL_TEXTURE_2D`）。 |
| `mali_gles_downscale_to_rgb888()` | 同步执行下采样与 `glReadPixels` 解包为 RGB888 供 NPU 使用。 |
| `mali_gles_begin_orig_stage()` / `mali_gles_finish_orig_stage()` | 异步投递并回收原帧 `FSR(orig)` 任务，内部通过 `AHardwareBuffer_acquire/release` 保证跨线程生命周期安全。 |
| `render_task()` / `mali_gles_process_gpu_stage()` | 纯 RIFE 1:1 模式单 Pass 直接 Warp 到 `mid` EGLImage；启用 FSR/缩放/分屏时两 Pass（`Warp → warp_mid_tex` 再 `FSR → mid EGLImage`）；全流程仅尾部一次 `glFinish()`。 |
| `mali_gles_run_benchmark()` | 复用与线上完全一致的异步重叠流水线，输出 `Downscale / RKNPU2 / Warp / FSR Mid / FSR Orig / Total` 六维耗时，并支持导出 4 张 PPM 画质检查图。 |

### 4.8 顶层悬浮 HUD — [src/hud/rife_hud.c](file:///d:/900692/Desktop/gemini工程/rife/src/hud/rife_hud.c) & [src/hud/hud_surface_bridge.cpp](file:///d:/900692/Desktop/gemini工程/rife/src/hud/hud_surface_bridge.cpp)

| 函数 | 职责与实现要点 |
| :--- | :--- |
| `rife_hud_query_display_size()` | 通过 `SurfaceComposerClient::getActiveDisplayMode` 获取当前物理分辨率（默认兜底 `1920×1080`）。 |
| `rife_hud_surface_create()` | 创建 `RGBA_8888` `SurfaceControl`（`Z = 0x7FFFFF00`、`setTrustedOverlay(true)`），不附加 `InputWindowInfo` 实现天然点击穿透。 |
| `draw_pill()` + `pill_cache` | 仅当状态强调色变化（待机蓝 / 活跃绿 / 暂停琥珀）时计算一次 780×46 圆角 SDF 胶囊背景并缓存；常规 250ms 刷新直接 `memcpy` 背景，再叠加呼吸灯 `draw_led()` 和 2× 放大 8×8 点阵字 `draw_line()`。 |

---

## 5. 目前已完成的事情与实机验证记录

### 5.1 工程里程碑

- [x] **完整代码实现与编译链路打通**：完成 C11 引擎 + 32 位 Codec2 插件 + HUD + 打包脚本全链路；在 `v909` Android 12L 源码树编译打包为单文件 `rife_memc_bundle`（`6,498,661 B`，含 `rife_memc` 84KB + `libc2filterplugin.so` 83KB + `rife_v46_block0_256x160_rk3568.rknn` 6.33MB）。
- [x] **离线 `--bench` 算法正确性验证**：在 RK3568B2 实机跑通 NPU + GPU 基准并导出 4 张对比图，目视确认 RIFE 中间帧圆环精准落在 `(+7, +3)` 半程位置，无鬼影、无色偏、无倒置，FSR 边缘锐利。
- [x] **全系统实时视频链路打通**：在 RK3568B2 实机上成功拦截 `com.dnake.hospital` 的 H.264 硬件解码流（实测覆盖 `672×512 → 1344×1024` 与 `1920×1088 → 1920×1088` 两种分辨率），走 HWC2 硬件合成（`Device | Device`，AFBC 压缩），顶部绿色 HUD 正常悬浮显示。
- [x] **Wave 5 GPU/调度/HUD 性能优化实机落地**：
  - 1080p 单帧 FSR 耗时从 **95~144 ms** 骤降至 **17.92 ms**（提升 **5~8×**）。
  - 1080p 实时视频已恢复连续彩色全屏播放（SurfaceFlinger 实测 `24.5 fps`，`calls=433+ / RIFE=208+ / FSR=641+ / pass=0`，0 报错，已通过实机截屏验证画质与色彩）。

### 5.2 已定位并根治的关键平台问题汇总

| # | 问题现象 | 实证根因 | 最终修复 |
| :-: | :--- | :--- | :--- |
| 1 | Soong 构建报 `external/elfutils/version.h` 缺失 | 精简源码树软链目标缺失 | 在 Linux 编译机从 `version.h.in` 生成目标文件（`183`） |
| 2 | C11 编译 `binder_parcel.h` 报 `char16_t` 未定义 | Android 12L 头文件遗漏 `<uchar.h>` | [rife_ipc.h](file:///d:/900692/Desktop/gemini工程/rife/src/common/rife_ipc.h#L6) 前置 `#include <uchar.h>` |
| 3 | OverlayFS 挂载报 `File exists` 或 `umask` 权限受限 | 残留目录与 PTY `umask 0077` | [main.c](file:///d:/900692/Desktop/gemini工程/rife/src/main.c#L293-L320) 复用目录并显式 `chmod(0755)` |
| 4 | 挂载 OverlayFS 后系统播放器崩溃 `mali_gralloc: Buffer not registered` | 挂载 `/vendor/lib` 改变 `st_dev`，`mediaserver` 加载了双份 `mapper@4.0-impl-bifrost.so` | [main.c](file:///d:/900692/Desktop/gemini工程/rife/src/main.c#L325-L340) 通过 `orig_hw` 反向 bind mount 保留原 `/vendor/lib/hw` 的 `(dev, ino)` |
| 5 | 系统自带播放器不走 Codec2 插件 | Rockchip 默认 `MediaPlayer` 路由到 `RockitPlayer` 绕过 Codec2 | 设置 `setprop use_nuplayer true` 切至 `NuPlayer → c2.rk.*` |
| 6 | 插件 `GetCodec2BlockPool(poolId=20)` 返回 `C2_NOT_FOUND (2)` | `android.hardware.media.c2@1.1-service` 静态编入旧 `C2Store.cpp` 劫持了符号，池建在 `libcodec2_vndk.so` 而查在主程序空缓存 | [rife_filter_plugin.cpp](file:///d:/900692/Desktop/gemini工程/rife/src/plugin/rife_filter_plugin.cpp#L367-L401) 失败回退 `BASIC_GRAPHIC` 并缓存，加 `HW_COMPOSER` usage |
| 7 | `wantRife` 恒为 0，且异步帧 PTS 异常 | `C2RKMpiDec` 穿插 `inBuf=0` 空 work 清空了 `prevBuffer`；`frameIndex=INT64_MAX, customOrdinal=0` 经 `PassingListener` 使 PTS 归零 | [rife_filter_plugin.cpp](file:///d:/900692/Desktop/gemini工程/rife/src/plugin/rife_filter_plugin.cpp#L723-L751) 空 work 透传保历史 + 补齐 `customOrdinal = timestamp` |
| 8 | 服务端 `AHardwareBuffer_createFromHandle` 报 `rc=3` | Mali Gralloc4 缓冲内部 `stride=0`，`validateBufferSize` 仅放行 `in_stride == 0` | [rife_service.c](file:///d:/900692/Desktop/gemini工程/rife/src/engine/rife_service.c#L99-L106) 原样透传 `out_meta->stride` |
| 9 | 实时播放卡在首帧黑屏（`NuPlayer` 掉帧 `99.94%`） | Wave 1-4 Compute Shader + 256×160 NPU 耗时 `95~260ms`，远超 25fps 音频时钟 `40ms` 预算 | Wave 5 改写为直写 EGLImage FBO `mediump` FP16 Fragment Shader + NPU/GPU 异步重叠，1080p FSR 降至 `17.9ms`，视频恢复正常播放 |

---

## 6. 未来需要做的事情（后续路线图）

### P0 — 攻克 RIFE 全程零掉帧真 50/60fps（当前最大性能瓶颈）
1. **压低 RKNPU2 光流推理耗时（当前默认 `256×160` 约 `52~55 ms` → 目标 `< 18 ms`）**：
   - **短期最快方案**：用现有 [tools/export_rife_rknn.py](file:///d:/900692/Desktop/gemini工程/rife/tools/export_rife_rknn.py) 导出 **`160×96`** 模型（像素与 MAC 降为 `0.375×`，预计 NPU 耗时降至 `~18~20 ms`），并对比 `--quant hybrid` 与全 `--quant int8` 的速度与画质。
   - **中长期高画质高速方案**：使用 `tools/export_rife_rknn.py --arch student_lite`（轻量 `MicroIFNet`）基于 `RIFE v4.25_lite` 做知识蒸馏训练，预计在 `256×160`/`320×192` 下可达 `~8~12 ms`。
2. **优化 RIFE 阶段 1080p GPU 耗时（当前 RIFE+双路 FSR 总 `gpu_ms ≈ 54 ms`）**：
   - 进一步测量 1080p 下 `Warp`、`FSR Mid`、`FSR Orig` 各自占比，排查 AFBC / 外部 YUV OES 多次采样开销；必要时在 1080p 模式下对 `mid` 帧探索单 Pass 轻量化 Warp+锐化融合，或在 RIFE 开启时给 `mid` 帧使用轻量拷贝以将单对帧端到端压进 `33.3 ms`（30→60fps）与 `40 ms`（25→50fps）预算内。

### P1 — 实时播放体验与工程鲁棒性完善
3. **动态帧预算自适应保护**：
   - 当连续检测到单帧/对帧耗时超过源帧间隔（如接近音频时钟掉帧阈值）时，自动降级为仅 FSR1 或动态跳插帧，彻底避免 `NuPlayer` 出现大面积掉帧或音画不同步。
4. **HUD 显示细节微调**：
   - 当前 `1920x1088->1920x1088` 分辨率文本较长，胶囊宽度 `780 px` 末尾将 `GPU 41.3ms` 截掉了 `ms` 两个字符；将 [src/hud/rife_hud.c](file:///d:/900692/Desktop/gemini工程/rife/src/hud/rife_hud.c#L372) 默认宽度调整为 `840~860 px` 或精简同分辨率文案（如 `1920x1088` 替代 `1920x1088->1920x1088`）。
5. **OverlayFS 异常残留自恢复**：
   - 在 [src/main.c](file:///d:/900692/Desktop/gemini工程/rife/src/main.c) `overlay_setup()` 前自动检查 `/proc/mounts` 是否残留旧 `/vendor/lib` OverlayFS 挂载（例如上次被 `kill -9` 强杀），自动先清理再挂载，避免报 `Invalid argument`。
6. **运行时交互/热切换与 `use_nuplayer` 管理**：
   - 增加轻量控制通道（如 UNIX socket 或信号）支持运行期热切换 `--demo-split`、RIFE/FSR 开关和锐化强度；可选在启动时自动记录并开启 `use_nuplayer=true`，退出时自动恢复原值。

### P2 — 系统级产品化落地
7. **去掉临时 OverlayFS，直接集成到系统镜像**：
   - 将 `libc2filterplugin.so` 直接预置到 `/vendor/lib/`，`rife_memc` 与 `.rknn` 预置到 `/system/bin/` 与 `/vendor/etc/rife/`，配置 `init.rc` 服务与对应 SELinux 策略（`rife_memc` 域访问 `/dev/binder`、`rknpu`、`SurfaceFlinger` 与 `mediacodec` 域跨进程传递 DMA-BUF）。
8. **多播放器与收尾清理**：
   - 评估是否需在产品固件中默认启用 NuPlayer 或为特定 App 白名单生效；测试完毕后记得清理/恢复编译机临时备份（如 `external/angle/Android.bp.bak`）及板端临时测试属性。
