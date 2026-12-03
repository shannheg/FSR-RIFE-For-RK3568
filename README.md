# RK3568B2（v909）全局视频 RIFE + FSR 1.0

面向 Android 12L `v909` 的全局视频后处理原型。64 位 `rife_memc` 用 RKNPU2 估计双向光流，用 Mali-G52 GLES 完成 Warp 和 FSR 1.0。32 位 Codec2 组件 `c2.rife.memc.fsr` 通过 Binder NDK 传递 Gralloc 句柄。默认对 15–36 fps 的合格帧对插入中间帧，24/30 fps 视频目标为 48/60 fps。

命令行、打包格式、Binder IPC、输出尺寸策略、引擎和 HUD 绘制采用纯 C11。`rife_filter_plugin.cpp` 适配 Codec2 `FilterPlugin_V1` ABI，`hud_surface_bridge.cpp` 适配 SurfaceFlinger C++ ABI。HUD 是 `Z=0x7FFFFF00` 的置顶触控穿透浮窗，默认显示在顶部居中。用 `--hud-pos top-left|top-center|top-right` 调整位置，用 `--no-hud` 关闭。

## 目录结构

```text
rife/
├── Android.bp
├── README.md
├── src/
│   ├── main.c
│   ├── common/
│   │   ├── bundle_format.c / bundle_format.h
│   │   └── rife_ipc.c / rife_ipc.h
│   ├── engine/
│   │   ├── mali_gles.c / mali_gles.h
│   │   ├── rife_service.c / rife_service.h
│   │   └── rknn_flow.c / rknn_flow.h
│   ├── hud/
│   │   ├── hud_surface_bridge.cpp / hud_surface_bridge.h
│   │   └── rife_hud.c / rife_hud.h
│   ├── plugin/rife_filter_plugin.cpp
│   └── shaders/rife_fsr_shaders.h
├── tools/
│   ├── build_and_pack.sh
│   ├── export_rife_rknn.py
│   └── pack_bundle.py
├── models/weights/
│   ├── RIFE_v4.6.zip
│   ├── RIFE_v4.25_lite.zip
│   ├── rife_v4.6/
│   └── rife_v4.25_lite/
└── third_party/
    ├── codec2_headers/
    │   ├── FilterPlugin.h
    │   └── SampleFilterPlugin.cpp
    ├── fsr1/
    ├── Practical-RIFE/
    ├── rga_rk356x/
    ├── rknpu2_rk356x/
    └── rknn_toolkit2/
```

## Linux 编译机

在 `rife` 的上级目录执行以下命令，按提示填入 `v909` 源码绝对路径，再从 `lunch` 菜单选择板卡对应的构建目标。

```bash
read -r -p 'v909 源码绝对路径: ' V909_ROOT
mkdir -p "$V909_ROOT/vendor/rife_memc"
cp -a rife/. "$V909_ROOT/vendor/rife_memc/"
cd "$V909_ROOT/vendor/rife_memc"

python3.8 -m venv /tmp/v909-rife-py38
source /tmp/v909-rife-py38/bin/activate
python -m pip install -r third_party/rknn_toolkit2/packages/requirements_cp38-1.4.0.txt
python -m pip install third_party/rknn_toolkit2/packages/rknn_toolkit2-1.4.0_22dcfef4-cp38-cp38-linux_x86_64.whl
python tools/export_rife_rknn.py --arch block0 --width 256 --height 160 --quant hybrid \
    --output models/rife_v46_block0_256x160_rk3568.rknn
deactivate

cd "$V909_ROOT"
source build/envsetup.sh
lunch
bash vendor/rife_memc/tools/build_and_pack.sh
```

脚本构建并校验 `$ANDROID_PRODUCT_OUT/system/bin/rife_memc`（AArch64）和 `$ANDROID_PRODUCT_OUT/vendor/lib/libc2filterplugin.so`（ARM32），再与 `.rknn` 打包为 `vendor/rife_memc/out/rife_memc_bundle`。可传入已有模型路径作为脚本的第一个参数。模型缺失时脚本报告打包失败，已生成的 ELF 可用于离线验证。

## RK3568B2 板端验证

从 `v909` 根目录执行。先用独立 ELF 验证无模型路径，再用 bundle 测 RKNPU2。两次 `--bench` 都会测单次 Downscale、Warp、FSR Mid 和 FSR Orig，报告每对帧是否满足 30→60 fps 的 33.33 ms 预算。离线 FSR 使用固定基准参数和 `--dst` 尺寸，`--no-rife` 时用零光流和 0.5 掩码。

```bash
adb push "$ANDROID_PRODUCT_OUT/system/bin/rife_memc" /data/local/tmp/rife_memc_gpu
adb shell chmod 0755 /data/local/tmp/rife_memc_gpu
adb shell /data/local/tmp/rife_memc_gpu --bench --no-rife --src 960x540 --dst 1920x1080 \
    --iters 30 --dump-dir /data/local/tmp/rife_bench_gpu

adb push vendor/rife_memc/out/rife_memc_bundle /data/local/tmp/rife_memc
adb shell chmod 0755 /data/local/tmp/rife_memc
adb shell /data/local/tmp/rife_memc --bench --src 960x540 --dst 1920x1080 --iters 30 --demo-split
adb pull /data/local/tmp/rife_bench ./rife_bench_out
```

输出图像为 `bench_in0.ppm`、`bench_in1.ppm`、`bench_mid_rife_fsr.ppm` 和 `bench_orig_fsr.ppm`。

在线注入需要具备 root 和 OverlayFS 的 `v909` 调试板，并要求 Codec2 进程能够看到 `/vendor/lib` 的挂载以及 `rife.memc.engine` Binder 服务。启动后打开使用板载 Codec2 解码的播放器，播放 24 或 30 fps 视频，观察 HUD、分屏和终端的 `[LIVE]` 计数。

```bash
adb root
adb wait-for-device
adb shell -t /data/local/tmp/rife_memc --hud-pos top-right --demo-split
```

播放时另开一个终端检查插件映射和 HUD 图层。按 `Ctrl+C` 退出后复查挂载与临时目录。

```bash
adb shell 'pid=$(pidof android.hardware.media.c2@1.1-service); grep libc2filterplugin.so /proc/$pid/maps'
adb shell dumpsys SurfaceFlinger --list | grep RifeFsrHud

# Ctrl+C 退出后执行
adb shell 'if grep -q " /vendor/lib overlay " /proc/mounts || \
    [ -e /data/local/tmp/rife_ovl ] || [ -e /data/local/tmp/rife_extract ]; then \
    echo "RIFE runtime residue"; exit 1; fi; echo "RIFE runtime cleaned"'
```

退出时先切换直通并关闭 HUD，再卸载 OverlayFS 并向 Codec2 发送 `SIGTERM`，由 Android `init` 拉起服务。`--no-inject` 可单独验证引擎注册和 HUD。在线切换可用 `--no-rife`、`--no-fsr` 和 `--passthrough`，完整参数见 `--help`。独立 ELF 可用 `--plugin` 和 `--model` 指定板上文件。
