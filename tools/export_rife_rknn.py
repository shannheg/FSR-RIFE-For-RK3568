#!/usr/bin/env python3
"""
Export RIFE optical flow estimator for RK3568B2 (RKNPU2 v1.4.0, INT8 + FP16 hybrid quant).

Key RK3568B2 adaptations:
  1. Removes GridSample (unsupported on RKNPU2 1.4.0) by exporting a single-shot
     no-inner-warp optical flow + occlusion mask network:
       - --arch block0       : Zero-training! Extracts pretrained block0 from
                               models/weights/rife_v4.6/flownet.pkl and folds
                               constant timestep=0.5 into conv0 bias.
       - --arch student_lite : Ultra-lightweight Micro-IFNet (~1.4 GMACs @ 320x192)
                               designed for knowledge distillation from rife_v4.25_lite.
  2. Dual RGB inputs (img0, img1) in NHWC uint8 layout so the RK3568B2 runtime can
     zero-copy reuse the previous frame's ring-buffer dma_buf without CPU concat.
  3. Outputs a single 5-channel tensor [1, 5, H, W]:
       - ch 0..1 : flow_t0 (dx, dy in low-res pixel units)
       - ch 2..3 : flow_t1 (dx, dy in low-res pixel units)
       - ch 4    : mask in [0, 1] (after Sigmoid)
  4. Converts ONNX -> RKNN (target_platform='rk3568') with hybrid quantization:
       - Conv backbone runs in INT8 (1.0 TOPS peak throughput)
       - Final flow/mask output layers stay in FP16 to prevent sub-pixel jitter.

Usage on Linux x86_64 build server (Python 3.8 + PyTorch + rknn-toolkit2 1.4.0):
  # Step A: Export ONNX (works on Windows or Linux with PyTorch)
  python3 tools/export_rife_rknn.py --arch block0 --width 256 --height 160 --onnx-only

  # Step B: Export ONNX + Convert to RK3568 hybrid-quant RKNN (Linux + rknn-toolkit2)
  python3 tools/export_rife_rknn.py --arch block0 --width 256 --height 160 --quant hybrid \
      --calib-dir ./calib_pairs --output models/rife_v46_block0_256x160_rk3568.rknn
"""

import argparse
import os
import sys
import glob
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)


# 从预训练 RIFE v4.6 提取单次前向无 GridSample 的 block0 光流+掩码网络，并将常量时间步折叠进首层偏置。
def build_block0_module(weights_path: str, fold_timestep: float = 0.5):
    """
    Build a standalone single-shot optical flow + mask network from pretrained
    RIFE v4.6 block0 (no inner grid_sample). Folds constant timestep into conv0 bias.
    """
    import torch
    import torch.nn as nn

    # 构造带 LeakyReLU(0.2) 激活的标准 2D 卷积基础块。
    def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1):
        return nn.Sequential(
            nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size,
                      stride=stride, padding=padding, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    class ResConv(nn.Module):
        # 初始化 RIFE 带通道缩放参数 beta 的残差卷积块。
        def __init__(self, c):
            super().__init__()
            self.conv = nn.Conv2d(c, c, 3, 1, 1, bias=True)
            self.beta = nn.Parameter(torch.ones((1, c, 1, 1)))
            self.relu = nn.LeakyReLU(0.2, inplace=True)

        # 前向计算：对卷积输出按 beta 缩放后与输入残差相加并经 LeakyReLU 激活。
        def forward(self, x):
            return self.relu(self.conv(x) * self.beta + x)

    class RifeBlock0DualInput(nn.Module):
        """
        Dual-input [1, 3, H, W] x 2 -> [1, 5, H, W] (flow_t0.xy, flow_t1.xy, sigmoid(mask)).
        RKNN Toolkit2 automatically handles NHWC uint8 -> NCHW float [0, 1] via mean/std.
        """
        # 初始化双输入 RIFE block0 网络结构（编码卷积、8 个残差块及上采样输出头）。
        def __init__(self, c=192):
            super().__init__()
            # Folded from 7ch (img0[3], img1[3], t[1]) to 6ch (img0[3], img1[3])
            self.conv0 = nn.Sequential(
                conv(6, c // 2, 3, 2, 1),
                conv(c // 2, c, 3, 2, 1),
            )
            self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
            self.lastconv = nn.Sequential(
                nn.ConvTranspose2d(c, 4 * 6, 4, 2, 1),
                nn.PixelShuffle(2),
            )

        # 前向推理：拼接双帧图像并输出 5 通道张量（4 通道双向光流 + 1 通道 Sigmoid 掩码）。
        def forward(self, img0, img1):
            x = torch.cat((img0, img1), dim=1)
            feat = self.conv0(x)
            feat = self.convblock(feat)
            tmp = self.lastconv(feat)
            flow = tmp[:, :4, :, :]
            mask = torch.sigmoid(tmp[:, 4:5, :, :])
            return torch.cat((flow, mask), dim=1)

    model = RifeBlock0DualInput(c=192)
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Pretrained weights not found: {weights_path}")

    state = torch.load(weights_path, map_location="cpu")
    # Strip optional DataParallel 'module.' prefix and extract 'block0.*'
    clean = {}
    for k, v in state.items():
        nk = k.replace("module.", "")
        if nk.startswith("block0."):
            clean[nk[len("block0."):]] = v

    # Fold 7th input channel (constant timestep=0.5) into conv0.0 bias
    w7 = clean["conv0.0.0.weight"]  # [96, 7, 3, 3]
    b7 = clean["conv0.0.0.bias"]    # [96]
    w6 = w7[:, :6, :, :].clone()
    # For constant plane t=0.5, conv contribution is sum(w_t) * 0.5
    b6 = b7 + w7[:, 6, :, :].sum(dim=(1, 2)) * float(fold_timestep)
    clean["conv0.0.0.weight"] = w6
    clean["conv0.0.0.bias"] = b6

    missing, unexpected = model.load_state_dict(clean, strict=True)
    assert not missing and not unexpected, f"State dict mismatch: {missing}, {unexpected}"
    model.eval()
    return model


# 构建面向 RK3568 NPU 原生算子的超轻量蒸馏学生网络 MicroIFNet 并加载可选权重。
def build_student_lite_module(weights_path: str = None):
    """
    Ultra-lightweight Single-Shot Micro-IFNet (~1.4 GMACs @ 320x192, ~6-10ms on RK3568 NPU).
    Uses only RK3568 NPU-native ops: Conv, LeakyReLU, Add, ConvTranspose, DepthToSpace, Sigmoid.
    Train/distill against rife_v4.25_lite teacher before production deployment.
    """
    import torch
    import torch.nn as nn

    # 构造 2D 卷积 + LeakyReLU(0.2) 复合层，用于编码器与解码器特征融合。
    def conv_lrelu(in_c, out_c, k=3, s=1, p=1):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, k, s, p, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    class LiteResBlock(nn.Module):
        # 初始化轻量级双层 3x3 残差卷积块。
        def __init__(self, c):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(c, c, 3, 1, 1, bias=True),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(c, c, 3, 1, 1, bias=True),
            )
            self.act = nn.LeakyReLU(0.2, inplace=True)

        # 前向计算：叠加残差分支并应用 LeakyReLU 激活。
        def forward(self, x):
            return self.act(x + self.net(x))

    class MicroIFNet(nn.Module):
        # 初始化 U-Net 风格的 MicroIFNet 编解码及光流/掩码预测头。
        def __init__(self):
            super().__init__()
            self.enc1 = conv_lrelu(6, 32, 3, 2, 1)    # H/2
            self.enc2 = conv_lrelu(32, 64, 3, 2, 1)   # H/4
            self.enc3 = conv_lrelu(64, 96, 3, 2, 1)   # H/8
            self.body = nn.Sequential(
                LiteResBlock(96),
                LiteResBlock(96),
                LiteResBlock(96),
                LiteResBlock(96),
            )
            self.up1 = nn.ConvTranspose2d(96, 64, 4, 2, 1)  # H/4
            self.fuse1 = conv_lrelu(128, 64, 3, 1, 1)
            self.up2 = nn.ConvTranspose2d(64, 32, 4, 2, 1)  # H/2
            self.fuse2 = conv_lrelu(64, 32, 3, 1, 1)
            # Flow head kept clean so hybrid_quant can pin it to FP16
            self.head = nn.Sequential(
                nn.ConvTranspose2d(32, 20, 4, 2, 1),        # H, 20ch
                nn.Conv2d(20, 5, 3, 1, 1),                  # H, 5ch (flow0, flow1, mask)
            )

        # 前向推理：多尺度下采样提取特征后经跳跃连接上采样，输出 4 通道光流与 1 通道掩码。
        def forward(self, img0, img1):
            x = torch.cat((img0, img1), dim=1)
            e1 = self.enc1(x)
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            b = self.body(e3)
            d1 = self.fuse1(torch.cat((self.up1(b), e2), dim=1))
            d2 = self.fuse2(torch.cat((self.up2(d1), e1), dim=1))
            out = self.head(d2)
            flow = out[:, :4, :, :]
            mask = torch.sigmoid(out[:, 4:5, :, :])
            return torch.cat((flow, mask), dim=1)

    model = MicroIFNet()
    if weights_path and os.path.isfile(weights_path):
        state = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state, strict=True)
    model.eval()
    return model


# 将 PyTorch 双输入光流模型导出为 opset 12 ONNX 文件，并校验计算图不含 GridSample 算子。
def export_onnx(model, width: int, height: int, onnx_path: str):
    import torch

    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    dummy0 = torch.randn(1, 3, height, width)
    dummy1 = torch.randn(1, 3, height, width)

    # RKNN Toolkit2 1.4.0 recommends ONNX opset 12
    torch.onnx.export(
        model,
        (dummy0, dummy1),
        onnx_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["img0", "img1"],
        output_names=["flow_mask"],
    )
    print(f"[OK] Exported ONNX (opset 12, {width}x{height}): {onnx_path}")

    try:
        import onnx
        m = onnx.load(onnx_path)
        onnx.checker.check_model(m)
        ops = sorted({n.op_type for n in m.graph.node})
        print(f"[INFO] ONNX op types ({len(ops)}): {', '.join(ops)}")
        assert "GridSample" not in ops, "GridSample found in ONNX graph!"
    except ImportError:
        print("[WARN] 'onnx' package not installed; skipped graph check.")


# 收集样例帧对并按需合成平移图像对，生成 RKNN 量化校准所需的双输入数据集列表文件。
def generate_calib_dataset(calib_dir: str, width: int, height: int, dataset_txt: str):
    """
    Create a two-input RKNN calibration dataset file (each line: '<img0_path> <img1_path>').
    Falls back to Practical-RIFE demo images + synthetic motion pairs if calib_dir is empty.
    """
    os.makedirs(calib_dir, exist_ok=True)
    pairs = []

    demo_dir = os.path.join(PROJECT_ROOT, "third_party", "Practical-RIFE", "demo")
    for a, b in [("I0_0.png", "I0_1.png"), ("I2_0.png", "I2_1.png"), ("i0.png", "i1.png")]:
        pa, pb = os.path.join(demo_dir, a), os.path.join(demo_dir, b)
        if os.path.isfile(pa) and os.path.isfile(pb):
            pairs.append((pa, pb))

    # Also pick up any user-supplied paired frames named *_0.png / *_1.png in calib_dir
    for p0 in sorted(glob.glob(os.path.join(calib_dir, "*_0.png"))):
        p1 = p0[:-6] + "_1.png"
        if os.path.isfile(p1):
            pairs.append((p0, p1))

    # Add a few synthetic shifted gradient/edge pairs so calibration covers diverse motion
    if len(pairs) < 8:
        try:
            import cv2
            rng = np.random.default_rng(42)
            for idx in range(8 - len(pairs)):
                base = np.zeros((height, width, 3), dtype=np.uint8)
                # Smooth background gradient + sharp shapes to exercise flow & edges
                gx = np.linspace(20, 235, width, dtype=np.uint8)[None, :]
                base[:, :, 0] = gx
                base[:, :, 1] = np.linspace(30, 220, height, dtype=np.uint8)[:, None]
                base[:, :, 2] = 128
                for _ in range(12):
                    x, y = int(rng.integers(10, width - 30)), int(rng.integers(10, height - 30))
                    w, h = int(rng.integers(12, 48)), int(rng.integers(12, 48))
                    color = tuple(int(c) for c in rng.integers(0, 255, size=3))
                    cv2.rectangle(base, (x, y), (x + w, y + h), color, -1)
                dx = int(rng.integers(-12, 13))
                dy = int(rng.integers(-8, 9))
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                shifted = cv2.warpAffine(base, M, (width, height), borderMode=cv2.BORDER_REPLICATE)
                f0 = os.path.join(calib_dir, f"synth_{idx:02d}_0.png")
                f1 = os.path.join(calib_dir, f"synth_{idx:02d}_1.png")
                cv2.imwrite(f0, base)
                cv2.imwrite(f1, shifted)
                pairs.append((f0, f1))
        except ImportError:
            pass

    if not pairs:
        raise RuntimeError("No calibration image pairs found and cv2 unavailable.")

    with open(dataset_txt, "w", encoding="utf-8") as f:
        for p0, p1 in pairs:
            f.write(f"{os.path.abspath(p0)} {os.path.abspath(p1)}\n")
    print(f"[OK] Calibration dataset ({len(pairs)} pairs): {dataset_txt}")
    return dataset_txt


# 使用 rknn-toolkit2 将 ONNX 模型按 fp16/int8/hybrid 模式转换为 RK3568 .rknn 模型（混合模式固定输出头为 FP16）。
def convert_to_rknn(onnx_path: str, rknn_path: str, quant_mode: str,
                    dataset_txt: str, width: int, height: int):
    """
    Convert ONNX -> RK3568 RKNN using rknn-toolkit2 1.4.0.
    Supports:
      - fp16   : full float16 (highest accuracy, ~2x slower than int8)
      - int8   : full asymmetric uint8/int8 (fastest, watch for sub-pixel flow jitter)
      - hybrid : INT8 backbone + FP16 final output layers (RECOMMENDED for RK3568B2!)
    """
    try:
        from rknn.api import RKNN
    except ImportError:
        print("[ERROR] rknn-toolkit2 is not installed in this Python environment.")
        print("        On your Linux x86_64 build server (Python 3.8), install:")
        print("        pip install third_party/rknn_toolkit2/packages/rknn_toolkit2-1.4.0_*-cp38-*.whl")
        sys.exit(2)

    os.makedirs(os.path.dirname(os.path.abspath(rknn_path)), exist_ok=True)
    rknn = RKNN(verbose=True)

    # Dual inputs: both RGB uint8 [0..255] -> [0.0..1.0] inside NPU pre-processing
    print("--> Config RKNN for target_platform='rk3568'")
    ret = rknn.config(
        mean_values=[[0, 0, 0], [0, 0, 0]],
        std_values=[[255, 255, 255], [255, 255, 255]],
        quantized_dtype="asymmetric_quantized-8",
        quantized_algorithm="normal",
        target_platform="rk3568",
        optimization_level=3,
    )
    if ret != 0:
        raise RuntimeError(f"rknn.config failed: {ret}")

    print(f"--> Loading ONNX: {onnx_path}")
    ret = rknn.load_onnx(
        model=onnx_path,
        inputs=["img0", "img1"],
        input_size_list=[[1, 3, height, width], [1, 3, height, width]],
        outputs=["flow_mask"],
    )
    if ret != 0:
        raise RuntimeError(f"rknn.load_onnx failed: {ret}")

    if quant_mode == "fp16":
        print("--> Building FP16 RKNN model...")
        ret = rknn.build(do_quantization=False)
        if ret != 0:
            raise RuntimeError(f"rknn.build (fp16) failed: {ret}")

    elif quant_mode == "int8":
        print("--> Building full INT8 RKNN model...")
        ret = rknn.build(do_quantization=True, dataset=dataset_txt)
        if ret != 0:
            raise RuntimeError(f"rknn.build (int8) failed: {ret}")

    elif quant_mode == "hybrid":
        print("--> Running Hybrid Quantization Step 1 (INT8 backbone + FP16 flow head)...")
        ret = rknn.hybrid_quantization_step1(dataset=dataset_txt, proposal=False)
        if ret != 0:
            raise RuntimeError(f"hybrid_quantization_step1 failed: {ret}")

        base_name = os.path.splitext(os.path.basename(onnx_path))[0]
        cfg_file = f"{base_name}.quantization.cfg"
        model_file = f"{base_name}.model"
        data_file = f"{base_name}.data"

        # Automatically pin the final flow/mask output tensors to float16
        # WITHOUT re-serializing quantize_parameters (rknn-toolkit2 1.4.0 forbids
        # any float-rounding drift on constant weight scales like convblock.0.beta!).
        if os.path.isfile(cfg_file):
            import re
            from ruamel.yaml import YAML

            with open(cfg_file, "r", encoding="utf-8") as f:
                cfg_text = f.read()

            yaml = YAML()
            cfg_data = yaml.load(cfg_text)
            qparams = cfg_data.get("quantize_parameters", {}) or {}
            layer_names = list(qparams.keys())

            fp16_candidates = [
                lname for lname in layer_names
                if lname not in ("img0", "img1")
                and not lname.endswith("_int8")
                and any(k in lname.lower() for k in (
                    "lastconv", "pixelshuffle", "depthtospace", "deconv",
                    "head", "flow_mask", "sigmoid", "concat", "slice", "convtranspose"
                ))
            ]
            fp16_targets = fp16_candidates[-6:] if fp16_candidates else ["flow_mask"]
            patch_block = "custom_quantize_layers:\n" + "".join(
                f"    {t}: float16\n" for t in fp16_targets
            )

            patched_cfg, n_sub = re.subn(
                r"^custom_quantize_layers:.*?(?=^quantize_parameters:)",
                patch_block,
                cfg_text,
                count=1,
                flags=re.S | re.M,
            )
            if n_sub == 0:
                patched_cfg = patch_block + cfg_text

            with open(cfg_file, "w", encoding="utf-8") as f:
                f.write(patched_cfg)
            print(f"[OK] Pinned output head layers to float16 in {cfg_file}: {fp16_targets}")

        print("--> Running Hybrid Quantization Step 2...")
        rknn.release()
        rknn = RKNN(verbose=True)
        ret = rknn.hybrid_quantization_step2(
            model_input=model_file,
            data_input=data_file,
            model_quantization_cfg=cfg_file,
        )
        if ret != 0:
            raise RuntimeError(f"hybrid_quantization_step2 failed: {ret}")
    else:
        raise ValueError(f"Unsupported quant_mode: {quant_mode}")

    print(f"--> Exporting RKNN: {rknn_path}")
    ret = rknn.export_rknn(rknn_path)
    if ret != 0:
        raise RuntimeError(f"rknn.export_rknn failed: {ret}")

    rknn.release()
    print(f"[DONE] RK3568 RKNN model ready: {rknn_path}")


# 解析命令行导出选项，依次执行网络构建、ONNX 导出、校准集生成及 RKNN 量化转换。
def main():
    parser = argparse.ArgumentParser(description="Export RIFE flow model for RK3568B2 NPU")
    parser.add_argument("--arch", choices=["block0", "student_lite"], default="block0",
                        help="block0=pretrained rife_v4.6 zero-training; student_lite=micro distilled net")
    parser.add_argument("--weights", default=os.path.join(
        PROJECT_ROOT, "models", "weights", "rife_v4.6", "flownet.pkl"))
    parser.add_argument("--width", type=int, default=256,
                        help="NPU optical-flow input width (must be multiple of 32; try 192/256/320)")
    parser.add_argument("--height", type=int, default=160,
                        help="NPU optical-flow input height (must be multiple of 32; try 128/160/192)")
    parser.add_argument("--onnx-out", default=None)
    parser.add_argument("--output", default=None, help="Output .rknn path")
    parser.add_argument("--quant", choices=["hybrid", "int8", "fp16"], default="hybrid")
    parser.add_argument("--calib-dir", default=os.path.join(PROJECT_ROOT, "models", "calib"))
    parser.add_argument("--onnx-only", action="store_true", help="Only export ONNX, skip RKNN step")
    args = parser.parse_args()

    assert args.width % 32 == 0 and args.height % 32 == 0, "width and height must be multiples of 32"

    tag = f"rife_{args.arch}_{args.width}x{args.height}"
    onnx_path = args.onnx_out or os.path.join(PROJECT_ROOT, "models", "export", f"{tag}.onnx")
    rknn_path = args.output or os.path.join(
        PROJECT_ROOT, "models", "export", f"{tag}_{args.quant}_rk3568.rknn")

    if args.arch == "block0":
        model = build_block0_module(args.weights, fold_timestep=0.5)
    else:
        model = build_student_lite_module(args.weights if os.path.isfile(args.weights) else None)

    export_onnx(model, args.width, args.height, onnx_path)

    if not args.onnx_only:
        dataset_txt = os.path.join(PROJECT_ROOT, "models", "export", "calib_dataset.txt")
        generate_calib_dataset(args.calib_dir, args.width, args.height, dataset_txt)
        convert_to_rknn(onnx_path, rknn_path, args.quant, dataset_txt, args.width, args.height)


if __name__ == "__main__":
    main()
