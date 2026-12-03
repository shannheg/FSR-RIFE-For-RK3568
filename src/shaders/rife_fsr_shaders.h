#ifndef RIFE_FSR_SHADERS_H
#define RIFE_FSR_SHADERS_H

/*
 * RCAS is adapted from third_party/fsr1/ffx_fsr1.h.
 *
 * Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions.
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

/* 全屏三角形顶点着色器：无 VBO 仅靠 gl_VertexID 绘制 3 顶点覆盖全屏，底边对齐 Android 纹理第 0 行。 */
/* Draw three vertices. The bottom clip-space edge maps to Android texture row zero. */
static const char* const RIFE_SHADER_FULLSCREEN_TRI_VERT =
    "#version 300 es\n"
    "precision highp float;\n"
    "\n"
    "out highp vec2 vUv;\n"
    "\n"
    "void main() {\n"
    "    vec2 corner = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n"
    "    vUv = corner;\n"
    "    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);\n"
    "}\n";

/* 下采样片元着色器（OES 外部纹理版）：对解码器视频帧直接硬件双线性采样输出 RGB。 */
static const char* const RIFE_SHADER_DOWNSCALE_OES_FRAG =
    "#version 300 es\n"
    "#extension GL_OES_EGL_image_external_essl3 : require\n"
    "precision mediump float;\n"
    "\n"
    "in highp vec2 vUv;\n"
    "uniform mediump samplerExternalOES uSrc;\n"
    "layout(location = 0) out mediump vec4 fragColor;\n"
    "\n"
    "void main() {\n"
    "    fragColor = vec4(texture(uSrc, vUv).rgb, 1.0);\n"
    "}\n";

/* 下采样片元着色器（常规 2D 纹理版）：对 2D 纹理硬件双线性采样输出 RGB。 */
static const char* const RIFE_SHADER_DOWNSCALE_2D_FRAG =
    "#version 300 es\n"
    "precision mediump float;\n"
    "\n"
    "in highp vec2 vUv;\n"
    "uniform mediump sampler2D uSrc;\n"
    "layout(location = 0) out mediump vec4 fragColor;\n"
    "\n"
    "void main() {\n"
    "    fragColor = vec4(texture(uSrc, vUv).rgb, 1.0);\n"
    "}\n";

/* OES 外部纹理采样器头部定义，拼接在 WARP 或 FSR1 片元主体之前。 */
/* Use the matching sampler header before either fragment shader body. */
static const char* const RIFE_SHADER_FRAGMENT_HEADER_OES =
    "#version 300 es\n"
    "#extension GL_OES_EGL_image_external_essl3 : require\n"
    "#define RIFE_SRC_SAMPLER samplerExternalOES\n";

/* 常规 2D 纹理采样器头部定义，拼接在 WARP 或 FSR1 片元主体之前。 */
static const char* const RIFE_SHADER_FRAGMENT_HEADER_2D =
    "#version 300 es\n"
    "#define RIFE_SRC_SAMPLER sampler2D\n";

/* RIFE 双向光流形变与掩码融合片元主体：按 RGBA16F 光流采样前后帧并依 R16F 掩码混合出中间帧。 */
static const char* const RIFE_SHADER_WARP_BODY =
    "precision mediump float;\n"
    "\n"
    "in highp vec2 vUv;\n"
    "uniform mediump RIFE_SRC_SAMPLER uImg0, uImg1;\n"
    "uniform highp sampler2D uFlow; // RGBA16F, flow_t0.xy then flow_t1.xy\n"
    "uniform mediump sampler2D uMask; // R16F, already passed through sigmoid\n"
    "uniform highp vec2 uInvFlowScale;\n"
    "uniform highp float uFlowGain;\n"
    "layout(location = 0) out mediump vec4 fragColor;\n"
    "\n"
    "void main() {\n"
    "    highp vec4 fl = texture(uFlow, vUv) * uFlowGain;\n"
    "    highp vec2 uv0 = clamp(vUv + fl.xy * uInvFlowScale, 0.0, 1.0);\n"
    "    highp vec2 uv1 = clamp(vUv + fl.zw * uInvFlowScale, 0.0, 1.0);\n"
    "    mediump vec3 c0 = texture(uImg0, uv0).rgb;\n"
    "    mediump vec3 c1 = texture(uImg1, uv1).rgb;\n"
    "    mediump float m = texture(uMask, vUv).r;\n"
    "    fragColor = vec4(mix(c1, c0, m), 1.0);\n"
    "}\n";

/* AMD FSR 1.0 简化 5-tap Luma-Only RCAS 锐化片元主体（含去噪核与分屏对比线支持）。 */
static const char* const RIFE_SHADER_FSR1_BODY =
    "precision mediump float;\n"
    "\n"
    "in highp vec2 vUv;\n"
    "uniform mediump RIFE_SRC_SAMPLER uSrc;\n"
    "uniform highp vec2 uTapStep;\n"
    "uniform mediump float uSharpness;\n"
    "uniform mediump float uCoring;\n"
    "uniform highp float uDemoSplitX;\n"
    "layout(location = 0) out mediump vec4 fragColor;\n"
    "\n"
    "mediump float luma(mediump vec3 rgb) {\n"
    "    return dot(rgb, vec3(0.2126, 0.7152, 0.0722));\n"
    "}\n"
    "\n"
    "void main() {\n"
    "    if (uDemoSplitX > 0.0) {\n"
    "        if (abs(gl_FragCoord.x - uDemoSplitX) <= 1.0) {\n"
    "            fragColor = vec4(0.0, 1.0, 1.0, 1.0);\n"
    "            return;\n"
    "        }\n"
    "        if (gl_FragCoord.x < uDemoSplitX) {\n"
    "            fragColor = vec4(texture(uSrc, vUv).rgb, 1.0);\n"
    "            return;\n"
    "        }\n"
    "    }\n"
    "\n"
    "    mediump vec3 c = texture(uSrc, vUv).rgb;\n"
    "    if (uSharpness <= 0.001) {\n"
    "        fragColor = vec4(c, 1.0);\n"
    "        return;\n"
    "    }\n"
    "\n"
    "    mediump float y = luma(c);\n"
    "    mediump float n = luma(texture(uSrc, vUv + vec2(0.0, -uTapStep.y)).rgb);\n"
    "    mediump float s = luma(texture(uSrc, vUv + vec2(0.0,  uTapStep.y)).rgb);\n"
    "    mediump float w = luma(texture(uSrc, vUv + vec2(-uTapStep.x, 0.0)).rgb);\n"
    "    mediump float e = luma(texture(uSrc, vUv + vec2( uTapStep.x, 0.0)).rgb);\n"
    "\n"
    "    mediump float mn4 = min(min(n, s), min(w, e));\n"
    "    mediump float mx4 = max(max(n, s), max(w, e));\n"
    "    mediump float mn = min(mn4, y);\n"
    "    mediump float mx = max(mx4, y);\n"
    "    mediump float hitMin = mn / max(4.0 * mx4, 1e-4);\n"
    "    mediump float hitMax = (1.0 - mx) / min(4.0 * mn4 - 4.0, -1e-4);\n"
    "    mediump float coring = uCoring > 0.0\n"
    "        ? smoothstep(uCoring * 0.5, uCoring * 2.0, mx - mn)\n"
    "        : 1.0;\n"
    "    mediump float lobe = clamp(max(-hitMin, hitMax), -0.1875, 0.0)\n"
    "                        * clamp(uSharpness, 0.0, 1.0) * coring;\n"
    "    mediump float sharpY = (y + lobe * (n + s + w + e)) / (1.0 + 4.0 * lobe);\n"
    "    mediump vec3 rgb = clamp(c + vec3(sharpY - y), 0.0, 1.0);\n"
    "    fragColor = vec4(rgb, 1.0);\n"
    "}\n";

#endif
