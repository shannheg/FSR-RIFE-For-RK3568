#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "hud/rife_hud.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "hud/hud_surface_bridge.h"

#define RIFE_HUD_Z_LAYER ((int32_t)0x7FFFFF00)
#define HUD_REFRESH_NS 250000000L

typedef struct HudPixel {
    uint8_t r, g, b, a;
} HudPixel;

_Static_assert(sizeof(HudPixel) == 4, "RGBA_8888 requires four bytes per pixel");

struct RifeHudOverlay {
    const RifeEngineService* svc;
    RifeHudSurface* surface;
    ANativeWindow* win;
    int width;
    int height;
    HudPixel* pill_cache;
    HudPixel pill_cache_accent;
    bool pill_cache_valid;
    pthread_t thread;
    pthread_mutex_t mutex;
    pthread_cond_t wake;
    bool stop;
};

/* Printable ASCII. Each byte is one row with bit 0 at the left edge. */
static const uint8_t font_8x8['~' - ' ' + 1][8] = {
    [' ' - ' '] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},
    ['!' - ' '] = {0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04, 0x00},
    ['"' - ' '] = {0x0a, 0x0a, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00},
    ['#' - ' '] = {0x0a, 0x0a, 0x1f, 0x0a, 0x1f, 0x0a, 0x0a, 0x00},
    ['$' - ' '] = {0x04, 0x1e, 0x05, 0x0e, 0x14, 0x0f, 0x04, 0x00},
    ['%' - ' '] = {0x23, 0x13, 0x08, 0x04, 0x32, 0x31, 0x00, 0x00},
    ['&' - ' '] = {0x06, 0x09, 0x05, 0x02, 0x15, 0x09, 0x16, 0x00},
    ['\'' - ' '] = {0x04, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00},
    ['(' - ' '] = {0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08, 0x00},
    [')' - ' '] = {0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02, 0x00},
    ['*' - ' '] = {0x00, 0x04, 0x15, 0x0e, 0x15, 0x04, 0x00, 0x00},
    ['+' - ' '] = {0x00, 0x04, 0x04, 0x1f, 0x04, 0x04, 0x00, 0x00},
    [',' - ' '] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x02},
    ['-' - ' '] = {0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00, 0x00},
    ['.' - ' '] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00},
    ['/' - ' '] = {0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01, 0x00},
    ['0' - ' '] = {0x0e, 0x11, 0x19, 0x15, 0x13, 0x11, 0x0e, 0x00},
    ['1' - ' '] = {0x04, 0x06, 0x04, 0x04, 0x04, 0x04, 0x0e, 0x00},
    ['2' - ' '] = {0x0e, 0x11, 0x10, 0x08, 0x04, 0x02, 0x1f, 0x00},
    ['3' - ' '] = {0x0f, 0x10, 0x10, 0x0e, 0x10, 0x10, 0x0f, 0x00},
    ['4' - ' '] = {0x08, 0x0c, 0x0a, 0x09, 0x1f, 0x08, 0x08, 0x00},
    ['5' - ' '] = {0x1f, 0x01, 0x01, 0x0f, 0x10, 0x11, 0x0e, 0x00},
    ['6' - ' '] = {0x0c, 0x02, 0x01, 0x0f, 0x11, 0x11, 0x0e, 0x00},
    ['7' - ' '] = {0x1f, 0x10, 0x08, 0x04, 0x04, 0x02, 0x02, 0x00},
    ['8' - ' '] = {0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e, 0x00},
    ['9' - ' '] = {0x0e, 0x11, 0x11, 0x1e, 0x10, 0x08, 0x06, 0x00},
    [':' - ' '] = {0x00, 0x00, 0x04, 0x00, 0x04, 0x00, 0x00, 0x00},
    [';' - ' '] = {0x00, 0x00, 0x04, 0x00, 0x04, 0x04, 0x02, 0x00},
    ['<' - ' '] = {0x00, 0x08, 0x04, 0x02, 0x04, 0x08, 0x00, 0x00},
    ['=' - ' '] = {0x00, 0x00, 0x1f, 0x00, 0x1f, 0x00, 0x00, 0x00},
    ['>' - ' '] = {0x00, 0x02, 0x04, 0x08, 0x04, 0x02, 0x00, 0x00},
    ['?' - ' '] = {0x0e, 0x11, 0x10, 0x08, 0x04, 0x00, 0x04, 0x00},
    ['@' - ' '] = {0x1e, 0x21, 0x2d, 0x35, 0x1d, 0x01, 0x1e, 0x00},
    ['A' - ' '] = {0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11, 0x00},
    ['B' - ' '] = {0x0f, 0x11, 0x11, 0x0f, 0x11, 0x11, 0x0f, 0x00},
    ['C' - ' '] = {0x0e, 0x11, 0x01, 0x01, 0x01, 0x11, 0x0e, 0x00},
    ['D' - ' '] = {0x0f, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0f, 0x00},
    ['E' - ' '] = {0x1f, 0x01, 0x01, 0x0f, 0x01, 0x01, 0x1f, 0x00},
    ['F' - ' '] = {0x1f, 0x01, 0x01, 0x0f, 0x01, 0x01, 0x01, 0x00},
    ['G' - ' '] = {0x0e, 0x11, 0x01, 0x1d, 0x11, 0x11, 0x1e, 0x00},
    ['H' - ' '] = {0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11, 0x00},
    ['I' - ' '] = {0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e, 0x00},
    ['J' - ' '] = {0x1c, 0x08, 0x08, 0x08, 0x08, 0x09, 0x06, 0x00},
    ['K' - ' '] = {0x11, 0x09, 0x05, 0x03, 0x05, 0x09, 0x11, 0x00},
    ['L' - ' '] = {0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x1f, 0x00},
    ['M' - ' '] = {0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11, 0x00},
    ['N' - ' '] = {0x11, 0x13, 0x15, 0x19, 0x11, 0x11, 0x11, 0x00},
    ['O' - ' '] = {0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e, 0x00},
    ['P' - ' '] = {0x0f, 0x11, 0x11, 0x0f, 0x01, 0x01, 0x01, 0x00},
    ['Q' - ' '] = {0x0e, 0x11, 0x11, 0x11, 0x15, 0x09, 0x16, 0x00},
    ['R' - ' '] = {0x0f, 0x11, 0x11, 0x0f, 0x05, 0x09, 0x11, 0x00},
    ['S' - ' '] = {0x1e, 0x01, 0x01, 0x0e, 0x10, 0x10, 0x0f, 0x00},
    ['T' - ' '] = {0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x00},
    ['U' - ' '] = {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e, 0x00},
    ['V' - ' '] = {0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04, 0x00},
    ['W' - ' '] = {0x11, 0x11, 0x11, 0x15, 0x15, 0x1b, 0x11, 0x00},
    ['X' - ' '] = {0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11, 0x00},
    ['Y' - ' '] = {0x11, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x04, 0x00},
    ['Z' - ' '] = {0x1f, 0x10, 0x08, 0x04, 0x02, 0x01, 0x1f, 0x00},
    ['[' - ' '] = {0x0e, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0e, 0x00},
    ['\\' - ' '] = {0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10, 0x00},
    [']' - ' '] = {0x0e, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0e, 0x00},
    ['^' - ' '] = {0x04, 0x0a, 0x11, 0x00, 0x00, 0x00, 0x00, 0x00},
    ['_' - ' '] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f},
    ['`' - ' '] = {0x02, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},
    ['a' - ' '] = {0x00, 0x00, 0x0e, 0x10, 0x1e, 0x11, 0x1e, 0x00},
    ['b' - ' '] = {0x01, 0x01, 0x0f, 0x11, 0x11, 0x11, 0x0f, 0x00},
    ['c' - ' '] = {0x00, 0x00, 0x0e, 0x11, 0x01, 0x11, 0x0e, 0x00},
    ['d' - ' '] = {0x10, 0x10, 0x1e, 0x11, 0x11, 0x11, 0x1e, 0x00},
    ['e' - ' '] = {0x00, 0x00, 0x0e, 0x11, 0x1f, 0x01, 0x0e, 0x00},
    ['f' - ' '] = {0x0c, 0x12, 0x02, 0x0f, 0x02, 0x02, 0x02, 0x00},
    ['g' - ' '] = {0x00, 0x00, 0x1e, 0x11, 0x11, 0x1e, 0x10, 0x0e},
    ['h' - ' '] = {0x01, 0x01, 0x0f, 0x11, 0x11, 0x11, 0x11, 0x00},
    ['i' - ' '] = {0x04, 0x00, 0x06, 0x04, 0x04, 0x04, 0x0e, 0x00},
    ['j' - ' '] = {0x08, 0x00, 0x0c, 0x08, 0x08, 0x08, 0x09, 0x06},
    ['k' - ' '] = {0x01, 0x01, 0x11, 0x09, 0x07, 0x09, 0x11, 0x00},
    ['l' - ' '] = {0x06, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e, 0x00},
    ['m' - ' '] = {0x00, 0x00, 0x1b, 0x25, 0x25, 0x25, 0x25, 0x00},
    ['n' - ' '] = {0x00, 0x00, 0x0f, 0x11, 0x11, 0x11, 0x11, 0x00},
    ['o' - ' '] = {0x00, 0x00, 0x0e, 0x11, 0x11, 0x11, 0x0e, 0x00},
    ['p' - ' '] = {0x00, 0x00, 0x0f, 0x11, 0x11, 0x0f, 0x01, 0x01},
    ['q' - ' '] = {0x00, 0x00, 0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10},
    ['r' - ' '] = {0x00, 0x00, 0x0d, 0x13, 0x01, 0x01, 0x01, 0x00},
    ['s' - ' '] = {0x00, 0x00, 0x1e, 0x01, 0x0e, 0x10, 0x0f, 0x00},
    ['t' - ' '] = {0x02, 0x02, 0x0f, 0x02, 0x02, 0x12, 0x0c, 0x00},
    ['u' - ' '] = {0x00, 0x00, 0x11, 0x11, 0x11, 0x11, 0x1e, 0x00},
    ['v' - ' '] = {0x00, 0x00, 0x11, 0x11, 0x11, 0x0a, 0x04, 0x00},
    ['w' - ' '] = {0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0a, 0x00},
    ['x' - ' '] = {0x00, 0x00, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x00},
    ['y' - ' '] = {0x00, 0x00, 0x11, 0x11, 0x11, 0x1e, 0x10, 0x0e},
    ['z' - ' '] = {0x00, 0x00, 0x1f, 0x08, 0x04, 0x02, 0x1f, 0x00},
    ['{' - ' '] = {0x0c, 0x02, 0x02, 0x01, 0x02, 0x02, 0x0c, 0x00},
    ['|' - ' '] = {0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x00},
    ['}' - ' '] = {0x06, 0x08, 0x08, 0x10, 0x08, 0x08, 0x06, 0x00},
    ['~' - ' '] = {0x00, 0x00, 0x00, 0x12, 0x0d, 0x00, 0x00, 0x00},
};

/* 计算两个 8 位归一化无符号整数的定点数乘积（四舍五入除以 255）。 */
static uint8_t mul_unorm8(uint8_t value, uint8_t alpha)
{
    return (uint8_t)((value * alpha + 127) / 255);
}

/* 将非预乘 RGBA 颜色打包为 SurfaceFlinger 要求的预乘 Alpha RGBA 像素结构。 */
static HudPixel pack_premul_rgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a)
{
    return (HudPixel){mul_unorm8(r, a), mul_unorm8(g, a), mul_unorm8(b, a), a};
}

/* 按预乘 Alpha 的 Porter-Duff Source-Over 规则将前景像素混合到目标像素上。 */
static void blend_source_over(HudPixel* dst, HudPixel src)
{
    const uint8_t uncovered = 255 - src.a;
    dst->r = src.r + mul_unorm8(dst->r, uncovered);
    dst->g = src.g + mul_unorm8(dst->g, uncovered);
    dst->b = src.b + mul_unorm8(dst->b, uncovered);
    dst->a = src.a + mul_unorm8(dst->a, uncovered);
}

/* 将有向距离场（SDF）距离映射为 1 像素宽的抗锯齿覆盖度（0~255）。 */
static uint8_t sdf_coverage(float distance)
{
    const float a = fminf(fmaxf(0.5f - distance, 0.0f), 1.0f);
    return (uint8_t)(a * 255.0f + 0.5f);
}

/* 计算 ANativeWindow_Buffer 第 y 行像素数据的首地址指针。 */
static HudPixel* buffer_row(const ANativeWindow_Buffer* buf, int y)
{
    return (HudPixel*)buf->bits + (size_t)y * (size_t)buf->stride;
}

/* 使用圆角矩形 SDF 渲染抗锯齿半透明深色胶囊背景及状态色描边，结果供帧间缓存复用。 */
static void draw_pill(HudPixel* pixels, int width, int height, HudPixel accent)
{
    const float radius = 16.0f;
    const float half_w = 0.5f * width;
    const float half_h = 0.5f * height;

    for (int y = 0; y < height; ++y) {
        HudPixel* row = pixels + (size_t)y * (size_t)width;
        const float dy = fabsf(y + 0.5f - half_h) - (half_h - radius);
        const float outside_y = fmaxf(dy, 0.0f);
        for (int x = 0; x < width; ++x) {
            const float dx = fabsf(x + 0.5f - half_w) - (half_w - radius);
            const float outside_x = fmaxf(dx, 0.0f);
            const float distance = sqrtf(outside_x * outside_x + outside_y * outside_y) +
                                   fminf(fmaxf(dx, dy), 0.0f) - radius;
            const uint8_t outer = sdf_coverage(distance);
            if (outer == 0) {
                row[x] = (HudPixel){0};
                continue;
            }

            /* Fill and stroke cover disjoint parts of the pixel at each edge. */
            const uint8_t inner = sdf_coverage(distance + 1.5f);
            const HudPixel fill = pack_premul_rgba(12, 16, 24, mul_unorm8(210, inner));
            const HudPixel stroke = pack_premul_rgba(accent.r, accent.g, accent.b,
                                                    outer - inner);
            row[x] = (HudPixel){fill.r + stroke.r, fill.g + stroke.g,
                                fill.b + stroke.b, fill.a + stroke.a};
        }
    }
}

/* 在胶囊左侧通过圆形 SDF 绘制带呼吸脉冲透明度的状态指示灯（LED）。 */
static void draw_led(const ANativeWindow_Buffer* buf, HudPixel accent, uint8_t alpha)
{
    const int cx = 22;
    const int cy = buf->height / 2;
    const int reach = 8;
    for (int y = cy - reach; y < cy + reach; ++y) {
        HudPixel* row = buffer_row(buf, y);
        const float dy = y + 0.5f - cy;
        for (int x = cx - reach; x < cx + reach; ++x) {
            const float dx = x + 0.5f - cx;
            const uint8_t coverage = sdf_coverage(sqrtf(dx * dx + dy * dy) - 6.5f);
            blend_source_over(&row[x], pack_premul_rgba(accent.r, accent.g, accent.b,
                                                       mul_unorm8(alpha, coverage)));
        }
    }
}

/* 将 8x8 点阵字符按 2 倍放大光栅化绘制到窗口缓冲区的指定位置。 */
static void draw_glyph(const ANativeWindow_Buffer* buf, const uint8_t glyph[8],
                       int x, int y, int right, HudPixel color)
{
    for (int gy = 0; gy < 8; ++gy) {
        HudPixel* top = buffer_row(buf, y + 2 * gy);
        HudPixel* bottom = buffer_row(buf, y + 2 * gy + 1);
        for (int gx = 0; gx < 8 && x + 2 * gx < right; ++gx) {
            if (!(glyph[gy] & (1u << gx))) {
                continue;
            }
            const int px = x + 2 * gx;
            blend_source_over(&top[px], color);
            blend_source_over(&bottom[px], color);
            if (px + 1 < right) {
                blend_source_over(&top[px + 1], color);
                blend_source_over(&bottom[px + 1], color);
            }
        }
    }
}

/* 在 HUD 中央横向绘制带 1px 黑色投影的单行状态文本。 */
static void draw_line(const ANativeWindow_Buffer* buf, const char* line)
{
    const int right = buf->width - 14;
    const int y = (buf->height - 16) / 2;
    const HudPixel shadow = pack_premul_rgba(0, 0, 0, 172);
    const HudPixel text = pack_premul_rgba(244, 248, 255, 255);
    for (int x = 40; *line != '\0' && x < right; x += 13, ++line) {
        const unsigned char c = (unsigned char)*line;
        const uint8_t* glyph = font_8x8[(c >= ' ' && c <= '~' ? c : '?') - ' '];
        draw_glyph(buf, glyph, x + 1, y + 1, right, shadow);
        draw_glyph(buf, glyph, x, y, right, text);
    }
}

/* 根据引擎配置与实时遥测数据格式化 HUD 显示文案（模式、分辨率、NPU/GPU 耗时等）。 */
static void format_line(char* line, size_t cap, const RifeEngineConfig* cfg,
                        const RifeEngineTelemetry* tel)
{
    const char* mode = "PASS";
    if (cfg->rife_enabled && cfg->fsr_enabled) {
        mode = "RIFE+FSR";
    } else if (cfg->rife_enabled) {
        mode = "RIFE";
    } else if (cfg->fsr_enabled) {
        mode = "FSR1";
    }

    const char* split = cfg->demo_split ? " | SPLIT" : "";
    if (!cfg->enabled) {
        snprintf(line, cap, "%s PAUSED | PASSTHROUGH", mode);
    } else if (tel->stream_active && tel->last_src_w > 0) {
        snprintf(line, cap, "%s ON | %" PRIu32 "x%" PRIu32 "->%" PRIu32 "x%" PRIu32
                            " | NPU %.1fms GPU %.1fms%s",
                 mode, tel->last_src_w, tel->last_src_h, tel->last_dst_w, tel->last_dst_h,
                 (double)tel->ema_npu_ms, (double)tel->ema_gpu_ms, split);
    } else {
        snprintf(line, cap, "%s READY | WAITING FOR VIDEO | MAX %" PRIu32 "x%" PRIu32 "%s",
                 mode, cfg->max_out_width, cfg->max_out_height, split);
    }
}

/* 渲染并提交单帧 HUD：仅在状态色变更时重算胶囊缓存，按行拷贝后叠加呼吸 LED 与文本。 */
static bool render_frame(RifeHudOverlay* hud, unsigned phase)
{
    static const uint8_t pulse[] = {255, 239, 200, 161, 145, 161, 200, 239};
    RifeEngineConfig cfg;
    RifeEngineTelemetry tel;
    rife_service_get_config(hud->svc, &cfg);
    rife_service_get_telemetry(hud->svc, &tel);

    HudPixel accent = {56, 189, 248, 255};
    uint8_t led_alpha = 255;
    if (!cfg.enabled) {
        accent = (HudPixel){245, 158, 11, 255};
    } else if (tel.stream_active) {
        accent = (HudPixel){34, 229, 139, 255};
        led_alpha = pulse[phase % (sizeof(pulse) / sizeof(pulse[0]))];
    }

    char line[192];
    format_line(line, sizeof(line), &cfg, &tel);

    if (!hud->pill_cache_valid ||
        memcmp(&accent, &hud->pill_cache_accent, sizeof(accent)) != 0) {
        draw_pill(hud->pill_cache, hud->width, hud->height, accent);
        hud->pill_cache_accent = accent;
        hud->pill_cache_valid = true;
    }

    ANativeWindow_Buffer buf;
    if (ANativeWindow_lock(hud->win, &buf, NULL) != 0) {
        return false;
    }
    if (buf.bits == NULL || buf.width != hud->width || buf.height != hud->height ||
        buf.stride < buf.width || buf.format != WINDOW_FORMAT_RGBA_8888) {
        ANativeWindow_unlockAndPost(hud->win);
        return false;
    }

    const size_t row_bytes = (size_t)hud->width * sizeof(HudPixel);
    for (int y = 0; y < hud->height; ++y) {
        memcpy(buffer_row(&buf, y), hud->pill_cache + (size_t)y * (size_t)hud->width, row_bytes);
    }
    draw_led(&buf, accent, led_alpha);
    draw_line(&buf, line);
    return ANativeWindow_unlockAndPost(hud->win) == 0;
}

/* HUD 后台刷新线程：基于单调时钟每 250ms（4Hz）唤醒重绘一次悬浮状态条直至收到停止信号。 */
static void* update_hud(void* arg)
{
    RifeHudOverlay* hud = arg;
    struct timespec deadline;
    if (clock_gettime(CLOCK_MONOTONIC, &deadline) != 0) {
        return NULL;
    }

    unsigned phase = 0;
    pthread_mutex_lock(&hud->mutex);
    while (!hud->stop) {
        deadline.tv_nsec += HUD_REFRESH_NS;
        if (deadline.tv_nsec >= 1000000000L) {
            deadline.tv_nsec -= 1000000000L;
            ++deadline.tv_sec;
        }

        int status;
        do {
            status = pthread_cond_timedwait(&hud->wake, &hud->mutex, &deadline);
        } while (!hud->stop && status == 0);
        if (hud->stop || status != ETIMEDOUT || clock_gettime(CLOCK_MONOTONIC, &deadline) != 0) {
            break;
        }

        pthread_mutex_unlock(&hud->mutex);
        render_frame(hud, ++phase);
        pthread_mutex_lock(&hud->mutex);
    }
    pthread_mutex_unlock(&hud->mutex);
    return NULL;
}

/* 将错误信息安全写入调用方提供的错误字符串缓冲区。 */
static void set_error(char* buf, size_t cap, const char* message)
{
    if (buf != NULL && cap > 0) {
        snprintf(buf, cap, "%s", message);
    }
}

/* 创建并启动顶部状态 HUD 悬浮窗：计算停靠位置、创建 Surface、渲染首帧并拉起刷新线程。 */
RifeHudOverlay* rife_hud_start(const RifeEngineService* svc, RifeHudPosition pos,
                              char* err_buf, size_t err_cap)
{
    if (svc == NULL) {
        set_error(err_buf, err_cap, "HUD requires a live engine service");
        return NULL;
    }

    RifeHudOverlay* hud = calloc(1, sizeof(*hud));
    if (hud == NULL) {
        set_error(err_buf, err_cap, "Unable to allocate HUD overlay");
        return NULL;
    }
    hud->svc = svc;

    int disp_w, disp_h;
    rife_hud_query_display_size(&disp_w, &disp_h);
    hud->width = disp_w < 820 ? disp_w - 24 : 780;
    if (hud->width < 320) {
        hud->width = 320;
    }
    hud->height = 46;
    hud->pill_cache = malloc((size_t)hud->width * (size_t)hud->height * sizeof(HudPixel));
    if (hud->pill_cache == NULL) {
        set_error(err_buf, err_cap, "Unable to allocate HUD pill cache");
        goto fail_alloc;
    }

    int x = (disp_w - hud->width) / 2;
    if (pos == RIFE_HUD_POS_TOP_LEFT) {
        x = 16;
    } else if (pos == RIFE_HUD_POS_TOP_RIGHT) {
        x = disp_w - hud->width - 16;
    }
    if (x < 0) {
        x = 0;
    }

    hud->surface = rife_hud_surface_create("RifeFsrHud", hud->width, hud->height,
                                          x, 12, RIFE_HUD_Z_LAYER, err_buf, err_cap);
    if (hud->surface == NULL) {
        goto fail_alloc;
    }
    hud->win = rife_hud_surface_window(hud->surface);
    if (hud->win == NULL ||
        ANativeWindow_setBuffersGeometry(hud->win, hud->width, hud->height,
                                         WINDOW_FORMAT_RGBA_8888) != 0) {
        set_error(err_buf, err_cap, "Unable to configure HUD buffer geometry");
        goto fail_surface;
    }

    if (pthread_mutex_init(&hud->mutex, NULL) != 0) {
        set_error(err_buf, err_cap, "Unable to initialize HUD mutex");
        goto fail_surface;
    }

    pthread_condattr_t attr;
    int status = pthread_condattr_init(&attr);
    if (status == 0) {
        status = pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
        if (status == 0) {
            status = pthread_cond_init(&hud->wake, &attr);
        }
        pthread_condattr_destroy(&attr);
    }
    if (status != 0) {
        set_error(err_buf, err_cap, "Unable to initialize HUD condition variable");
        goto fail_mutex;
    }

    if (!render_frame(hud, 0)) {
        set_error(err_buf, err_cap, "Unable to post the first HUD frame");
        goto fail_cond;
    }
    if (pthread_create(&hud->thread, NULL, update_hud, hud) != 0) {
        set_error(err_buf, err_cap, "Unable to start HUD update thread");
        goto fail_cond;
    }
    return hud;

fail_cond:
    pthread_cond_destroy(&hud->wake);
fail_mutex:
    pthread_mutex_destroy(&hud->mutex);
fail_surface:
    rife_hud_surface_destroy(hud->surface);
fail_alloc:
    free(hud->pill_cache);
    free(hud);
    return NULL;
}

/* 停止 HUD 刷新线程、销毁 SurfaceFlinger 悬浮图层并释放缓存与结构体内存。 */
void rife_hud_stop(RifeHudOverlay* hud)
{
    if (hud == NULL) {
        return;
    }
    pthread_mutex_lock(&hud->mutex);
    hud->stop = true;
    pthread_cond_signal(&hud->wake);
    pthread_mutex_unlock(&hud->mutex);
    pthread_join(hud->thread, NULL);

    rife_hud_surface_destroy(hud->surface);
    pthread_cond_destroy(&hud->wake);
    pthread_mutex_destroy(&hud->mutex);
    free(hud->pill_cache);
    free(hud);
}
