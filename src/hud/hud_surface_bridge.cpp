#include "hud/hud_surface_bridge.h"

#include <cstdio>
#include <new>

#include <gui/Surface.h>
#include <gui/SurfaceComposerClient.h>
#include <gui/SurfaceControl.h>
#include <ui/DisplayMode.h>
#include <ui/PixelFormat.h>
#include <utils/String8.h>

struct RifeHudSurface {
    android::sp<android::SurfaceComposerClient> client;
    android::sp<android::SurfaceControl> control;
    android::sp<android::Surface> surface;
};

using namespace android;

/* 记录 HUD 表面创建错误、释放半初始化的 RifeHudSurface 对象并返回 nullptr。 */
static RifeHudSurface* surface_error(RifeHudSurface* surf, char* buf, size_t cap,
                                     const char* message)
{
    if (buf != nullptr && cap > 0) {
        std::snprintf(buf, cap, "%s", message);
    }
    delete surf;
    return nullptr;
}

/* 查询内屏当前激活显示模式的物理分辨率，失败时回退为默认 1920x1080。 */
extern "C" bool rife_hud_query_display_size(int* out_w, int* out_h)
{
    const sp<IBinder> display = SurfaceComposerClient::getInternalDisplayToken();
    ui::DisplayMode mode;
    const bool valid = display != nullptr &&
            SurfaceComposerClient::getActiveDisplayMode(display, &mode) == NO_ERROR &&
            mode.resolution.getWidth() > 0 && mode.resolution.getHeight() > 0;
    if (out_w != nullptr) {
        *out_w = valid ? mode.resolution.getWidth() : 1920;
    }
    if (out_h != nullptr) {
        *out_h = valid ? mode.resolution.getHeight() : 1080;
    }
    return valid;
}

/* 通过 SurfaceFlinger 创建置顶可穿透的 RGBA_8888 受信任悬浮图层并获取其 ANativeWindow。 */
extern "C" RifeHudSurface* rife_hud_surface_create(const char* name, int width, int height,
                                                  int pos_x, int pos_y, int32_t z_layer,
                                                  char* err_buf, size_t err_cap)
{
    if (width <= 0 || height <= 0) {
        return surface_error(nullptr, err_buf, err_cap, "Invalid HUD surface size");
    }
    RifeHudSurface* surf = new (std::nothrow) RifeHudSurface;
    if (surf == nullptr) {
        return surface_error(nullptr, err_buf, err_cap, "Unable to allocate HUD surface");
    }

    surf->client = new (std::nothrow) SurfaceComposerClient();
    if (surf->client == nullptr || surf->client->initCheck() != NO_ERROR) {
        return surface_error(surf, err_buf, err_cap, "Unable to connect to SurfaceFlinger");
    }
    surf->control = surf->client->createSurface(
            String8(name ? name : "RifeFsrHud"), static_cast<uint32_t>(width),
            static_cast<uint32_t>(height), PIXEL_FORMAT_RGBA_8888, 0);
    if (surf->control == nullptr || !surf->control->isValid()) {
        return surface_error(surf, err_buf, err_cap, "Unable to create HUD layer");
    }

    // A layer without InputWindowInfo leaves touches with the window underneath.
    SurfaceComposerClient::Transaction t;
    if (t.setLayerStack(surf->control, 0)
            .setLayer(surf->control, z_layer)
            .setPosition(surf->control, static_cast<float>(pos_x), static_cast<float>(pos_y))
            .setAlpha(surf->control, 1.0f)
            .setTrustedOverlay(surf->control, true)
            .show(surf->control)
            .apply() != NO_ERROR) {
        return surface_error(surf, err_buf, err_cap, "Unable to apply HUD layer transaction");
    }

    surf->surface = surf->control->getSurface();
    if (surf->surface == nullptr) {
        return surface_error(surf, err_buf, err_cap, "Unable to get HUD native window");
    }
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }
    return surf;
}

/* 获取 HUD 图层对应的 ANativeWindow 句柄，供 C 层软件光栅化锁帧绘制。 */
extern "C" ANativeWindow* rife_hud_surface_window(RifeHudSurface* surf)
{
    return surf != nullptr && surf->surface != nullptr
            ? static_cast<ANativeWindow*>(surf->surface.get()) : nullptr;
}

/* 通过 SurfaceComposerClient 事务更新 HUD 悬浮窗在屏幕上的坐标位置。 */
extern "C" void rife_hud_surface_set_position(RifeHudSurface* surf, int pos_x, int pos_y)
{
    if (surf != nullptr && surf->control != nullptr) {
        SurfaceComposerClient::Transaction()
                .setPosition(surf->control, static_cast<float>(pos_x), static_cast<float>(pos_y))
                .apply();
    }
}

/* 隐藏并销毁 HUD 悬浮图层，释放 SurfaceFlinger 客户端和 SurfaceControl 强引用。 */
extern "C" void rife_hud_surface_destroy(RifeHudSurface* surf)
{
    if (surf != nullptr && surf->control != nullptr) {
        SurfaceComposerClient::Transaction().hide(surf->control).apply();
    }
    delete surf;
}
