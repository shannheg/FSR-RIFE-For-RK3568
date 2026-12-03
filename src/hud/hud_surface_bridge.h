#ifndef RIFE_HUD_SURFACE_BRIDGE_H
#define RIFE_HUD_SURFACE_BRIDGE_H

#include <android/native_window.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RifeHudSurface RifeHudSurface;

/* Query primary internal display resolution (falls back to 1920x1080 on failure). */
bool rife_hud_query_display_size(int* out_w, int* out_h);

/* Create a top-most, touch-transparent RGBA_8888 SurfaceControl layer
 * positioned at (pos_x, pos_y) with size (width x height) and Z-order z_layer. */
RifeHudSurface* rife_hud_surface_create(const char* name,
                                       int width, int height,
                                       int pos_x, int pos_y,
                                       int32_t z_layer,
                                       char* err_buf, size_t err_cap);

/* The returned ANativeWindow is owned by surf. */
ANativeWindow* rife_hud_surface_window(RifeHudSurface* surf);

void rife_hud_surface_set_position(RifeHudSurface* surf, int pos_x, int pos_y);
void rife_hud_surface_destroy(RifeHudSurface* surf);

#ifdef __cplusplus
}
#endif

#endif
