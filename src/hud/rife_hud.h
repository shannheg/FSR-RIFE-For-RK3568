#ifndef RIFE_HUD_H
#define RIFE_HUD_H

#include <stdbool.h>
#include <stddef.h>
#include "engine/rife_service.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum RifeHudPosition {
    RIFE_HUD_POS_TOP_CENTER = 0,
    RIFE_HUD_POS_TOP_LEFT   = 1,
    RIFE_HUD_POS_TOP_RIGHT  = 2
} RifeHudPosition;

typedef struct RifeHudOverlay RifeHudOverlay;

/* Start the top-most floating HUD window at Z=0x7FFFFF00 (above fullscreen video & status bar).
 * Updates live at 4 Hz from svc config + telemetry. Returns NULL on failure (non-fatal).
 * Keep svc alive until rife_hud_stop() returns. */
RifeHudOverlay* rife_hud_start(const RifeEngineService* svc,
                              RifeHudPosition pos,
                              char* err_buf, size_t err_cap);

/* Stop the update thread and remove the floating window from SurfaceFlinger. */
void rife_hud_stop(RifeHudOverlay* hud);

#ifdef __cplusplus
}
#endif

#endif
