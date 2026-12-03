#ifndef RIFE_ENGINE_SERVICE_H
#define RIFE_ENGINE_SERVICE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "common/rife_ipc.h"
#include "engine/mali_gles.h"
#include "engine/rknn_flow.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RifeEngineService RifeEngineService;

typedef struct RifeEngineTelemetry {
    uint64_t total_calls;
    uint64_t rife_frames;
    uint64_t fsr_frames;
    uint64_t scene_cuts;
    uint64_t passthroughs;
    uint64_t active_stream;
    uint32_t last_src_w;
    uint32_t last_src_h;
    uint32_t last_dst_w;
    uint32_t last_dst_h;
    float    ema_npu_ms;
    float    ema_gpu_ms;
    bool     stream_active;  /* A video frame was processed within the last 1500 ms. */
} RifeEngineTelemetry;

/*
 * The caller owns npu and gles and keeps them alive until service destruction.
 * If npu is present, gles must use the model's RGB input dimensions.
 */
RifeEngineService* rife_service_create(RknnFlowEstimator* npu, MaliGlesProcessor* gles,
                                       const RifeEngineConfig* initial_cfg);
bool rife_service_register(RifeEngineService* svc, char* err_buf, size_t err_cap);
void rife_service_set_enabled(RifeEngineService* svc, bool enabled);
void rife_service_get_config(const RifeEngineService* svc, RifeEngineConfig* out_cfg);
void rife_service_get_telemetry(const RifeEngineService* svc, RifeEngineTelemetry* out_tel);
void rife_service_destroy(RifeEngineService* svc);

#ifdef __cplusplus
}
#endif

#endif
