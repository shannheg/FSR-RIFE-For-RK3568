#ifndef RIFE_MALI_GLES_H
#define RIFE_MALI_GLES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <vndk/hardware_buffer.h>

#include "engine/rknn_flow.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MaliGlesProcessor MaliGlesProcessor;

typedef struct RifeGlesRenderParams {
    bool  do_rife;
    bool  do_fsr;
    bool  want_orig_out;
    bool  demo_split;
    float fsr_sharpness;
    float fsr_coring;
    float flow_gain;
} RifeGlesRenderParams;

typedef struct RifeBenchmarkReport {
    int   iterations;
    int   src_w;
    int   src_h;
    int   dst_w;
    int   dst_h;
    float avg_downscale_ms;
    float avg_npu_ms;
    float avg_warp_ms;
    float avg_fsr_mid_ms;
    float avg_fsr_orig_ms;
    float avg_total_pair_ms;
} RifeBenchmarkReport;

/* Set flow_w and flow_h to the model's RGB input dimensions. */
MaliGlesProcessor* mali_gles_create(int flow_w, int flow_h, char* err_buf, size_t err_cap);
void mali_gles_destroy(MaliGlesProcessor* proc);
bool mali_gles_is_ready(const MaliGlesProcessor* proc);
const char* mali_gles_renderer(const MaliGlesProcessor* proc);
const char* mali_gles_version(const MaliGlesProcessor* proc);

bool mali_gles_downscale_to_rgb888(MaliGlesProcessor* proc, AHardwareBuffer* src,
                                  uint8_t* dst_rgb888, float* out_ms);

/* Here flow_w and flow_h describe the supplied flow and mask arrays. */
bool mali_gles_process_gpu_stage(MaliGlesProcessor* proc, AHardwareBuffer* prev_src,
                                AHardwareBuffer* curr_src, const float* flow_rgba32f,
                                const float* mask_r32f, int flow_w, int flow_h,
                                AHardwareBuffer* out_mid, AHardwareBuffer* out_curr,
                                const RifeGlesRenderParams* params, float* out_gpu_ms);

/* Queue one original-frame render. The worker holds references to both buffers.
 * Collect a successful submission with finish before using the output. */
bool mali_gles_begin_orig_stage(MaliGlesProcessor* proc, AHardwareBuffer* curr_src,
                                AHardwareBuffer* out_curr, const RifeGlesRenderParams* params);
bool mali_gles_finish_orig_stage(MaliGlesProcessor* proc, float* out_gpu_ms);

/* The caller serializes access to the estimator during a benchmark. */
bool mali_gles_run_benchmark(MaliGlesProcessor* proc, RknnFlowEstimator* npu,
                            int src_w, int src_h, int dst_w, int dst_h, int iterations,
                            bool demo_split, const char* dump_dir, RifeBenchmarkReport* out_report,
                            char* err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif
