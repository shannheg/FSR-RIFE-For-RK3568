#ifndef RIFE_RKNN_FLOW_H
#define RIFE_RKNN_FLOW_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RknnFlowEstimator RknnFlowEstimator;

RknnFlowEstimator* rknn_flow_create(const char* model_path, char* err_buf, size_t err_cap);
void rknn_flow_destroy(RknnFlowEstimator* est);
bool rknn_flow_is_ready(const RknnFlowEstimator* est);
int rknn_flow_input_width(const RknnFlowEstimator* est);
int rknn_flow_input_height(const RknnFlowEstimator* est);
int rknn_flow_output_width(const RknnFlowEstimator* est);
int rknn_flow_output_height(const RknnFlowEstimator* est);
const char* rknn_flow_sdk_version(const RknnFlowEstimator* est);
const char* rknn_flow_driver_version(const RknnFlowEstimator* est);

/* Serialize inference and history operations on the same estimator. */
void rknn_flow_reset_history(RknnFlowEstimator* est);
uint8_t* rknn_flow_acquire_curr_slot(RknnFlowEstimator* est);
bool rknn_flow_has_prev_slot(const RknnFlowEstimator* est);
void rknn_flow_commit_curr_slot_only(RknnFlowEstimator* est);
float rknn_flow_compute_scene_sad(const RknnFlowEstimator* est);

/* Caller provides out_flow_rgba32f[out_w*out_h*4] and out_mask_r32f[out_w*out_h]. */
bool rknn_flow_estimate(RknnFlowEstimator* est,
                        float* out_flow_rgba32f, float* out_mask_r32f, float* out_npu_ms);
bool rknn_flow_estimate_buffers(RknnFlowEstimator* est,
                                const uint8_t* rgb0, const uint8_t* rgb1,
                                float* out_flow_rgba32f, float* out_mask_r32f,
                                float* out_npu_ms);

#ifdef __cplusplus
}
#endif

#endif
