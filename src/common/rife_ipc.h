#ifndef RIFE_IPC_H
#define RIFE_IPC_H

#include <stdbool.h>
#include <stdint.h>
#include <uchar.h>

#include <android/binder_ibinder.h>
#include <android/binder_parcel.h>
#include <android/binder_status.h>
#include <cutils/native_handle.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RIFE_IPC_SERVICE_NAME "rife.memc.engine"
#define RIFE_IPC_INTERFACE_DESC "vendor.rife.IRifeEngine"
#define RIFE_IPC_VERSION 1u

enum RifeIpcTxCode {
    RIFE_TX_PING = FIRST_CALL_TRANSACTION + 0,
    RIFE_TX_GET_CONFIG = FIRST_CALL_TRANSACTION + 1,
    RIFE_TX_PROCESS_PAIR = FIRST_CALL_TRANSACTION + 2,
    RIFE_TX_RESET_STREAM = FIRST_CALL_TRANSACTION + 3,
    RIFE_TX_UNREGISTER_STREAM = FIRST_CALL_TRANSACTION + 4
};

enum RifeProcessFlags {
    RIFE_FLAG_HAS_PREV_FRAME = (1u << 0),
    RIFE_FLAG_WANT_RIFE = (1u << 1),
    RIFE_FLAG_WANT_FSR = (1u << 2),
    RIFE_FLAG_WANT_ORIG_OUT = (1u << 3)
};

typedef struct RifeBufferMeta {
    uint32_t width;
    uint32_t height;
    uint32_t format;
    uint32_t stride;
    uint64_t usage;
} RifeBufferMeta;

typedef struct RifeEngineConfig {
    uint32_t ipc_version;
    uint32_t enabled;
    uint32_t rife_enabled;
    uint32_t fsr_enabled;
    uint32_t demo_split;
    uint32_t max_out_width;
    uint32_t max_out_height;
    float fsr_sharpness;
    float fsr_coring;
    float max_fsr_scale;
    float min_input_fps;
    float max_input_fps;
} RifeEngineConfig;

typedef struct RifeProcessResult {
    int32_t status;
    uint32_t did_rife;
    uint32_t did_fsr;
    uint32_t scene_cut;
    float npu_ms;
    float gpu_ms;
} RifeProcessResult;

typedef struct RifeIpcClient {
    AIBinder* binder;
    const AIBinder_Class* clazz;
} RifeIpcClient;

void rife_engine_config_init_default(RifeEngineConfig* cfg);
void rife_engine_config_compute_output_size(const RifeEngineConfig* cfg,
                                            uint32_t src_w, uint32_t src_h,
                                            uint32_t* out_w, uint32_t* out_h,
                                            bool* will_upscale);

binder_status_t rife_parcel_write_buffer_meta(AParcel* p, const RifeBufferMeta* m);
binder_status_t rife_parcel_read_buffer_meta(const AParcel* p, RifeBufferMeta* m);
binder_status_t rife_parcel_write_config(AParcel* p, const RifeEngineConfig* c);
binder_status_t rife_parcel_read_config(const AParcel* p, RifeEngineConfig* c);
binder_status_t rife_parcel_write_result(AParcel* p, const RifeProcessResult* r);
binder_status_t rife_parcel_read_result(const AParcel* p, RifeProcessResult* r);
binder_status_t rife_parcel_write_native_handle(AParcel* p, const native_handle_t* h);
/* The caller owns the returned handle and its file descriptors on success. */
binder_status_t rife_parcel_read_native_handle(const AParcel* p, native_handle_t** out_h);

/* Each client owns one strong reference. Serialize calls on the same client. */
void rife_ipc_client_init(RifeIpcClient* cli);
void rife_ipc_client_disconnect(RifeIpcClient* cli);
bool rife_ipc_client_ensure_connected(RifeIpcClient* cli);
bool rife_ipc_client_get_config(RifeIpcClient* cli, RifeEngineConfig* out_cfg);
bool rife_ipc_client_process_pair(RifeIpcClient* cli, uint64_t stream_id, uint32_t flags,
                                  const native_handle_t* prev_h, const RifeBufferMeta* prev_meta,
                                  const native_handle_t* curr_h, const RifeBufferMeta* curr_meta,
                                  const native_handle_t* out_mid_h, const RifeBufferMeta* out_mid_meta,
                                  const native_handle_t* out_curr_h, const RifeBufferMeta* out_curr_meta,
                                  RifeProcessResult* out_res);
void rife_ipc_client_reset_stream(RifeIpcClient* cli, uint64_t stream_id);
void rife_ipc_client_unregister_stream(RifeIpcClient* cli, uint64_t stream_id);

#ifdef __cplusplus
}
#endif

#endif
