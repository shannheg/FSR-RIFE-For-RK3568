#include "rife_ipc.h"

#include <android/binder_manager.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <unistd.h>

/* 初始化 RIFE+FSR 引擎默认运行配置（开启插帧与超分、上限 1080p、2x 最大倍率、15~36fps 生效区间）。 */
void rife_engine_config_init_default(RifeEngineConfig* cfg)
{
    if (cfg == NULL) {
        return;
    }

    *cfg = (RifeEngineConfig){
        .ipc_version = RIFE_IPC_VERSION,
        .enabled = 1u,
        .rife_enabled = 1u,
        .fsr_enabled = 1u,
        .demo_split = 0u,
        .max_out_width = 1920u,
        .max_out_height = 1080u,
        .fsr_sharpness = 0.65f,
        .fsr_coring = 0.025f,
        .max_fsr_scale = 2.0f,
        .min_input_fps = 15.0f,
        .max_input_fps = 36.0f
    };
}

/* 将单边按 scale 放大后对齐到 16 像素倍数，并钳制在 [src, aligned_limit] 之间。 */
static uint32_t aligned_output_dimension(uint32_t src, uint32_t limit, float scale)
{
    /* A float product near UINT32_MAX can round up to 2^32. */
    const uint64_t scaled = (uint64_t)((float)src * scale);
    uint64_t aligned = (scaled + 7u) & ~UINT64_C(15);
    const uint32_t aligned_limit = limit & ~UINT32_C(15);
    if (aligned > aligned_limit) {
        aligned = aligned_limit;
    }
    return aligned >= src ? (uint32_t)aligned : src;
}

/* 根据当前配置与输入尺寸计算目标超分输出分辨率（16 像素对齐），并告知是否发生放大。 */
void rife_engine_config_compute_output_size(const RifeEngineConfig* cfg,
                                            uint32_t src_w, uint32_t src_h,
                                            uint32_t* out_w, uint32_t* out_h,
                                            bool* will_upscale)
{
    uint32_t w = src_w;
    uint32_t h = src_h;
    if (cfg != NULL && cfg->enabled && cfg->fsr_enabled && src_w != 0 && src_h != 0 &&
        src_w < cfg->max_out_width && src_h < cfg->max_out_height) {
        const float scale = fminf(fminf((float)cfg->max_out_width / (float)src_w,
                                       (float)cfg->max_out_height / (float)src_h),
                                  cfg->max_fsr_scale);
        if (scale > 1.05f) {
            w = aligned_output_dimension(src_w, cfg->max_out_width, scale);
            h = aligned_output_dimension(src_h, cfg->max_out_height, scale);
        }
    }

    if (out_w != NULL) {
        *out_w = w;
    }
    if (out_h != NULL) {
        *out_h = h;
    }
    if (will_upscale != NULL) {
        *will_upscale = w > src_w || h > src_h;
    }
}

#define RETURN_IF_PARCEL_ERROR(operation)          \
    do {                                           \
        binder_status_t status = (operation);      \
        if (status != STATUS_OK) {                 \
            return status;                         \
        }                                          \
    } while (0)

/* 将图形缓冲区元数据（宽、高、像素格式、步幅、usage）序列化写入 AParcel。 */
binder_status_t rife_parcel_write_buffer_meta(AParcel* p, const RifeBufferMeta* m)
{
    if (p == NULL || m == NULL) {
        return STATUS_BAD_VALUE;
    }
    RETURN_IF_PARCEL_ERROR(AParcel_writeUint32(p, m->width));
    RETURN_IF_PARCEL_ERROR(AParcel_writeUint32(p, m->height));
    RETURN_IF_PARCEL_ERROR(AParcel_writeUint32(p, m->format));
    RETURN_IF_PARCEL_ERROR(AParcel_writeUint32(p, m->stride));
    return AParcel_writeUint64(p, m->usage);
}

/* 从 AParcel 反序列化图形缓冲区元数据到 *m。 */
binder_status_t rife_parcel_read_buffer_meta(const AParcel* p, RifeBufferMeta* m)
{
    if (p == NULL || m == NULL) {
        return STATUS_BAD_VALUE;
    }
    RifeBufferMeta meta;
    RETURN_IF_PARCEL_ERROR(AParcel_readUint32(p, &meta.width));
    RETURN_IF_PARCEL_ERROR(AParcel_readUint32(p, &meta.height));
    RETURN_IF_PARCEL_ERROR(AParcel_readUint32(p, &meta.format));
    RETURN_IF_PARCEL_ERROR(AParcel_readUint32(p, &meta.stride));
    RETURN_IF_PARCEL_ERROR(AParcel_readUint64(p, &meta.usage));
    *m = meta;
    return STATUS_OK;
}

/* 将 RifeEngineConfig 引擎配置序列化写入 AParcel。 */
binder_status_t rife_parcel_write_config(AParcel* p, const RifeEngineConfig* c)
{
    if (p == NULL || c == NULL) {
        return STATUS_BAD_VALUE;
    }
    RETURN_IF_PARCEL_ERROR(AParcel_writeUint32(p, c->ipc_version));
    RETURN_IF_PARCEL_ERROR(AParcel_writeUint32(p, c->enabled));
    RETURN_IF_PARCEL_ERROR(AParcel_writeUint32(p, c->rife_enabled));
    RETURN_IF_PARCEL_ERROR(AParcel_writeUint32(p, c->fsr_enabled));
    RETURN_IF_PARCEL_ERROR(AParcel_writeUint32(p, c->demo_split));
    RETURN_IF_PARCEL_ERROR(AParcel_writeUint32(p, c->max_out_width));
    RETURN_IF_PARCEL_ERROR(AParcel_writeUint32(p, c->max_out_height));
    RETURN_IF_PARCEL_ERROR(AParcel_writeFloat(p, c->fsr_sharpness));
    RETURN_IF_PARCEL_ERROR(AParcel_writeFloat(p, c->fsr_coring));
    RETURN_IF_PARCEL_ERROR(AParcel_writeFloat(p, c->max_fsr_scale));
    RETURN_IF_PARCEL_ERROR(AParcel_writeFloat(p, c->min_input_fps));
    return AParcel_writeFloat(p, c->max_input_fps);
}

/* 从 AParcel 反序列化 RifeEngineConfig 到 *c。 */
binder_status_t rife_parcel_read_config(const AParcel* p, RifeEngineConfig* c)
{
    if (p == NULL || c == NULL) {
        return STATUS_BAD_VALUE;
    }
    RifeEngineConfig config;
    RETURN_IF_PARCEL_ERROR(AParcel_readUint32(p, &config.ipc_version));
    RETURN_IF_PARCEL_ERROR(AParcel_readUint32(p, &config.enabled));
    RETURN_IF_PARCEL_ERROR(AParcel_readUint32(p, &config.rife_enabled));
    RETURN_IF_PARCEL_ERROR(AParcel_readUint32(p, &config.fsr_enabled));
    RETURN_IF_PARCEL_ERROR(AParcel_readUint32(p, &config.demo_split));
    RETURN_IF_PARCEL_ERROR(AParcel_readUint32(p, &config.max_out_width));
    RETURN_IF_PARCEL_ERROR(AParcel_readUint32(p, &config.max_out_height));
    RETURN_IF_PARCEL_ERROR(AParcel_readFloat(p, &config.fsr_sharpness));
    RETURN_IF_PARCEL_ERROR(AParcel_readFloat(p, &config.fsr_coring));
    RETURN_IF_PARCEL_ERROR(AParcel_readFloat(p, &config.max_fsr_scale));
    RETURN_IF_PARCEL_ERROR(AParcel_readFloat(p, &config.min_input_fps));
    RETURN_IF_PARCEL_ERROR(AParcel_readFloat(p, &config.max_input_fps));
    *c = config;
    return STATUS_OK;
}

/* 将单次帧处理结果（状态、插帧/超分标记、场景切换及耗时）写入 AParcel。 */
binder_status_t rife_parcel_write_result(AParcel* p, const RifeProcessResult* r)
{
    if (p == NULL || r == NULL) {
        return STATUS_BAD_VALUE;
    }
    RETURN_IF_PARCEL_ERROR(AParcel_writeInt32(p, r->status));
    RETURN_IF_PARCEL_ERROR(AParcel_writeUint32(p, r->did_rife));
    RETURN_IF_PARCEL_ERROR(AParcel_writeUint32(p, r->did_fsr));
    RETURN_IF_PARCEL_ERROR(AParcel_writeUint32(p, r->scene_cut));
    RETURN_IF_PARCEL_ERROR(AParcel_writeFloat(p, r->npu_ms));
    return AParcel_writeFloat(p, r->gpu_ms);
}

/* 从 AParcel 反序列化帧处理结果到 *r。 */
binder_status_t rife_parcel_read_result(const AParcel* p, RifeProcessResult* r)
{
    if (p == NULL || r == NULL) {
        return STATUS_BAD_VALUE;
    }
    RifeProcessResult result;
    RETURN_IF_PARCEL_ERROR(AParcel_readInt32(p, &result.status));
    RETURN_IF_PARCEL_ERROR(AParcel_readUint32(p, &result.did_rife));
    RETURN_IF_PARCEL_ERROR(AParcel_readUint32(p, &result.did_fsr));
    RETURN_IF_PARCEL_ERROR(AParcel_readUint32(p, &result.scene_cut));
    RETURN_IF_PARCEL_ERROR(AParcel_readFloat(p, &result.npu_ms));
    RETURN_IF_PARCEL_ERROR(AParcel_readFloat(p, &result.gpu_ms));
    *r = result;
    return STATUS_OK;
}

/* 校验 native_handle 的 fd 与 int 数量是否在安全上限内（fds<=64, ints<=512）。 */
static bool handle_counts_valid(int32_t num_fds, int32_t num_ints)
{
    return num_fds >= 0 && num_fds <= 64 && num_ints >= 0 && num_ints <= 512;
}

/* 将 native_handle_t（含全部 DMA-BUF fd 与私有整数数组）序列化写入 AParcel。 */
binder_status_t rife_parcel_write_native_handle(AParcel* p, const native_handle_t* h)
{
    if (p == NULL || h == NULL || !handle_counts_valid(h->numFds, h->numInts)) {
        return STATUS_BAD_VALUE;
    }

    const int32_t num_fds = h->numFds;
    const int32_t num_ints = h->numInts;
    RETURN_IF_PARCEL_ERROR(AParcel_writeInt32(p, num_fds));
    RETURN_IF_PARCEL_ERROR(AParcel_writeInt32(p, num_ints));
    for (int32_t i = 0; i < num_fds; ++i) {
        RETURN_IF_PARCEL_ERROR(AParcel_writeParcelFileDescriptor(p, h->data[i]));
    }
    for (int32_t i = 0; i < num_ints; ++i) {
        RETURN_IF_PARCEL_ERROR(AParcel_writeInt32(p, h->data[num_fds + i]));
    }
    return STATUS_OK;
}

/* 从 AParcel 重建 native_handle_t 并接收全部跨进程 dup 后的 fd；成功时所有权移交调用方。 */
binder_status_t rife_parcel_read_native_handle(const AParcel* p, native_handle_t** out_h)
{
    if (out_h == NULL) {
        return STATUS_BAD_VALUE;
    }
    *out_h = NULL;
    if (p == NULL) {
        return STATUS_BAD_VALUE;
    }

    int32_t num_fds;
    int32_t num_ints;
    RETURN_IF_PARCEL_ERROR(AParcel_readInt32(p, &num_fds));
    RETURN_IF_PARCEL_ERROR(AParcel_readInt32(p, &num_ints));
    if (!handle_counts_valid(num_fds, num_ints)) {
        return STATUS_BAD_VALUE;
    }

    native_handle_t* h = native_handle_create(num_fds, num_ints);
    if (h == NULL) {
        return STATUS_NO_MEMORY;
    }
    for (int32_t i = 0; i < num_fds; ++i) {
        h->data[i] = -1;
    }

    binder_status_t status;
    for (int32_t i = 0; i < num_fds; ++i) {
        status = AParcel_readParcelFileDescriptor(p, &h->data[i]);
        if (status != STATUS_OK) {
            goto fail;
        }
    }
    for (int32_t i = 0; i < num_ints; ++i) {
        int32_t value;
        status = AParcel_readInt32(p, &value);
        if (status != STATUS_OK) {
            goto fail;
        }
        h->data[num_fds + i] = value;
    }
    *out_h = h;
    return STATUS_OK;

fail:
    for (int32_t i = 0; i < num_fds; ++i) {
        if (h->data[i] >= 0) {
            close(h->data[i]);
        }
    }
    native_handle_delete(h);
    return status;
}

static pthread_once_t client_class_once = PTHREAD_ONCE_INIT;
static const AIBinder_Class* client_class;

/* 客户端代理 AIBinder_Class 的 onCreate 占位回调。 */
static void* client_class_create(void* args)
{
    return args;
}

/* 客户端代理 AIBinder_Class 的 onDestroy 占位回调。 */
static void client_class_destroy(void* user_data)
{
    (void)user_data;
}

/* 客户端代理 AIBinder_Class 的 onTransact 占位回调（代理端不接收事务）。 */
static binder_status_t client_class_on_transact(AIBinder* binder, transaction_code_t code,
                                                const AParcel* in, AParcel* out)
{
    (void)binder;
    (void)code;
    (void)in;
    (void)out;
    return STATUS_UNKNOWN_TRANSACTION;
}

/* 单次初始化定义客户端接口描述符对应的 AIBinder_Class。 */
static void define_client_class(void)
{
    client_class = AIBinder_Class_define(RIFE_IPC_INTERFACE_DESC, client_class_create,
                                        client_class_destroy, client_class_on_transact);
}

/* 初始化 RifeIpcClient 结构体并绑定全局客户端 Binder 类。 */
void rife_ipc_client_init(RifeIpcClient* cli)
{
    if (cli != NULL) {
        pthread_once(&client_class_once, define_client_class);
        cli->binder = NULL;
        cli->clazz = client_class;
    }
}

/* 释放客户端持有的 AIBinder 强引用并清空连接句柄。 */
void rife_ipc_client_disconnect(RifeIpcClient* cli)
{
    if (cli != NULL && cli->binder != NULL) {
        AIBinder_decStrong(cli->binder);
        cli->binder = NULL;
    }
}

/* 确保客户端已连接到存活的 rife.memc.engine 服务，断线时自动重新查找并关联接口类。 */
bool rife_ipc_client_ensure_connected(RifeIpcClient* cli)
{
    if (cli == NULL || cli->clazz == NULL) {
        return false;
    }
    if (cli->binder != NULL && AIBinder_isAlive(cli->binder)) {
        return true;
    }
    rife_ipc_client_disconnect(cli);

    AIBinder* binder = AServiceManager_checkService(RIFE_IPC_SERVICE_NAME);
    if (binder == NULL) {
        return false;
    }
    if (!AIBinder_associateClass(binder, cli->clazz) || !AIBinder_isAlive(binder)) {
        AIBinder_decStrong(binder);
        return false;
    }
    cli->binder = binder;
    return true;
}

/* 确保连通性并准备输入 AParcel；失败时自动断开以便下次重连。 */
static bool client_prepare(RifeIpcClient* cli, AParcel** in)
{
    if (!rife_ipc_client_ensure_connected(cli)) {
        return false;
    }
    if (AIBinder_prepareTransaction(cli->binder, in) != STATUS_OK) {
        rife_ipc_client_disconnect(cli);
        return false;
    }
    return true;
}

/* 发送 Binder 事务（消费 *in）；失败时断开当前连接。 */
static bool client_transact(RifeIpcClient* cli, transaction_code_t code, binder_flags_t flags,
                            AParcel** in, AParcel** out)
{
    /* AIBinder_transact consumes and clears *in, including on failure. */
    if (AIBinder_transact(cli->binder, code, in, out, flags) != STATUS_OK) {
        rife_ipc_client_disconnect(cli);
        return false;
    }
    return true;
}

/* 安全释放尚未被消费的输入/输出 AParcel。 */
static void delete_client_parcels(AParcel* in, AParcel* out)
{
    if (in != NULL) {
        AParcel_delete(in);
    }
    if (out != NULL) {
        AParcel_delete(out);
    }
}

/* 向 64 位引擎拉取当前实时配置（RIFE/FSR 开关、锐化参数、输出尺寸上限等）。 */
bool rife_ipc_client_get_config(RifeIpcClient* cli, RifeEngineConfig* out_cfg)
{
    AParcel* in = NULL;
    AParcel* out = NULL;
    bool ok = false;
    if (out_cfg != NULL && client_prepare(cli, &in) &&
        client_transact(cli, RIFE_TX_GET_CONFIG, 0, &in, &out)) {
        ok = rife_parcel_read_config(out, out_cfg) == STATUS_OK;
    }
    delete_client_parcels(in, out);
    return ok;
}

/* 将必选帧的元数据及 native_handle 顺序写入 AParcel。 */
static binder_status_t write_buffer(AParcel* p, const native_handle_t* h,
                                    const RifeBufferMeta* meta)
{
    RETURN_IF_PARCEL_ERROR(rife_parcel_write_buffer_meta(p, meta));
    return rife_parcel_write_native_handle(p, h);
}

/* 先写入存在标记位（0/1），若非空再序列化可选帧的元数据与 native_handle。 */
static binder_status_t write_optional_buffer(AParcel* p, const native_handle_t* h,
                                             const RifeBufferMeta* meta)
{
    const uint32_t present = h != NULL && meta != NULL ? 1u : 0u;
    RETURN_IF_PARCEL_ERROR(AParcel_writeUint32(p, present));
    return present ? write_buffer(p, h, meta) : STATUS_OK;
}

/* 通过同步 Binder 事务提交当前帧、可选前帧及输出帧句柄给 64 位引擎执行 RIFE/FSR 渲染。 */
bool rife_ipc_client_process_pair(RifeIpcClient* cli, uint64_t stream_id, uint32_t flags,
                                  const native_handle_t* prev_h, const RifeBufferMeta* prev_meta,
                                  const native_handle_t* curr_h, const RifeBufferMeta* curr_meta,
                                  const native_handle_t* out_mid_h, const RifeBufferMeta* out_mid_meta,
                                  const native_handle_t* out_curr_h, const RifeBufferMeta* out_curr_meta,
                                  RifeProcessResult* out_res)
{
    AParcel* in = NULL;
    AParcel* out = NULL;
    bool ok = false;
    if (curr_h != NULL && curr_meta != NULL && out_res != NULL &&
        client_prepare(cli, &in) &&
        AParcel_writeUint64(in, stream_id) == STATUS_OK &&
        AParcel_writeUint32(in, flags) == STATUS_OK &&
        write_buffer(in, curr_h, curr_meta) == STATUS_OK &&
        write_optional_buffer(in, prev_h, prev_meta) == STATUS_OK &&
        write_optional_buffer(in, out_mid_h, out_mid_meta) == STATUS_OK &&
        write_optional_buffer(in, out_curr_h, out_curr_meta) == STATUS_OK &&
        client_transact(cli, RIFE_TX_PROCESS_PAIR, 0, &in, &out)) {
        ok = rife_parcel_read_result(out, out_res) == STATUS_OK;
    }
    delete_client_parcels(in, out);
    return ok;
}

/* 以 FLAG_ONEWAY 异步单向方式向引擎发送流控制命令（重置或注销）。 */
static void client_send_stream_command(RifeIpcClient* cli, transaction_code_t code,
                                       uint64_t stream_id)
{
    AParcel* in = NULL;
    AParcel* out = NULL;
    if (client_prepare(cli, &in) && AParcel_writeUint64(in, stream_id) == STATUS_OK) {
        client_transact(cli, code, FLAG_ONEWAY, &in, &out);
    }
    delete_client_parcels(in, out);
}

/* 通知引擎清空指定视频流的 NPU 历史帧槽（用于 flush、seek 或跳帧后重同步）。 */
void rife_ipc_client_reset_stream(RifeIpcClient* cli, uint64_t stream_id)
{
    client_send_stream_command(cli, RIFE_TX_RESET_STREAM, stream_id);
}

/* 通知引擎注销指定视频流并释放其活跃流占用。 */
void rife_ipc_client_unregister_stream(RifeIpcClient* cli, uint64_t stream_id)
{
    client_send_stream_command(cli, RIFE_TX_UNREGISTER_STREAM, stream_id);
}

#undef RETURN_IF_PARCEL_ERROR
