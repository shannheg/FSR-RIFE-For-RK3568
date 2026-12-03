#define _POSIX_C_SOURCE 200809L

#include "engine/rife_service.h"

#include <android/binder_ibinder.h>
#include <android/binder_manager.h>
#include <android/binder_parcel.h>
#include <android/binder_process.h>
#include <android/log.h>
#include <cutils/native_handle.h>
#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <vndk/hardware_buffer.h>

#define LOG_TAG "RifeService"
#define STREAM_IDLE_MS UINT64_C(1500)
#define SCENE_SAD_THRESHOLD 42.0f
#define EMA_ALPHA 0.15f

/* The Binder object owns this state and may outlive the service. */
typedef struct BinderBinding {
    pthread_mutex_t mutex; // 保护服务指针和在途 Binder 调用计数
    pthread_cond_t idle; // 在途调用数降为 0 时，唤醒等待销毁服务的线程
    RifeEngineService* svc; // Binder 调用访问的服务实例，开始销毁服务时置空
    size_t in_flight; // 已进入服务且尚未完成处理的 Binder 调用数
} BinderBinding;

struct RifeEngineService {
    pthread_mutex_t process_mutex; // 串行处理帧请求并保护服务配置和运行状态
    RknnFlowEstimator* npu; // 由主程序管理，用于估计两帧之间的光流和掩码
    MaliGlesProcessor* gles; // 由主程序管理，用于缩放输入帧和执行 GPU 渲染
    RifeEngineConfig config; // 服务当前使用的 RIFE、FSR 等配置
    RifeEngineTelemetry telemetry; // 活跃流标识、帧处理统计和耗时等运行数据
    uint64_t last_frame_mono_ms; // 活跃流上次处理帧后的单调时钟毫秒值，用于判断空闲超时
    float* flow; // 模型输出的双向光流，每个像素有四个浮点分量
    float* mask; // 模型输出的融合掩码，每个光流像素对应一个浮点值
    int flow_w; // 光流和掩码的输出宽度
    int flow_h; // 光流和掩码的输出高度
    AIBinder* binder; // 注册到 ServiceManager 的 Binder 对象，由服务持有强引用
    BinderBinding* binding; // Binder 对象持有的绑定状态，用于销毁时等待在途调用结束
};

typedef struct BufferSlot {
    RifeBufferMeta meta; // 从 Parcel 读取的帧缓冲元数据，包含宽高、步幅和格式
    AHardwareBuffer* ahb; // 由跨进程句柄导入的硬件缓冲区，处理结束后释放引用
} BufferSlot;

enum FrameSlot {
    FRAME_CURR,
    FRAME_PREV,
    FRAME_MID,
    FRAME_CURR_OUT,
    FRAME_COUNT
};

static pthread_once_t service_class_once = PTHREAD_ONCE_INIT;
static const AIBinder_Class* service_class;

/* 获取单调递增时钟的当前毫秒时间戳，用于流超时与活跃状态判断。 */
static uint64_t monotonic_ms(void)
{
    struct timespec now = {0};
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * 1000u + (uint64_t)now.tv_nsec / 1000000u;
}

/* 判断当前是否存在处于活跃窗口内（未超过空闲超时阈值）的视频流。 */
static bool stream_active(const RifeEngineService* svc, uint64_t now)
{
    return svc->telemetry.active_stream != 0 && now - svc->last_frame_mono_ms <= STREAM_IDLE_MS;
}

/* 释放当前绑定的活跃流归属，清零时间戳并重置 NPU 历史帧槽。 */
static void release_stream(RifeEngineService* svc)
{
    svc->telemetry.active_stream = 0;
    svc->last_frame_mono_ms = 0;
    rknn_flow_reset_history(svc->npu);
}

/* 从 Binder Parcel 反序列化缓冲元数据和 native_handle，并注册导入为跨进程 AHardwareBuffer。 */
static binder_status_t read_ahb_from_parcel(const AParcel* in, RifeBufferMeta* out_meta,
                                            AHardwareBuffer** out_ahb, bool* out_parsed)
{
    *out_parsed = false;
    binder_status_t status = rife_parcel_read_buffer_meta(in, out_meta);
    if (status != STATUS_OK) {
        return status;
    }
    native_handle_t* handle = NULL;
    status = rife_parcel_read_native_handle(in, &handle);
    if (status != STATUS_OK) {
        __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                            "rife_parcel_read_native_handle failed status=%" PRId32, status);
        return status;
    }
    *out_parsed = true;

    const AHardwareBuffer_Desc desc = {
        .width = out_meta->width, .height = out_meta->height, .layers = 1,
        .format = out_meta->format, .usage = out_meta->usage,
        /* Preserve 0 stride: Mali Gralloc4 validateBufferSize requires in_stride == 0
         * when private_handle_t::stride is 0. */
        .stride = out_meta->stride,
        .rfu0 = 0, .rfu1 = 0
    };
    const int num_fds = handle->numFds;
    const int num_ints = handle->numInts;
    AHardwareBuffer* ahb = NULL;
    const int rc = AHardwareBuffer_createFromHandle(&desc, handle,
                       AHARDWAREBUFFER_CREATE_FROM_HANDLE_METHOD_REGISTER, &ahb);
    if (rc != 0 || ahb == NULL) {
        __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                            "AHardwareBuffer_createFromHandle failed rc=%d width=%" PRIu32
                            " height=%" PRIu32 " format=0x%" PRIx32 " stride=%" PRIu32
                            " usage=0x%" PRIx64 " numFds=%d numInts=%d hasAhb=%d",
                            rc, desc.width, desc.height, desc.format, desc.stride, desc.usage,
                            num_fds, num_ints, ahb != NULL);
        /* REGISTER takes ownership of the parcel handle on success. */
        if (rc != 0) {
            native_handle_close(handle);
            native_handle_delete(handle);
        }
        return STATUS_BAD_VALUE;
    }
    *out_ahb = ahb;
    return STATUS_OK;
}

/* 检查请求是否附带了有效且分辨率与当前帧完全一致的前一帧缓冲区。 */
static bool have_matching_prev(const BufferSlot buffers[FRAME_COUNT], uint32_t flags)
{
    return (flags & RIFE_FLAG_HAS_PREV_FRAME) && buffers[FRAME_PREV].ahb != NULL &&
           buffers[FRAME_PREV].meta.width == buffers[FRAME_CURR].meta.width &&
           buffers[FRAME_PREV].meta.height == buffers[FRAME_CURR].meta.height;
}

/* 将当前帧（以及缺失时的前一帧）通过 GPU 下采样回读为 RGB888 并填充至 NPU 输入槽。 */
static bool prepare_curr_slot(RifeEngineService* svc, const BufferSlot buffers[FRAME_COUNT],
                              bool has_prev, bool want_rife)
{
    if (!has_prev) {
        rknn_flow_reset_history(svc->npu);
    }
    if (want_rife && !rknn_flow_has_prev_slot(svc->npu)) {
        uint8_t* rgb_prev = rknn_flow_acquire_curr_slot(svc->npu);
        if (mali_gles_downscale_to_rgb888(svc->gles, buffers[FRAME_PREV].ahb, rgb_prev, NULL)) {
            rknn_flow_commit_curr_slot_only(svc->npu);
        }
    }

    uint8_t* rgb_curr = rknn_flow_acquire_curr_slot(svc->npu);
    if (!mali_gles_downscale_to_rgb888(svc->gles, buffers[FRAME_CURR].ahb, rgb_curr, NULL)) {
        rknn_flow_reset_history(svc->npu);
        return false;
    }
    return true;
}

/* 编排单帧对的核心处理管线：执行异步原帧 FSR 与 NPU 光流推理并行、场景切换判定及插帧渲染。 */
static void render_pair(RifeEngineService* svc, const BufferSlot buffers[FRAME_COUNT],
                        uint32_t flags, RifeProcessResult* result)
{
    RifeEngineTelemetry* tel = &svc->telemetry;
    const RifeBufferMeta* src = &buffers[FRAME_CURR].meta;
    if (src->width != tel->last_src_w || src->height != tel->last_src_h) {
        rknn_flow_reset_history(svc->npu);
    }
    tel->last_src_w = src->width;
    tel->last_src_h = src->height;
    tel->last_dst_w = src->width;
    tel->last_dst_h = src->height;

    const bool npu_ready = svc->config.rife_enabled && rknn_flow_is_ready(svc->npu);
    const bool has_prev = have_matching_prev(buffers, flags);
    const bool want_rife = npu_ready && has_prev && (flags & RIFE_FLAG_WANT_RIFE) &&
                           buffers[FRAME_MID].ahb != NULL;
    const bool orig = (flags & RIFE_FLAG_WANT_ORIG_OUT) && buffers[FRAME_CURR_OUT].ahb != NULL;
    const bool fsr = svc->config.fsr_enabled && (flags & RIFE_FLAG_WANT_FSR);
    RifeGlesRenderParams params = {
        .do_fsr = fsr, .want_orig_out = orig, .demo_split = svc->config.demo_split != 0,
        .fsr_sharpness = svc->config.fsr_sharpness, .fsr_coring = svc->config.fsr_coring,
        .flow_gain = 1.0f
    };

    bool orig_started = false;
    bool rife = false;
    if (npu_ready && prepare_curr_slot(svc, buffers, has_prev, want_rife)) {
        if (want_rife && orig) {
            orig_started = mali_gles_begin_orig_stage(svc->gles, buffers[FRAME_CURR].ahb,
                                                       buffers[FRAME_CURR_OUT].ahb, &params);
        }
        if (want_rife && rknn_flow_has_prev_slot(svc->npu)) {
            if (rknn_flow_compute_scene_sad(svc->npu) > SCENE_SAD_THRESHOLD) {
                result->scene_cut = 1;
            } else {
                rife = rknn_flow_estimate(svc->npu, svc->flow, svc->mask, &result->npu_ms);
            }
        }
        if (!rife) {
            rknn_flow_commit_curr_slot_only(svc->npu);
        }
    }

    float orig_gpu_ms = 0.0f;
    const bool orig_ok = !orig_started || mali_gles_finish_orig_stage(svc->gles, &orig_gpu_ms);
    tel->scene_cuts += result->scene_cut;
    if (rife) {
        tel->ema_npu_ms += EMA_ALPHA * (result->npu_ms - tel->ema_npu_ms);
    }
    if (!orig_ok) {
        result->status = -EIO;
        return;
    }
    if (!rife && !orig) {
        return;
    }

    params.do_rife = rife;
    params.want_orig_out = orig && !orig_started;
    float gpu_ms = 0.0f;
    if ((rife || params.want_orig_out) &&
        !mali_gles_process_gpu_stage(svc->gles, buffers[FRAME_PREV].ahb, buffers[FRAME_CURR].ahb,
                                     svc->flow, svc->mask, svc->flow_w, svc->flow_h,
                                     buffers[FRAME_MID].ahb, buffers[FRAME_CURR_OUT].ahb,
                                     &params, &gpu_ms)) {
        result->status = -EIO;
        return;
    }
    result->gpu_ms = orig_gpu_ms + gpu_ms;

    const RifeBufferMeta* mid = &buffers[FRAME_MID].meta;
    const bool mid_fsr = rife && (fsr || mid->width > src->width || mid->height > src->height);
    const bool orig_fsr = orig && fsr;
    result->status = 0;
    result->did_rife = rife;
    result->did_fsr = mid_fsr || orig_fsr;
    tel->rife_frames += rife;
    tel->fsr_frames += (uint64_t)mid_fsr + (uint64_t)orig_fsr;
    tel->ema_gpu_ms += EMA_ALPHA * (result->gpu_ms - tel->ema_gpu_ms);
    const RifeBufferMeta* dst = orig ? &buffers[FRAME_CURR_OUT].meta : mid;
    tel->last_dst_w = dst->width;
    tel->last_dst_h = dst->height;
}

/* 在互斥锁保护下执行活跃流仲裁、帧对处理、统计计数更新与节流诊断日志输出。 */
static void process_frames(RifeEngineService* svc, uint64_t stream_id, uint32_t flags,
                           const BufferSlot buffers[FRAME_COUNT], bool imports_ok,
                           RifeProcessResult* result)
{
    pthread_mutex_lock(&svc->process_mutex);
    RifeEngineTelemetry* tel = &svc->telemetry;
    const uint64_t call = ++tel->total_calls;
    const bool active = stream_active(svc, monotonic_ms());
    if (svc->config.enabled && mali_gles_is_ready(svc->gles) && stream_id != 0 &&
        (!active || tel->active_stream == stream_id)) {
        if (imports_ok) {
            if (!active) {
                release_stream(svc);
                tel->active_stream = stream_id;
            }
            render_pair(svc, buffers, flags, result);
            svc->last_frame_mono_ms = monotonic_ms();
        } else {
            if (tel->active_stream == stream_id) {
                rknn_flow_reset_history(svc->npu);
            }
            result->status = -EINVAL;
        }
    }
    const bool failed = result->status != 0;
    const uint64_t failures = failed ? ++tel->passthroughs : 0;
    pthread_mutex_unlock(&svc->process_mutex);

    if (call <= 5 || call % 60 == 0 || (failed && (failures <= 10 || failures % 60 == 0))) {
        const RifeBufferMeta* src = &buffers[FRAME_CURR].meta;
        const RifeBufferMeta* dst = &buffers[
                (flags & RIFE_FLAG_WANT_ORIG_OUT) ? FRAME_CURR_OUT : FRAME_MID].meta;
        __android_log_print(failed ? ANDROID_LOG_WARN : ANDROID_LOG_INFO, LOG_TAG,
                            "call=%" PRIu64 " stream_id=%" PRIu64 " flags=0x%" PRIx32
                            " src=%" PRIu32 "x%" PRIu32 " fmt=0x%" PRIx32
                            " dst=%" PRIu32 "x%" PRIu32 " status=%" PRId32
                            " did_rife=%" PRIu32 " did_fsr=%" PRIu32
                            " npu_ms=%.2f gpu_ms=%.2f",
                            call, stream_id, flags, src->width, src->height, src->format,
                            dst->width, dst->height, result->status, result->did_rife,
                            result->did_fsr, result->npu_ms, result->gpu_ms);
    }
}

/* 处理 RIFE_TX_PROCESS_PAIR 事务：解析多槽硬件缓冲、触发渲染、释放 AHB 引用并回写结果。 */
static binder_status_t process_transaction(RifeEngineService* svc, const AParcel* in, AParcel* out)
{
    uint64_t stream_id;
    uint32_t flags;
    binder_status_t status = AParcel_readUint64(in, &stream_id);
    if (status != STATUS_OK) {
        return status;
    }
    status = AParcel_readUint32(in, &flags);
    if (status != STATUS_OK) {
        return status;
    }

    BufferSlot buffers[FRAME_COUNT] = {0};
    bool imports_ok = true;
    for (int i = 0; i < FRAME_COUNT; ++i) {
        if (i != FRAME_CURR) {
            uint32_t present;
            status = AParcel_readUint32(in, &present);
            if (status != STATUS_OK) {
                break;
            }
            if (present == 0) {
                continue;
            }
        }
        bool parsed;
        status = read_ahb_from_parcel(in, &buffers[i].meta, &buffers[i].ahb, &parsed);
        if (!parsed) {
            /* The remaining slot offsets are unknown after a wire-format error. */
            break;
        }
        if (status != STATUS_OK) {
            imports_ok = false;
            status = STATUS_OK;
        }
    }

    RifeProcessResult result = {.status = 1};
    if (status == STATUS_OK) {
        process_frames(svc, stream_id, flags, buffers, imports_ok, &result);
    }
    for (size_t i = 0; i < FRAME_COUNT; ++i) {
        if (buffers[i].ahb != NULL) {
            AHardwareBuffer_release(buffers[i].ahb);
        }
    }
    return status == STATUS_OK ? rife_parcel_write_result(out, &result) : status;
}

/* 处理流生命周期控制事务：根据 unregister 标志重置指定流历史状态或注销活跃流。 */
static binder_status_t stream_transaction(RifeEngineService* svc, const AParcel* in, bool unregister)
{
    uint64_t stream_id;
    const binder_status_t status = AParcel_readUint64(in, &stream_id);
    if (status != STATUS_OK) {
        return status;
    }

    pthread_mutex_lock(&svc->process_mutex);
    if (stream_id != 0 && svc->telemetry.active_stream == stream_id) {
        if (unregister) {
            release_stream(svc);
        } else {
            rknn_flow_reset_history(svc->npu);
        }
    }
    pthread_mutex_unlock(&svc->process_mutex);
    return STATUS_OK;
}

/* 按 Binder 事务码分发至对应处理函数（心跳、读取配置、帧对处理、流重置/注销）。 */
static binder_status_t dispatch_transaction(RifeEngineService* svc, transaction_code_t code,
                                            const AParcel* in, AParcel* out)
{
    switch (code) {
    case RIFE_TX_PING:
        return AParcel_writeUint32(out, RIFE_IPC_VERSION);
    case RIFE_TX_GET_CONFIG: {
        RifeEngineConfig config;
        rife_service_get_config(svc, &config);
        return rife_parcel_write_config(out, &config);
    }
    case RIFE_TX_PROCESS_PAIR:
        return process_transaction(svc, in, out);
    case RIFE_TX_RESET_STREAM:
        return stream_transaction(svc, in, false);
    case RIFE_TX_UNREGISTER_STREAM:
        return stream_transaction(svc, in, true);
    default:
        return STATUS_UNKNOWN_TRANSACTION;
    }
}

/* 分配并初始化 Binder 绑定包装对象，用于安全跟踪在途请求并在销毁时等待退出。 */
static BinderBinding* create_binding(RifeEngineService* svc)
{
    BinderBinding* binding = calloc(1, sizeof(*binding));
    if (binding == NULL) {
        return NULL;
    }
    if (pthread_mutex_init(&binding->mutex, NULL) != 0) {
        free(binding);
        return NULL;
    }
    if (pthread_cond_init(&binding->idle, NULL) != 0) {
        pthread_mutex_destroy(&binding->mutex);
        free(binding);
        return NULL;
    }
    binding->svc = svc;
    return binding;
}

/* NDK Binder 类创建回调，直接透传外部构造的 BinderBinding 作为对象用户数据。 */
static void* binder_create(void* args)
{
    return args;
}

/* NDK Binder 类销毁回调，释放 BinderBinding 持有的条件变量、互斥锁及内存。 */
static void binder_destroy(void* user_data)
{
    BinderBinding* binding = user_data;
    pthread_cond_destroy(&binding->idle);
    pthread_mutex_destroy(&binding->mutex);
    free(binding);
}

/* NDK Binder 事务入口：通过引用计数保护服务指针生命周期，防止销毁期间的悬空访问。 */
static binder_status_t binder_transact(AIBinder* binder, transaction_code_t code,
                                       const AParcel* in, AParcel* out)
{
    BinderBinding* binding = AIBinder_getUserData(binder);
    pthread_mutex_lock(&binding->mutex);
    RifeEngineService* svc = binding->svc;
    if (svc == NULL) {
        pthread_mutex_unlock(&binding->mutex);
        return STATUS_DEAD_OBJECT;
    }
    ++binding->in_flight;
    pthread_mutex_unlock(&binding->mutex);

    const binder_status_t status = dispatch_transaction(svc, code, in, out);

    pthread_mutex_lock(&binding->mutex);
    if (--binding->in_flight == 0) {
        pthread_cond_signal(&binding->idle);
    }
    pthread_mutex_unlock(&binding->mutex);
    return status;
}

/* 一次性定义 RIFE 引擎服务端的 AIBinder_Class 类型描述符与回调表。 */
static void define_service_class(void)
{
    service_class = AIBinder_Class_define(RIFE_IPC_INTERFACE_DESC, binder_create,
                                         binder_destroy, binder_transact);
}

/* 创建 RIFE 引擎服务实例，绑定 NPU/GLES 处理器、加载初始配置并分配光流/掩码缓冲。 */
RifeEngineService* rife_service_create(RknnFlowEstimator* npu, MaliGlesProcessor* gles,
                                       const RifeEngineConfig* initial_cfg)
{
    RifeEngineService* svc = calloc(1, sizeof(*svc));
    if (svc == NULL) {
        return NULL;
    }
    if (pthread_mutex_init(&svc->process_mutex, NULL) != 0) {
        free(svc);
        return NULL;
    }
    svc->npu = npu;
    svc->gles = gles;
    if (initial_cfg != NULL) {
        svc->config = *initial_cfg;
        svc->config.ipc_version = RIFE_IPC_VERSION;
    } else {
        rife_engine_config_init_default(&svc->config);
    }
    if (rknn_flow_is_ready(npu)) {
        svc->flow_w = rknn_flow_output_width(npu);
        svc->flow_h = rknn_flow_output_height(npu);
        const size_t pixels = (size_t)svc->flow_w * (size_t)svc->flow_h;
        svc->flow = malloc(pixels * 4 * sizeof(*svc->flow));
        svc->mask = malloc(pixels * sizeof(*svc->mask));
        if (svc->flow == NULL || svc->mask == NULL) {
            rife_service_destroy(svc);
            return NULL;
        }
    }
    return svc;
}

/* 记录服务注册失败的错误状态至错误缓冲区和 logcat，并返回 false。 */
static bool register_error(char* buf, size_t cap, const char* operation, int status)
{
    if (buf != NULL && cap != 0) {
        snprintf(buf, cap, "%s failed (%d)", operation, status);
    }
    __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "%s failed (%d)", operation, status);
    return false;
}

/* 启动 Binder 线程池并将 RIFE 引擎服务注册到系统 ServiceManager。 */
bool rife_service_register(RifeEngineService* svc, char* err_buf, size_t err_cap)
{
    if (err_buf != NULL && err_cap != 0) {
        err_buf[0] = '\0';
    }
    if (svc == NULL) {
        return register_error(err_buf, err_cap, "rife_service_register", STATUS_BAD_VALUE);
    }
    ABinderProcess_startThreadPool();
    pthread_once(&service_class_once, define_service_class);
    if (service_class == NULL) {
        return register_error(err_buf, err_cap, "AIBinder_Class_define", STATUS_NO_MEMORY);
    }

    pthread_mutex_lock(&svc->process_mutex);
    if (svc->binder != NULL) {
        pthread_mutex_unlock(&svc->process_mutex);
        return true;
    }
    BinderBinding* binding = create_binding(svc);
    if (binding == NULL) {
        pthread_mutex_unlock(&svc->process_mutex);
        return register_error(err_buf, err_cap, "allocate Binder binding", STATUS_NO_MEMORY);
    }
    AIBinder* binder = AIBinder_new(service_class, binding);
    if (binder == NULL) {
        binder_destroy(binding);
        pthread_mutex_unlock(&svc->process_mutex);
        return register_error(err_buf, err_cap, "AIBinder_new", STATUS_NO_MEMORY);
    }
    const int status = AServiceManager_addService(binder, RIFE_IPC_SERVICE_NAME);
    if (status == STATUS_OK) {
        svc->binder = binder;
        svc->binding = binding;
    }
    pthread_mutex_unlock(&svc->process_mutex);
    if (status != STATUS_OK) {
        AIBinder_decStrong(binder);
        return register_error(err_buf, err_cap, "AServiceManager_addService", status);
    }
    return true;
}

/* 动态开启或关闭引擎处理总开关；关闭时立即释放活跃流并清空历史帧。 */
void rife_service_set_enabled(RifeEngineService* svc, bool enabled)
{
    if (svc == NULL) {
        return;
    }
    pthread_mutex_lock(&svc->process_mutex);
    svc->config.enabled = enabled;
    if (!enabled) {
        release_stream(svc);
    }
    pthread_mutex_unlock(&svc->process_mutex);
}

/* 线程安全地读取当前引擎运行配置快照。 */
void rife_service_get_config(const RifeEngineService* svc, RifeEngineConfig* out_cfg)
{
    if (svc == NULL || out_cfg == NULL) {
        return;
    }
    pthread_mutex_t* mutex = (pthread_mutex_t*)&svc->process_mutex;
    pthread_mutex_lock(mutex);
    *out_cfg = svc->config;
    pthread_mutex_unlock(mutex);
}

/* 线程安全地获取实时遥测统计快照，并刷新当前视频流活跃状态标志。 */
void rife_service_get_telemetry(const RifeEngineService* svc, RifeEngineTelemetry* out_tel)
{
    if (svc == NULL || out_tel == NULL) {
        return;
    }
    pthread_mutex_t* mutex = (pthread_mutex_t*)&svc->process_mutex;
    pthread_mutex_lock(mutex);
    *out_tel = svc->telemetry;
    out_tel->stream_active = stream_active(svc, monotonic_ms());
    pthread_mutex_unlock(mutex);
}

/* 停用并销毁 RIFE 引擎服务：等待所有在途 Binder 事务完成后释放句柄与内存。 */
void rife_service_destroy(RifeEngineService* svc)
{
    if (svc == NULL) {
        return;
    }
    rife_service_set_enabled(svc, false);
    if (svc->binder != NULL) {
        BinderBinding* binding = svc->binding;
        pthread_mutex_lock(&binding->mutex);
        binding->svc = NULL;
        while (binding->in_flight != 0) {
            pthread_cond_wait(&binding->idle, &binding->mutex);
        }
        pthread_mutex_unlock(&binding->mutex);
        AIBinder_decStrong(svc->binder);
    }
    free(svc->flow);
    free(svc->mask);
    pthread_mutex_destroy(&svc->process_mutex);
    free(svc);
}
