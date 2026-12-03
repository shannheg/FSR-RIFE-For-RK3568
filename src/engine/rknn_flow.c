#define _POSIX_C_SOURCE 200809L

#include "engine/rknn_flow.h"
#include "rknn_api.h"

#include <android/log.h>
#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LOG_TAG "RifeRknn"

typedef int (*RknnInitFn)(rknn_context*, void*, uint32_t, uint32_t, rknn_init_extend*);
typedef int (*RknnDestroyFn)(rknn_context);
typedef int (*RknnQueryFn)(rknn_context, rknn_query_cmd, void*, uint32_t);
typedef int (*RknnInputsSetFn)(rknn_context, uint32_t, rknn_input[]);
typedef int (*RknnRunFn)(rknn_context, rknn_run_extend*);
typedef int (*RknnOutputsGetFn)(rknn_context, uint32_t, rknn_output[], rknn_output_extend*);
typedef int (*RknnOutputsReleaseFn)(rknn_context, uint32_t, rknn_output[]);

//一份RKNN中间推理的实例
struct RknnFlowEstimator {
    void* lib;//librknnrt.so的句柄
    RknnInitFn fn_rknn_init;//加载.rknn模型并创建推理上下文的函数指针，句柄写入ctx
    RknnDestroyFn fn_rknn_destroy;//销毁ctx对应的推理上下文
    RknnQueryFn fn_rknn_query;//查询ctx相关信息的函数指针
    RknnInputsSetFn fn_rknn_inputs_set;//提交两帧RGB数据，前一帧对应输入0，后一帧为输入1
    RknnRunFn fn_rknn_run;//执行一次模型推理
    RknnOutputsGetFn fn_rknn_outputs_get;//获取一次推理结果
    RknnOutputsReleaseFn fn_rknn_outputs_release;//同组RKNN本次输出使用完毕

    rknn_context ctx;//模型上下文句柄
    bool initialized;//标记rknn_init是否成功
    rknn_sdk_version version;//RKNN SDK版本
    int in_w;//输入图像 宽
    int in_h;//输入图像 高
    int out_w;//模型输出光流 宽
    int out_h;//模型输出光流 高
    uint32_t input_bytes;//单帧RGB888输入的字节数
    uint32_t output_bytes;//一次推理输出的字节数，包含光流和mask
    bool out_is_nhwc;//true 对应NHWC输出格式，false对应NCHW输出格式
    bool has_prev;
    unsigned int curr_slot;
    uint8_t* rgb_slots[2];
    float* raw_out_float;
};

/* 记录 RKNN 模块错误信息：写入调用方错误缓冲区并输出到 Android logcat。 */
static void report_error(char* buf, size_t cap, const char* operation, const char* detail)
{
    if (buf != NULL && cap != 0) {
        snprintf(buf, cap, "%s: %s", operation, detail);
    }
    __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "%s: %s", operation, detail);
}

/* 动态加载 librknnrt.so 运行时库，并解析推理所需的全部 RKNN C API 函数指针。 */
static bool load_runtime(RknnFlowEstimator* est, char* err_buf, size_t err_cap)
{
    est->lib = dlopen("/vendor/lib64/librknnrt.so", RTLD_NOW | RTLD_LOCAL);
    if (est->lib == NULL) {
        est->lib = dlopen("librknnrt.so", RTLD_NOW | RTLD_LOCAL);
    }
    if (est->lib == NULL) {
        report_error(err_buf, err_cap, "dlopen librknnrt.so", dlerror());
        return false;
    }

    /* POSIX dlsym returns a function address for function symbols. */
#define LOAD(symbol, type) \
    do { \
        est->fn_##symbol = (type)dlsym(est->lib, #symbol); \
        if (est->fn_##symbol == NULL) { \
            report_error(err_buf, err_cap, "dlsym " #symbol, "symbol unavailable"); \
            return false; \
        } \
    } while (0)

    LOAD(rknn_init, RknnInitFn);
    LOAD(rknn_destroy, RknnDestroyFn);
    LOAD(rknn_query, RknnQueryFn);
    LOAD(rknn_inputs_set, RknnInputsSetFn);
    LOAD(rknn_run, RknnRunFn);
    LOAD(rknn_outputs_get, RknnOutputsGetFn);
    LOAD(rknn_outputs_release, RknnOutputsReleaseFn);

#undef LOAD
    return true;
}

/* 将磁盘上的 .rknn 模型文件完整读入堆内存，并返回缓冲区指针及字节大小。 */
static void* read_model(const char* path, uint32_t* size)
{
    FILE* file = fopen(path, "rb");
    if (file == NULL) {
        return NULL;
    }
    void* data = NULL;
    if (fseek(file, 0, SEEK_END) == 0) {
        const long length = ftell(file);
        if (length > 0 && (uint64_t)length <= UINT32_MAX && fseek(file, 0, SEEK_SET) == 0) {
            data = malloc((size_t)length);
            if (data != NULL) {
                if (fread(data, 1, (size_t)length, file) == (size_t)length) {
                    *size = (uint32_t)length;
                } else {
                    free(data);
                    data = NULL;
                }
            }
        }
    }
    fclose(file);
    return data;
}

/* 校验 4 维张量形状（N=1 及通道数）并解析宽高与所需字节数，防止乘法溢出。 */
static bool tensor_shape(const rknn_tensor_attr* attr, bool nhwc, uint32_t channels,
                         uint32_t bytes_per_channel, int* w, int* h, uint32_t* bytes)
{
    const uint32_t width = attr->dims[nhwc ? 2 : 3];
    const uint32_t height = attr->dims[nhwc ? 1 : 2];
    const uint64_t pixels = (uint64_t)width * height;
    if (attr->n_dims != 4 || attr->dims[0] != 1 ||
        attr->dims[nhwc ? 3 : 1] != channels ||
        width == 0 || height == 0 || width > INT_MAX || height > INT_MAX ||
        pixels > UINT32_MAX / (channels * bytes_per_channel)) {
        return false;
    }
    *w = (int)width;
    *h = (int)height;
    *bytes = (uint32_t)(pixels * channels * bytes_per_channel);
    return true;
}

/* 查询模型 SDK/驱动版本及输入输出张量属性，校验双路 RGB 输入与 5 通道光流+掩码输出格式。 */
static bool query_model(RknnFlowEstimator* est, char* err_buf, size_t err_cap)
{
    rknn_sdk_version version = {0};
    if (est->fn_rknn_query(est->ctx, RKNN_QUERY_SDK_VERSION, &version, sizeof(version)) ==
        RKNN_SUCC) {
        est->version = version;
        est->version.api_version[sizeof(version.api_version) - 1] = '\0';
        est->version.drv_version[sizeof(version.drv_version) - 1] = '\0';
    } else {
        __android_log_print(ANDROID_LOG_WARN, LOG_TAG, "RKNN_QUERY_SDK_VERSION failed");
    }

    rknn_input_output_num count = {0};
    if (est->fn_rknn_query(est->ctx, RKNN_QUERY_IN_OUT_NUM, &count, sizeof(count)) != RKNN_SUCC ||
        count.n_input != 2 || count.n_output < 1) {
        report_error(err_buf, err_cap, "RKNN_QUERY_IN_OUT_NUM", "expected two inputs and an output");
        return false;
    }

    for (uint32_t i = 0; i < count.n_input; ++i) {
        rknn_tensor_attr attr = {.index = i};
        int width, height;
        uint32_t bytes;
        if (est->fn_rknn_query(est->ctx, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr)) != RKNN_SUCC ||
            (attr.fmt != RKNN_TENSOR_NHWC && attr.fmt != RKNN_TENSOR_NCHW) ||
            !tensor_shape(&attr, attr.fmt == RKNN_TENSOR_NHWC, 3, 1, &width, &height, &bytes) ||
            (i == 1 && (est->in_w != width || est->in_h != height))) {
            report_error(err_buf, err_cap, "RKNN_QUERY_INPUT_ATTR", "expected matching RGB shapes");
            return false;
        }
        est->in_w = width;
        est->in_h = height;
        est->input_bytes = bytes;
    }

    rknn_tensor_attr output = {0};
    if (est->fn_rknn_query(est->ctx, RKNN_QUERY_OUTPUT_ATTR, &output, sizeof(output)) != RKNN_SUCC) {
        report_error(err_buf, err_cap, "RKNN_QUERY_OUTPUT_ATTR", "query failed");
        return false;
    }
    est->out_is_nhwc = output.fmt == RKNN_TENSOR_NHWC ||
                       (output.dims[3] == 5 && output.dims[1] != 5);
    if (!tensor_shape(&output, est->out_is_nhwc, 5, sizeof(float),
                      &est->out_w, &est->out_h, &est->output_bytes)) {
        report_error(err_buf, err_cap, "RKNN_QUERY_OUTPUT_ATTR", "expected a five-channel output");
        return false;
    }
    return true;
}

/* 创建并初始化 RKNN 光流估计器：加载运行时、初始化高优先级上下文、查询张量并分配双槽缓存。 */
RknnFlowEstimator* rknn_flow_create(const char* model_path, char* err_buf, size_t err_cap)
{
    if (err_buf != NULL && err_cap != 0) {
        err_buf[0] = '\0';
    }
    if (model_path == NULL || model_path[0] == '\0') {
        report_error(err_buf, err_cap, "RKNN init", "missing model path");
        return NULL;
    }
    RknnFlowEstimator* est = calloc(1, sizeof(*est));
    if (est == NULL) {
        report_error(err_buf, err_cap, "RKNN init", "out of memory");
        return NULL;
    }
    if (!load_runtime(est, err_buf, err_cap)) {
        goto fail;
    }
    uint32_t model_size = 0;
    void* model = read_model(model_path, &model_size);
    if (model == NULL) {
        report_error(err_buf, err_cap, "cannot read RKNN model", model_path);
        goto fail;
    }
    const int rc = est->fn_rknn_init(&est->ctx, model, model_size, RKNN_FLAG_PRIOR_HIGH, NULL);
    free(model);
    if (rc != RKNN_SUCC) {
        char detail[48];
        snprintf(detail, sizeof(detail), "returned %d", rc);
        report_error(err_buf, err_cap, "rknn_init", detail);
        goto fail;
    }
    est->initialized = true;
    if (!query_model(est, err_buf, err_cap)) {
        goto fail;
    }

    est->rgb_slots[0] = malloc(est->input_bytes);
    est->rgb_slots[1] = malloc(est->input_bytes);
    est->raw_out_float = malloc(est->output_bytes);
    if (est->rgb_slots[0] == NULL || est->rgb_slots[1] == NULL || est->raw_out_float == NULL) {
        report_error(err_buf, err_cap, "RKNN buffers", "out of memory");
        goto fail;
    }
    __android_log_print(ANDROID_LOG_INFO, LOG_TAG, "SDK %s, driver %s, RGB %dx%d, flow %dx%d",
                        est->version.api_version, est->version.drv_version,
                        est->in_w, est->in_h, est->out_w, est->out_h);
    return est;

fail:
    rknn_flow_destroy(est);
    return NULL;
}

/* 销毁 RKNN 光流估计器，释放推理上下文、动态库句柄以及输入输出内存缓冲区。 */
void rknn_flow_destroy(RknnFlowEstimator* est)
{
    if (est == NULL) {
        return;
    }
    if (est->initialized) {
        est->fn_rknn_destroy(est->ctx);
    }
    if (est->lib != NULL) {
        dlclose(est->lib);
    }
    free(est->rgb_slots[0]);
    free(est->rgb_slots[1]);
    free(est->raw_out_float);
    free(est);
}

/* 检查 RKNN 光流估计器是否已完成初始化并处于可用状态。 */
bool rknn_flow_is_ready(const RknnFlowEstimator* est)
{
    return est != NULL && est->initialized;
}

/* 返回 RKNN 模型期望的输入图像宽度（像素）。 */
int rknn_flow_input_width(const RknnFlowEstimator* est)
{
    return est != NULL ? est->in_w : 0;
}

/* 返回 RKNN 模型期望的输入图像高度（像素）。 */
int rknn_flow_input_height(const RknnFlowEstimator* est)
{
    return est != NULL ? est->in_h : 0;
}

/* 返回 RKNN 模型输出光流图的宽度（像素）。 */
int rknn_flow_output_width(const RknnFlowEstimator* est)
{
    return est != NULL ? est->out_w : 0;
}

/* 返回 RKNN 模型输出光流图的高度（像素）。 */
int rknn_flow_output_height(const RknnFlowEstimator* est)
{
    return est != NULL ? est->out_h : 0;
}

/* 返回已加载的 RKNN SDK API 版本字符串。 */
const char* rknn_flow_sdk_version(const RknnFlowEstimator* est)
{
    return est != NULL ? est->version.api_version : "";
}

/* 返回底层 NPU 内核驱动版本字符串。 */
const char* rknn_flow_driver_version(const RknnFlowEstimator* est)
{
    return est != NULL ? est->version.drv_version : "";
}

/* 重置双缓冲历史槽状态（用于切流、seek、分辨率变化或异常恢复）。 */
void rknn_flow_reset_history(RknnFlowEstimator* est)
{
    if (est != NULL) {
        est->curr_slot = 0;
        est->has_prev = false;
    }
}

/* 获取当前帧待写入的 RGB888 双缓冲槽指针，供 GPU 缩图回读填充。 */
uint8_t* rknn_flow_acquire_curr_slot(RknnFlowEstimator* est)
{
    return rknn_flow_is_ready(est) ? est->rgb_slots[est->curr_slot] : NULL;
}

/* 查询历史槽中是否已有有效的前一帧 RGB 数据可用于光流推理。 */
bool rknn_flow_has_prev_slot(const RknnFlowEstimator* est)
{
    return est != NULL && est->has_prev;
}

/* 仅将当前 RGB 槽翻转为历史前帧槽（在跳过插帧或首帧初始化时调用）。 */
void rknn_flow_commit_curr_slot_only(RknnFlowEstimator* est)
{
    if (rknn_flow_is_ready(est)) {
        est->curr_slot ^= 1u;
        est->has_prev = true;
    }
}

/* 按步长 4 采样计算前后两帧缩图 RGB 的平均绝对差（SAD），用于场景切换检测。 */
float rknn_flow_compute_scene_sad(const RknnFlowEstimator* est)
{
    if (!rknn_flow_has_prev_slot(est)) {
        return 0.0f;
    }
    const uint8_t* prev = est->rgb_slots[est->curr_slot ^ 1u];
    const uint8_t* curr = est->rgb_slots[est->curr_slot];
    const size_t width = (size_t)est->in_w;
    const size_t height = (size_t)est->in_h;
    uint64_t sum = 0;
    size_t count = 0;
    for (size_t y = 0; y < height; y += 4) {
        for (size_t x = 0; x < width; x += 4) {
            const size_t offset = (y * width + x) * 3;
            for (size_t c = 0; c < 3; ++c) {
                sum += (unsigned int)abs((int)prev[offset + c] - (int)curr[offset + c]);
            }
            count += 3;
        }
    }
    return (float)((double)sum / (double)count);
}

/* 执行单次 RKNN NPU 推理，将 5 通道原始输出拆分为 4 通道双向光流和 1 通道融合掩码并统计耗时。 */
static bool run_internal(RknnFlowEstimator* est, const uint8_t* rgb0, const uint8_t* rgb1,
                         float* flow, float* mask, float* out_ms)
{
    if (out_ms != NULL) {
        *out_ms = 0.0f;
    }
    if (!rknn_flow_is_ready(est) || rgb0 == NULL || rgb1 == NULL || flow == NULL || mask == NULL) {
        return false;
    }

    rknn_input inputs[2] = {
        {.index = 0, .buf = (void*)rgb0, .size = est->input_bytes, .pass_through = 0,
         .type = RKNN_TENSOR_UINT8, .fmt = RKNN_TENSOR_NHWC},
        {.index = 1, .buf = (void*)rgb1, .size = est->input_bytes, .pass_through = 0,
         .type = RKNN_TENSOR_UINT8, .fmt = RKNN_TENSOR_NHWC}
    };
    rknn_output output = {.index = 0, .want_float = 1, .is_prealloc = 1,
                          .buf = est->raw_out_float, .size = est->output_bytes};
    struct timespec start = {0}, end = {0};
    const char* operation = "rknn_inputs_set";
    const bool have_start = clock_gettime(CLOCK_MONOTONIC, &start) == 0;
    int rc = est->fn_rknn_inputs_set(est->ctx, 2, inputs);
    if (rc == RKNN_SUCC) {
        operation = "rknn_run";
        rc = est->fn_rknn_run(est->ctx, NULL);
    }
    if (rc == RKNN_SUCC) {
        operation = "rknn_outputs_get";
        rc = est->fn_rknn_outputs_get(est->ctx, 1, &output, NULL);
    }
    if (rc != RKNN_SUCC) {
        __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "%s returned %d", operation, rc);
        return false;
    }
    const bool have_end = clock_gettime(CLOCK_MONOTONIC, &end) == 0;
    const bool valid_output = output.buf != NULL && output.size >= est->output_bytes;
    if (valid_output) {
        const float* raw = output.buf;
        const size_t pixels = (size_t)est->out_w * (size_t)est->out_h;
        for (size_t i = 0; i < pixels; ++i) {
            if (est->out_is_nhwc) {
                memcpy(flow + i * 4, raw + i * 5, 4 * sizeof(float));
                mask[i] = raw[i * 5 + 4];
            } else {
                for (size_t c = 0; c < 4; ++c) {
                    flow[i * 4 + c] = raw[c * pixels + i];
                }
                mask[i] = raw[4 * pixels + i];
            }
        }
    }
    rc = est->fn_rknn_outputs_release(est->ctx, 1, &output);
    if (!valid_output || rc != RKNN_SUCC) {
        __android_log_print(ANDROID_LOG_ERROR, LOG_TAG,
                            "RKNN output invalid or release failed (%d)", rc);
        return false;
    }
    if (out_ms != NULL && have_start && have_end) {
        *out_ms = (float)((double)(end.tv_sec - start.tv_sec) * 1000.0 +
                          (double)(end.tv_nsec - start.tv_nsec) / 1000000.0);
    }
    return true;
}

/* 使用内部前后帧 RGB 槽运行光流估计，成功后自动翻转当前槽为下一帧的历史前帧。 */
bool rknn_flow_estimate(RknnFlowEstimator* est, float* flow, float* mask, float* out_npu_ms)
{
    if (out_npu_ms != NULL) {
        *out_npu_ms = 0.0f;
    }
    if (!rknn_flow_has_prev_slot(est) ||
        !run_internal(est, est->rgb_slots[est->curr_slot ^ 1u], est->rgb_slots[est->curr_slot],
                      flow, mask, out_npu_ms)) {
        return false;
    }
    rknn_flow_commit_curr_slot_only(est);
    return true;
}

/* 使用外部提供的两帧 RGB888 缓冲区直接执行光流估计（不改变内部历史槽，供基准测试使用）。 */
bool rknn_flow_estimate_buffers(RknnFlowEstimator* est, const uint8_t* rgb0, const uint8_t* rgb1,
                                float* flow, float* mask, float* out_npu_ms)
{
    return run_internal(est, rgb0, rgb1, flow, mask, out_npu_ms);
}
