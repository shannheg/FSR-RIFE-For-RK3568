#define _POSIX_C_SOURCE 200809L

#include "engine/mali_gles.h"
#include "shaders/rife_fsr_shaders.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <GLES2/gl2ext.h>
#include <android/log.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#ifndef EGL_NATIVE_BUFFER_ANDROID
#define EGL_NATIVE_BUFFER_ANDROID 0x3140
#endif
typedef EGLClientBuffer (EGLAPIENTRYP RifeEglGetNativeClientBufferFn)(const AHardwareBuffer* buffer);

#define LOG_TAG "RifeGles"

typedef bool (*GlTaskFn)(MaliGlesProcessor* proc, void* ctx);

typedef struct GlTask {
    GlTaskFn fn;
    void* ctx;
    bool done;
    bool ok;
} GlTask;

typedef struct GlTexture {
    GLuint id;
    int w;
    int h;
} GlTexture;

typedef struct ImportedImage {
    EGLImageKHR image;
    GlTexture tex;
} ImportedImage;

typedef struct DownscaleProgram {
    GLuint id;
    GLint src;
} DownscaleProgram;

typedef struct WarpProgram {
    GLuint id;
    GLint img0;
    GLint img1;
    GLint flow;
    GLint mask;
    GLint inv_flow_scale;
    GLint flow_gain;
} WarpProgram;

typedef struct FsrProgram {
    GLuint id;
    GLint src;
    GLint tap_step;
    GLint sharpness;
    GLint coring;
    GLint demo_split_x;
} FsrProgram;

typedef struct GpuStageTimes {
    float warp_ms;
    float fsr_mid_ms;
    float fsr_orig_ms;
} GpuStageTimes;

typedef struct RenderTask {
    AHardwareBuffer* prev_src;
    AHardwareBuffer* curr_src;
    const float* flow;
    const float* mask;
    int flow_w;
    int flow_h;
    AHardwareBuffer* out_mid;
    AHardwareBuffer* out_curr;
    const RifeGlesRenderParams* params;
    float* out_ms;
    GpuStageTimes* stages;
} RenderTask;

typedef struct OrigStageJob {
    GlTask task;
    RenderTask render;
    RifeGlesRenderParams params;
    GpuStageTimes stages;
    float gpu_ms;
    bool pending;
    bool finishing;
} OrigStageJob;

struct MaliGlesProcessor {
    pthread_t worker;
    pthread_mutex_t mutex;
    pthread_cond_t cv_task;
    pthread_cond_t cv_done;
    GlTask* task;
    OrigStageJob orig_job;
    size_t task_waiters;
    bool stopping;
    bool ready;

    EGLDisplay display;
    EGLContext context;
    EGLSurface surface;
    bool egl_initialized;
    PFNEGLCREATEIMAGEKHRPROC create_image;
    PFNEGLDESTROYIMAGEKHRPROC destroy_image;
    PFNGLEGLIMAGETARGETTEXTURE2DOESPROC image_target_texture;
    RifeEglGetNativeClientBufferFn get_native_client_buffer;

    char renderer[256];
    char version[128];
    GLint max_texture_size;
    int input_w;
    int input_h;

    DownscaleProgram downscale_oes;
    DownscaleProgram downscale_2d;
    WarpProgram warp_oes;
    WarpProgram warp_2d;
    FsrProgram fsr_oes;
    FsrProgram fsr_2d;
    GLuint downscale_fbo;
    GLuint draw_fbo;
    GlTexture downscale_tex;
    GlTexture warp_mid_tex;
    GlTexture flow_tex;
    GlTexture mask_tex;
    uint8_t* readback;
};

typedef struct ErrorBuffer {
    char* buf;
    size_t cap;
} ErrorBuffer;

/* 记录 GLES 模块错误信息：写入调用方错误缓冲区并输出到 logcat，返回 false。 */
static bool fail(ErrorBuffer error, const char* message)
{
    if (error.buf != NULL && error.cap != 0) {
        snprintf(error.buf, error.cap, "%s", message);
    }
    __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "%s", message);
    return false;
}

/* 获取单调递增时钟的当前毫秒时间戳（浮点精度），用于各 GPU 渲染阶段计时。 */
static double monotonic_ms(void)
{
    struct timespec t = {0};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1000000.0;
}

/* 查询最近一次 OpenGL ES 错误码，非 GL_NO_ERROR 时记录日志并返回 false。 */
static bool gl_ok(const char* operation)
{
    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "%s failed (GL 0x%x)",
                            operation, (unsigned int)error);
        return false;
    }
    return true;
}

/* 循环清空 OpenGL ES 上下文中残留的历史错误标志。 */
static void clear_gl_errors(void)
{
    while (glGetError() != GL_NO_ERROR) {
    }
}

/* 激活指定纹理单元并绑定对应目标类型（2D 或 OES 外部纹理）的纹理对象。 */
static void bind_texture(GLuint unit, GLenum target, GLuint texture)
{
    glActiveTexture(GL_TEXTURE0 + unit);
    glBindTexture(target, texture);
}

/* 为当前绑定的纹理设置双线性过滤与边缘钳位采样参数。 */
static void set_sampling(GLenum target)
{
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(target, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(target, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

/* 校验纹理尺寸是否为正且未超出当前 GPU 支持的最大纹理边长。 */
static bool valid_texture_size(const MaliGlesProcessor* proc, int w, int h)
{
    return w > 0 && h > 0 && w <= proc->max_texture_size && h <= proc->max_texture_size;
}

/* 按需创建或重建指定格式与尺寸的不可变 2D 纹理（尺寸未变时直接复用）。 */
static bool ensure_texture(MaliGlesProcessor* proc, GlTexture* tex, GLenum format, int w, int h)
{
    if (tex->id != 0 && tex->w == w && tex->h == h) {
        return true;
    }
    if (!valid_texture_size(proc, w, h)) {
        return false;
    }
    glDeleteTextures(1, &tex->id);
    *tex = (GlTexture){0};
    glGenTextures(1, &tex->id);
    bind_texture(0, GL_TEXTURE_2D, tex->id);
    set_sampling(GL_TEXTURE_2D);
    glTexStorage2D(GL_TEXTURE_2D, 1, format, w, h);
    if (!gl_ok("allocate texture") || tex->id == 0) {
        glDeleteTextures(1, &tex->id);
        *tex = (GlTexture){0};
        return false;
    }
    tex->w = w;
    tex->h = h;
    return true;
}

/* 编译单个顶点或片元着色器，支持头部与主体两段源码拼接并在失败时打印编译日志。 */
static GLuint compile_shader(GLenum kind, const char* first, const char* body, const char* name)
{
    const GLuint shader = glCreateShader(kind);
    if (shader == 0) {
        return 0;
    }
    const char* sources[] = {first, body};
    glShaderSource(shader, body != NULL ? 2 : 1, sources, NULL);
    glCompileShader(shader);

    GLint compiled = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (compiled == GL_TRUE) {
        return shader;
    }
    char log[1024] = {0};
    glGetShaderInfoLog(shader, sizeof(log), NULL, log);
    __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "%s shader: %s", name, log);
    glDeleteShader(shader);
    return 0;
}

/* 将公共全屏三角形顶点着色器与指定片元着色器链接为可用的 GLES 渲染程序。 */
static GLuint draw_program(GLuint vert, const char* first, const char* body, const char* name)
{
    const GLuint frag = compile_shader(GL_FRAGMENT_SHADER, first, body, name);
    if (frag == 0) {
        return 0;
    }
    const GLuint program = glCreateProgram();
    if (program == 0) {
        glDeleteShader(frag);
        return 0;
    }
    glAttachShader(program, vert);
    glAttachShader(program, frag);
    glLinkProgram(program);
    glDetachShader(program, vert);
    glDetachShader(program, frag);
    glDeleteShader(frag);

    GLint linked = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (linked == GL_TRUE) {
        return program;
    }
    char log[1024] = {0};
    glGetProgramInfoLog(program, sizeof(log), NULL, log);
    __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "%s link: %s", name, log);
    glDeleteProgram(program);
    return 0;
}

/* 初始化下采样缩图渲染程序，缓存 uSrc uniform 位置并固定绑定到纹理单元 0。 */
static bool init_downscale_program(DownscaleProgram* prog, GLuint vert, const char* fragment,
                                   const char* name)
{
    prog->id = draw_program(vert, fragment, NULL, name);
    if (prog->id == 0) {
        return false;
    }
    prog->src = glGetUniformLocation(prog->id, "uSrc");
    glUseProgram(prog->id);
    glUniform1i(prog->src, 0);
    return prog->src >= 0;
}

/* 初始化 RIFE 双向光流形变插帧程序，缓存全部 uniform 位置并绑定 4 个固定采样单元。 */
static bool init_warp_program(WarpProgram* prog, GLuint vert, const char* header, const char* name)
{
    prog->id = draw_program(vert, header, RIFE_SHADER_WARP_BODY, name);
    if (prog->id == 0) {
        return false;
    }
    prog->img0 = glGetUniformLocation(prog->id, "uImg0");
    prog->img1 = glGetUniformLocation(prog->id, "uImg1");
    prog->flow = glGetUniformLocation(prog->id, "uFlow");
    prog->mask = glGetUniformLocation(prog->id, "uMask");
    prog->inv_flow_scale = glGetUniformLocation(prog->id, "uInvFlowScale");
    prog->flow_gain = glGetUniformLocation(prog->id, "uFlowGain");
    glUseProgram(prog->id);
    glUniform1i(prog->img0, 0);
    glUniform1i(prog->img1, 1);
    glUniform1i(prog->flow, 2);
    glUniform1i(prog->mask, 3);
    return prog->img0 >= 0 && prog->img1 >= 0 && prog->flow >= 0 && prog->mask >= 0 &&
           prog->inv_flow_scale >= 0 && prog->flow_gain >= 0;
}

/* 初始化 FSR 1.0 超分锐化渲染程序，缓存全部 uniform 位置并绑定源采样单元 0。 */
static bool init_fsr_program(FsrProgram* prog, GLuint vert, const char* header, const char* name)
{
    prog->id = draw_program(vert, header, RIFE_SHADER_FSR1_BODY, name);
    if (prog->id == 0) {
        return false;
    }
    prog->src = glGetUniformLocation(prog->id, "uSrc");
    prog->tap_step = glGetUniformLocation(prog->id, "uTapStep");
    prog->sharpness = glGetUniformLocation(prog->id, "uSharpness");
    prog->coring = glGetUniformLocation(prog->id, "uCoring");
    prog->demo_split_x = glGetUniformLocation(prog->id, "uDemoSplitX");
    glUseProgram(prog->id);
    glUniform1i(prog->src, 0);
    return prog->src >= 0 && prog->tap_step >= 0 && prog->sharpness >= 0 &&
           prog->coring >= 0 && prog->demo_split_x >= 0;
}

/* 统一编译并初始化 OES 与 2D 两套下采样、光流形变及 FSR 渲染着色器程序。 */
static bool init_programs(MaliGlesProcessor* proc)
{
    const GLuint vert = compile_shader(GL_VERTEX_SHADER, RIFE_SHADER_FULLSCREEN_TRI_VERT,
                                       NULL, "fullscreen triangle");
    if (vert == 0) {
        return false;
    }

    const char* oes = RIFE_SHADER_FRAGMENT_HEADER_OES;
    const char* two_d = RIFE_SHADER_FRAGMENT_HEADER_2D;
    const bool ok =
        init_downscale_program(&proc->downscale_oes, vert, RIFE_SHADER_DOWNSCALE_OES_FRAG,
                               "downscale OES") &&
        init_downscale_program(&proc->downscale_2d, vert, RIFE_SHADER_DOWNSCALE_2D_FRAG,
                               "downscale 2D") &&
        init_warp_program(&proc->warp_oes, vert, oes, "warp OES") &&
        init_warp_program(&proc->warp_2d, vert, two_d, "warp 2D") &&
        init_fsr_program(&proc->fsr_oes, vert, oes, "FSR OES") &&
        init_fsr_program(&proc->fsr_2d, vert, two_d, "FSR 2D");
    glUseProgram(0);
    glDeleteShader(vert);
    return ok && gl_ok("initialize GLES programs");
}

/* 在 GL 工作线程初始化无头 EGL/GLES3 上下文、解析 EGLImage 扩展并创建 FBO 与着色器资源。 */
static bool init_gl(MaliGlesProcessor* proc, void* ctx)
{
    const ErrorBuffer error = *(const ErrorBuffer*)ctx;
    proc->display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (proc->display == EGL_NO_DISPLAY || !eglInitialize(proc->display, NULL, NULL)) {
        return fail(error, "EGL display initialization failed");
    }
    proc->egl_initialized = true;
    if (!eglBindAPI(EGL_OPENGL_ES_API)) {
        return fail(error, "eglBindAPI failed");
    }

    const EGLint config_attrs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_NONE
    };
    EGLConfig config;
    EGLint count = 0;
    if (!eglChooseConfig(proc->display, config_attrs, &config, 1, &count) || count == 0) {
        return fail(error, "No RGBA8 GLES3 pbuffer config");
    }
    const EGLint context32_attrs[] = {
        EGL_CONTEXT_MAJOR_VERSION_KHR, 3, EGL_CONTEXT_MINOR_VERSION_KHR, 2, EGL_NONE
    };
    proc->context = eglCreateContext(proc->display, config, EGL_NO_CONTEXT, context32_attrs);
    if (proc->context == EGL_NO_CONTEXT) {
        const EGLint context30_attrs[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
        proc->context = eglCreateContext(proc->display, config, EGL_NO_CONTEXT, context30_attrs);
    }
    if (proc->context == EGL_NO_CONTEXT) {
        return fail(error, "eglCreateContext failed");
    }
    const EGLint pbuffer_attrs[] = {EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE};
    proc->surface = eglCreatePbufferSurface(proc->display, config, pbuffer_attrs);
    if (proc->surface == EGL_NO_SURFACE ||
        !eglMakeCurrent(proc->display, proc->surface, proc->surface, proc->context)) {
        return fail(error, "EGL pbuffer setup failed");
    }

    GLint major = 0;
    glGetIntegerv(GL_MAJOR_VERSION, &major);
    if (major < 3) {
        return fail(error, "GLES 3.0 or newer is required");
    }
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

    const GLubyte* renderer = glGetString(GL_RENDERER);
    const GLubyte* version = glGetString(GL_VERSION);
    snprintf(proc->renderer, sizeof(proc->renderer), "%s",
             renderer != NULL ? (const char*)renderer : "");
    snprintf(proc->version, sizeof(proc->version), "%s",
             version != NULL ? (const char*)version : "");

    proc->create_image = (PFNEGLCREATEIMAGEKHRPROC)eglGetProcAddress("eglCreateImageKHR");
    proc->destroy_image = (PFNEGLDESTROYIMAGEKHRPROC)eglGetProcAddress("eglDestroyImageKHR");
    proc->image_target_texture =
        (PFNGLEGLIMAGETARGETTEXTURE2DOESPROC)eglGetProcAddress("glEGLImageTargetTexture2DOES");
    proc->get_native_client_buffer =
        (RifeEglGetNativeClientBufferFn)eglGetProcAddress("eglGetNativeClientBufferANDROID");
    if (proc->create_image == NULL || proc->destroy_image == NULL ||
        proc->image_target_texture == NULL || proc->get_native_client_buffer == NULL) {
        return fail(error, "Missing EGLImage/AHardwareBuffer entry points");
    }

    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &proc->max_texture_size);
    glGenFramebuffers(1, &proc->downscale_fbo);
    glGenFramebuffers(1, &proc->draw_fbo);
    if (!init_programs(proc)) {
        return fail(error, "Could not initialize required GLES programs or uniforms");
    }
    if (!ensure_texture(proc, &proc->downscale_tex, GL_RGBA8, proc->input_w, proc->input_h) ||
        !gl_ok("initialize GLES resources") || proc->downscale_fbo == 0 || proc->draw_fbo == 0) {
        return fail(error, "Could not initialize GLES textures and framebuffers");
    }
    __android_log_print(ANDROID_LOG_INFO, LOG_TAG, "%s, %s", proc->renderer, proc->version);
    return true;
}

/* 销毁当前线程的 EGL 上下文、离屏 Pbuffer 表面与显示连接，释放全部 GPU 资源。 */
static void cleanup_gl(MaliGlesProcessor* proc)
{
    /* Destroying the context releases its textures, framebuffers, and programs. */
    if (proc->egl_initialized) {
        eglMakeCurrent(proc->display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (proc->surface != EGL_NO_SURFACE) {
            eglDestroySurface(proc->display, proc->surface);
        }
        if (proc->context != EGL_NO_CONTEXT) {
            eglDestroyContext(proc->display, proc->context);
        }
        eglTerminate(proc->display);
    }
    eglReleaseThread();
}

/* 判断是否存在已提交但尚未执行完毕的异步原帧渲染任务（需持有 proc->mutex）。 */
/* The caller holds proc->mutex while inspecting or changing the worker queue. */
static bool orig_stage_active(const MaliGlesProcessor* proc)
{
    return proc->orig_job.pending && !proc->orig_job.task.done;
}

/* 专有 GLES 工作线程主循环：独占 EGL 上下文并依次消费同步渲染任务与异步原帧任务。 */
static void* gl_worker(void* arg)
{
    MaliGlesProcessor* proc = arg;
    pthread_mutex_lock(&proc->mutex);
    for (;;) {
        while (proc->task == NULL && !orig_stage_active(proc) && !proc->stopping) {
            pthread_cond_wait(&proc->cv_task, &proc->mutex);
        }

        GlTask* task = proc->task;
        if (task == NULL) {
            if (!orig_stage_active(proc)) {
                break;
            }
            task = &proc->orig_job.task;
        }
        pthread_mutex_unlock(&proc->mutex);
        const bool ok = task->fn(proc, task->ctx);
        pthread_mutex_lock(&proc->mutex);
        task->ok = ok;
        task->done = true;
        if (proc->task == task) {
            proc->task = NULL;
        }
        pthread_cond_broadcast(&proc->cv_done);
    }
    pthread_mutex_unlock(&proc->mutex);
    cleanup_gl(proc);
    return NULL;
}

/* 递减等待中的外部任务调用者计数，在销毁阶段全部退出时唤醒销毁线程。 */
static void end_task_wait(MaliGlesProcessor* proc)
{
    if (--proc->task_waiters == 0 && proc->stopping) {
        pthread_cond_broadcast(&proc->cv_done);
    }
}

/* 将回调任务同步派发到专有 GL 线程执行，并阻塞等待该任务完成返回结果。 */
static bool run_on_gl_thread(MaliGlesProcessor* proc, GlTaskFn fn, void* ctx)
{
    GlTask task = {.fn = fn, .ctx = ctx};
    pthread_mutex_lock(&proc->mutex);
    ++proc->task_waiters;
    while ((proc->task != NULL || orig_stage_active(proc)) && !proc->stopping) {
        pthread_cond_wait(&proc->cv_done, &proc->mutex);
    }
    if (!proc->stopping) {
        proc->task = &task;
        pthread_cond_signal(&proc->cv_task);
        while (!task.done) {
            pthread_cond_wait(&proc->cv_done, &proc->mutex);
        }
    }
    end_task_wait(proc);
    pthread_mutex_unlock(&proc->mutex);
    return task.ok;
}

/* 创建 Mali GLES 处理器：分配回读缓冲与同步原语，启动 GL 线程并完成上下文初始化。 */
MaliGlesProcessor* mali_gles_create(int flow_w, int flow_h, char* err_buf, size_t err_cap)
{
    ErrorBuffer error = {err_buf, err_cap};
    if (err_buf != NULL && err_cap != 0) {
        err_buf[0] = '\0';
    }
    if (flow_w <= 0 || flow_h <= 0 || (size_t)flow_w > SIZE_MAX / 4 / (size_t)flow_h) {
        fail(error, "Invalid downscale dimensions");
        return NULL;
    }

    MaliGlesProcessor* proc = calloc(1, sizeof(*proc));
    if (proc == NULL) {
        fail(error, "Could not allocate GLES processor");
        return NULL;
    }
    proc->display = EGL_NO_DISPLAY;
    proc->context = EGL_NO_CONTEXT;
    proc->surface = EGL_NO_SURFACE;
    proc->input_w = flow_w;
    proc->input_h = flow_h;
    proc->readback = malloc((size_t)flow_w * (size_t)flow_h * 4);
    if (proc->readback == NULL || pthread_mutex_init(&proc->mutex, NULL) != 0) {
        goto free_processor;
    }
    if (pthread_cond_init(&proc->cv_task, NULL) != 0) {
        goto free_mutex;
    }
    if (pthread_cond_init(&proc->cv_done, NULL) != 0) {
        goto free_task_cond;
    }
    if (pthread_create(&proc->worker, NULL, gl_worker, proc) != 0) {
        goto free_done_cond;
    }
    proc->ready = run_on_gl_thread(proc, init_gl, &error);
    if (!proc->ready) {
        mali_gles_destroy(proc);
        return NULL;
    }
    return proc;

free_done_cond:
    pthread_cond_destroy(&proc->cv_done);
free_task_cond:
    pthread_cond_destroy(&proc->cv_task);
free_mutex:
    pthread_mutex_destroy(&proc->mutex);
free_processor:
    free(proc->readback);
    free(proc);
    fail(error, "Could not allocate GL worker resources");
    return NULL;
}

/* 通知 GL 工作线程停止、等待在途调用退出并回收线程、同步原语与内存资源。 */
void mali_gles_destroy(MaliGlesProcessor* proc)
{
    if (proc == NULL) {
        return;
    }
    pthread_mutex_lock(&proc->mutex);
    proc->stopping = true;
    pthread_cond_signal(&proc->cv_task);
    pthread_cond_broadcast(&proc->cv_done);
    while (proc->task_waiters != 0) {
        pthread_cond_wait(&proc->cv_done, &proc->mutex);
    }
    pthread_mutex_unlock(&proc->mutex);
    pthread_join(proc->worker, NULL);
    pthread_cond_destroy(&proc->cv_done);
    pthread_cond_destroy(&proc->cv_task);
    pthread_mutex_destroy(&proc->mutex);
    free(proc->readback);
    free(proc);
}

/* 查询 Mali GLES 处理器是否已成功初始化并可接受渲染请求。 */
bool mali_gles_is_ready(const MaliGlesProcessor* proc)
{
    return proc != NULL && proc->ready;
}

/* 返回底层 GLES 渲染器名称字符串（如 Mali-G52）。 */
const char* mali_gles_renderer(const MaliGlesProcessor* proc)
{
    return proc != NULL ? proc->renderer : "";
}

/* 返回底层 OpenGL ES 驱动版本字符串。 */
const char* mali_gles_version(const MaliGlesProcessor* proc)
{
    return proc != NULL ? proc->version : "";
}

/* 将 AHardwareBuffer 零拷贝导入为 EGLImageKHR，并绑定为指定类型的 GLES 纹理对象。 */
static bool import_image(MaliGlesProcessor* proc, AHardwareBuffer* buffer, GLenum target,
                         ImportedImage* out)
{
    AHardwareBuffer_Desc desc = {0};
    AHardwareBuffer_describe(buffer, &desc);
    if (desc.layers != 1 || desc.width == 0 || desc.height == 0 ||
        desc.width > (uint32_t)proc->max_texture_size ||
        desc.height > (uint32_t)proc->max_texture_size) {
        __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "Invalid EGLImage buffer dimensions");
        return false;
    }

    const EGLClientBuffer client_buffer = proc->get_native_client_buffer(buffer);
    if (client_buffer == NULL) {
        __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "eglGetNativeClientBufferANDROID failed");
        return false;
    }
    const EGLint attrs[] = {EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_NONE};
    out->image = proc->create_image(proc->display, EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID,
                                    client_buffer, attrs);
    if (out->image == EGL_NO_IMAGE_KHR) {
        __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "eglCreateImageKHR failed (EGL 0x%x)",
                            (unsigned int)eglGetError());
        return false;
    }

    out->tex.w = (int)desc.width;
    out->tex.h = (int)desc.height;
    glGenTextures(1, &out->tex.id);
    bind_texture(0, target, out->tex.id);
    proc->image_target_texture(target, out->image);
    set_sampling(target);
    return gl_ok("bind EGLImage texture") && out->tex.id != 0;
}

/* 释放已导入图像关联的 GL 纹理对象及 EGLImageKHR 句柄。 */
static void release_image(MaliGlesProcessor* proc, ImportedImage* image)
{
    glDeleteTextures(1, &image->tex.id);
    if (image->image != EGL_NO_IMAGE_KHR) {
        proc->destroy_image(proc->display, image->image);
    }
}

/* 解绑当前帧缓冲区的颜色附件 0，并恢复默认帧缓冲绑定状态。 */
static void detach_color(GLenum target)
{
    glFramebufferTexture2D(target, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
    glBindFramebuffer(target, 0);
}

/* 将目标纹理挂载到 FBO 颜色附件 0，校验完整性并调用 glInvalidateFramebuffer 跳过 Mali 瓦片回载。 */
static bool attach_color(GLenum target, GLuint fbo, GLuint texture)
{
    glBindFramebuffer(target, fbo);
    glFramebufferTexture2D(target, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
    const GLenum status = glCheckFramebufferStatus(target);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "Incomplete framebuffer (0x%x)",
                            (unsigned int)status);
        detach_color(target);
        return false;
    }
    /* Every pass overwrites the entire target, so old tile contents can be discarded. */
    const GLenum att = GL_COLOR_ATTACHMENT0;
    glInvalidateFramebuffer(target, 1, &att);
    return true;
}

/* 通过全屏三角形将源视频纹理硬件双线性下采样绘制到模型输入尺寸的离屏纹理。 */
static void draw_downscale(const MaliGlesProcessor* proc, GLenum target, GLuint source,
                           const GlTexture* dst)
{
    const DownscaleProgram* prog = target == GL_TEXTURE_EXTERNAL_OES ? &proc->downscale_oes
                                                                    : &proc->downscale_2d;
    glViewport(0, 0, dst->w, dst->h);
    glUseProgram(prog->id);
    bind_texture(0, target, source);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

typedef struct DownscaleTask {
    AHardwareBuffer* src;
    uint8_t* rgb;
    float* out_ms;
} DownscaleTask;

/* GL 线程任务：导入硬件视频帧、执行下采样渲染、回读 RGBA 像素并紧密打包为 RGB888。 */
static bool downscale_task(MaliGlesProcessor* proc, void* ctx)
{
    DownscaleTask* task = ctx;
    const double start = monotonic_ms();
    ImportedImage src = {0};
    clear_gl_errors();
    bool ok = import_image(proc, task->src, GL_TEXTURE_EXTERNAL_OES, &src);
    if (ok) {
        const GlTexture* dst = &proc->downscale_tex;
        ok = attach_color(GL_FRAMEBUFFER, proc->downscale_fbo, dst->id);
        if (ok) {
            draw_downscale(proc, GL_TEXTURE_EXTERNAL_OES, src.tex.id, dst);
            glReadPixels(0, 0, dst->w, dst->h, GL_RGBA, GL_UNSIGNED_BYTE, proc->readback);
            ok = gl_ok("downscale readback");
            if (ok) {
                const size_t pixels = (size_t)dst->w * (size_t)dst->h;
                for (size_t i = 0; i < pixels; ++i) {
                    memcpy(task->rgb + i * 3, proc->readback + i * 4, 3);
                }
            }
            detach_color(GL_FRAMEBUFFER);
        }
    }
    if (!ok && src.tex.id != 0) {
        glFinish();
    }
    release_image(proc, &src);
    if (ok && task->out_ms != NULL) {
        *task->out_ms = (float)(monotonic_ms() - start);
    }
    return ok;
}

/* 同步将视频帧 AHardwareBuffer 缩放并回读为 NPU 推理所需的 RGB888 字节数组。 */
bool mali_gles_downscale_to_rgb888(MaliGlesProcessor* proc, AHardwareBuffer* src,
                                  uint8_t* dst_rgb888, float* out_ms)
{
    if (out_ms != NULL) {
        *out_ms = 0.0f;
    }
    if (!mali_gles_is_ready(proc) || src == NULL || dst_rgb888 == NULL) {
        return false;
    }
    DownscaleTask task = {.src = src, .rgb = dst_rgb888, .out_ms = out_ms};
    return run_on_gl_thread(proc, downscale_task, &task);
}

/* 将 NPU 输出的双向光流与融合掩码上传到 RGBA16F/R16F 纹理并绑定至单元 2、3。 */
static bool upload_flow(MaliGlesProcessor* proc, const float* flow, const float* mask, int w, int h)
{
    if (!ensure_texture(proc, &proc->flow_tex, GL_RGBA16F, w, h) ||
        !ensure_texture(proc, &proc->mask_tex, GL_R16F, w, h)) {
        return false;
    }
    bind_texture(2, GL_TEXTURE_2D, proc->flow_tex.id);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_FLOAT, flow);
    bind_texture(3, GL_TEXTURE_2D, proc->mask_tex.id);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RED, GL_FLOAT, mask);
    return gl_ok("upload optical flow and mask");
}

/* 执行 RIFE 双向光流形变与掩码融合绘制通道，将合成的中间帧直接渲染至目标纹理。 */
static bool warp(MaliGlesProcessor* proc, GLenum target, const GlTexture* prev,
                 const GlTexture* curr, const GlTexture* dst, float flow_gain)
{
    if (!attach_color(GL_DRAW_FRAMEBUFFER, proc->draw_fbo, dst->id)) {
        return false;
    }
    const WarpProgram* prog = target == GL_TEXTURE_EXTERNAL_OES ? &proc->warp_oes
                                                               : &proc->warp_2d;
    glViewport(0, 0, dst->w, dst->h);
    glUseProgram(prog->id);
    bind_texture(0, target, prev->id);
    bind_texture(1, target, curr->id);
    glUniform2f(prog->inv_flow_scale, 1.0f / proc->input_w, 1.0f / proc->input_h);
    glUniform1f(prog->flow_gain, flow_gain);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    detach_color(GL_DRAW_FRAMEBUFFER);
    return gl_ok("draw warp");
}

/* 判断输出纹理在宽度或高度上是否大于输入纹理，即是否触发了空间放大。 */
static bool upscale_needed(const GlTexture* src, const GlTexture* dst)
{
    return dst->w > src->w || dst->h > src->h;
}

/* 执行 AMD FSR 1.0 简化 RCAS 锐化与放大渲染通道，支持对比分屏演示模式。 */
static bool fsr(MaliGlesProcessor* proc, GLenum target, const GlTexture* src, const GlTexture* dst,
                const RifeGlesRenderParams* params)
{
    if (!attach_color(GL_DRAW_FRAMEBUFFER, proc->draw_fbo, dst->id)) {
        return false;
    }
    const FsrProgram* prog = target == GL_TEXTURE_EXTERNAL_OES ? &proc->fsr_oes : &proc->fsr_2d;
    float tap_x = 1.0f / dst->w;
    float tap_y = 1.0f / dst->h;
    if (upscale_needed(src, dst)) {
        tap_x = fmaxf(tap_x, 0.65f / src->w);
        tap_y = fmaxf(tap_y, 0.65f / src->h);
    }

    glViewport(0, 0, dst->w, dst->h);
    glUseProgram(prog->id);
    bind_texture(0, target, src->id);
    glUniform2f(prog->tap_step, tap_x, tap_y);
    glUniform1f(prog->sharpness, params->do_fsr ? params->fsr_sharpness : 0.0f);
    glUniform1f(prog->coring, params->fsr_coring);
    glUniform1f(prog->demo_split_x, params->demo_split ? 0.5f * dst->w : 0.0f);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    detach_color(GL_DRAW_FRAMEBUFFER);
    return gl_ok("draw FSR");
}

/* 等待 GPU 管线冲刷完成并记录当前子渲染阶段耗时（用于基准测试细分统计）。 */
static void end_timed_stage(float* elapsed, double start)
{
    glFinish();
    *elapsed = (float)(monotonic_ms() - start);
}

/* GL 线程核心渲染任务：导入输入输出 EGLImage，按配置执行插帧光流形变与 FSR 锐化直写。 */
static bool render_task(MaliGlesProcessor* proc, void* ctx)
{
    const RenderTask* task = ctx;
    const RifeGlesRenderParams* params = task->params;
    const bool do_mid = params->do_rife && task->prev_src != NULL && task->out_mid != NULL &&
                        task->flow != NULL && task->mask != NULL;
    const bool do_orig = params->want_orig_out && task->out_curr != NULL;
    if (!do_mid && !do_orig) {
        return true;
    }

    const double start = monotonic_ms();
    ImportedImage curr = {0}, prev = {0}, mid = {0}, orig = {0};
    bool ok = false;
    clear_gl_errors();
    if (!import_image(proc, task->curr_src, GL_TEXTURE_EXTERNAL_OES, &curr)) {
        goto cleanup;
    }

    if (do_mid) {
        if (!import_image(proc, task->prev_src, GL_TEXTURE_EXTERNAL_OES, &prev) ||
            !import_image(proc, task->out_mid, GL_TEXTURE_2D, &mid)) {
            goto cleanup;
        }
        if (prev.tex.w != curr.tex.w || prev.tex.h != curr.tex.h) {
            __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "RIFE source dimensions differ");
            goto cleanup;
        }
    }
    if (do_orig && !import_image(proc, task->out_curr, GL_TEXTURE_2D, &orig)) {
        goto cleanup;
    }

    if (do_mid) {
        const double warp_start = task->stages != NULL ? monotonic_ms() : 0.0;
        const bool filter_mid = params->do_fsr || upscale_needed(&curr.tex, &mid.tex) ||
                                params->demo_split;
        if (!upload_flow(proc, task->flow, task->mask, task->flow_w, task->flow_h) ||
            (filter_mid && !ensure_texture(proc, &proc->warp_mid_tex, GL_RGBA8,
                                           curr.tex.w, curr.tex.h))) {
            goto cleanup;
        }
        const GlTexture* warp_dst = filter_mid ? &proc->warp_mid_tex : &mid.tex;
        if (!warp(proc, GL_TEXTURE_EXTERNAL_OES, &prev.tex, &curr.tex, warp_dst,
                  params->flow_gain)) {
            goto cleanup;
        }
        if (task->stages != NULL) {
            end_timed_stage(&task->stages->warp_ms, warp_start);
        }

        if (filter_mid) {
            const double fsr_start = task->stages != NULL ? monotonic_ms() : 0.0;
            if (!fsr(proc, GL_TEXTURE_2D, warp_dst, &mid.tex, params)) {
                goto cleanup;
            }
            if (task->stages != NULL) {
                end_timed_stage(&task->stages->fsr_mid_ms, fsr_start);
            }
        }
    }

    if (do_orig) {
        const double orig_start = task->stages != NULL ? monotonic_ms() : 0.0;
        if (!fsr(proc, GL_TEXTURE_EXTERNAL_OES, &curr.tex, &orig.tex, params)) {
            goto cleanup;
        }
        if (task->stages != NULL) {
            end_timed_stage(&task->stages->fsr_orig_ms, orig_start);
        }
    }
    ok = true;

cleanup:
    glFinish();
    ok = gl_ok("finish GPU stage") && ok;
    release_image(proc, &orig);
    release_image(proc, &mid);
    release_image(proc, &prev);
    release_image(proc, &curr);
    if (ok && task->out_ms != NULL) {
        *task->out_ms = (float)(monotonic_ms() - start);
    }
    return ok;
}

/* 同步在 GL 线程执行完整的 GPU 渲染阶段（RIFE 中间帧形变+FSR 及/或原帧 FSR 输出）。 */
bool mali_gles_process_gpu_stage(MaliGlesProcessor* proc, AHardwareBuffer* prev_src,
                                AHardwareBuffer* curr_src, const float* flow_rgba32f,
                                const float* mask_r32f, int flow_w, int flow_h,
                                AHardwareBuffer* out_mid, AHardwareBuffer* out_curr,
                                const RifeGlesRenderParams* params, float* out_gpu_ms)
{
    if (out_gpu_ms != NULL) {
        *out_gpu_ms = 0.0f;
    }
    if (!mali_gles_is_ready(proc) || curr_src == NULL || params == NULL) {
        return false;
    }
    RenderTask task = {
        .prev_src = prev_src, .curr_src = curr_src, .flow = flow_rgba32f, .mask = mask_r32f,
        .flow_w = flow_w, .flow_h = flow_h, .out_mid = out_mid, .out_curr = out_curr,
        .params = params, .out_ms = out_gpu_ms
    };
    return run_on_gl_thread(proc, render_task, &task);
}

/* 异步原帧 FSR 渲染包装回调：执行 render_task 后安全释放额外持有的 AHB 引用计数。 */
static bool orig_stage_task(MaliGlesProcessor* proc, void* ctx)
{
    RenderTask* task = ctx;
    const bool ok = render_task(proc, task);
    AHardwareBuffer_release(task->out_curr);
    AHardwareBuffer_release(task->curr_src);
    task->out_curr = NULL;
    task->curr_src = NULL;
    return ok;
}

/* 非阻塞提交原帧 FSR 渲染任务到 GL 线程，使其与 NPU 光流推理并行重叠执行。 */
static bool queue_orig_stage(MaliGlesProcessor* proc, AHardwareBuffer* curr_src,
                             AHardwareBuffer* out_curr, const RifeGlesRenderParams* params,
                             bool profile)
{
    if (!mali_gles_is_ready(proc) || curr_src == NULL || out_curr == NULL || params == NULL) {
        return false;
    }

    pthread_mutex_lock(&proc->mutex);
    OrigStageJob* job = &proc->orig_job;
    if (proc->stopping || job->pending) {
        pthread_mutex_unlock(&proc->mutex);
        return false;
    }

    AHardwareBuffer_acquire(curr_src);
    AHardwareBuffer_acquire(out_curr);
    job->params = *params;
    job->params.do_rife = false;
    job->params.want_orig_out = true;
    job->render = (RenderTask){
        .curr_src = curr_src, .out_curr = out_curr, .params = &job->params,
        .out_ms = &job->gpu_ms, .stages = profile ? &job->stages : NULL
    };
    job->task = (GlTask){.fn = orig_stage_task, .ctx = &job->render};
    job->pending = true;
    pthread_cond_signal(&proc->cv_task);
    pthread_mutex_unlock(&proc->mutex);
    return true;
}

/* 异步启动当前原始帧的 GPU FSR 渲染阶段，立即返回以便调用线程并发运行 NPU 推理。 */
bool mali_gles_begin_orig_stage(MaliGlesProcessor* proc, AHardwareBuffer* curr_src,
                                AHardwareBuffer* out_curr, const RifeGlesRenderParams* params)
{
    return queue_orig_stage(proc, curr_src, out_curr, params, false);
}

/* 等待先前提交的异步原帧渲染任务完成，收集 GPU/FSR 耗时并复位任务状态。 */
static bool collect_orig_stage(MaliGlesProcessor* proc, float* out_gpu_ms, float* out_fsr_ms)
{
    if (out_gpu_ms != NULL) {
        *out_gpu_ms = 0.0f;
    }
    if (out_fsr_ms != NULL) {
        *out_fsr_ms = 0.0f;
    }
    if (!mali_gles_is_ready(proc)) {
        return false;
    }

    pthread_mutex_lock(&proc->mutex);
    OrigStageJob* job = &proc->orig_job;
    if (!job->pending || job->finishing) {
        pthread_mutex_unlock(&proc->mutex);
        return false;
    }
    job->finishing = true;
    ++proc->task_waiters;
    while (!job->task.done) {
        pthread_cond_wait(&proc->cv_done, &proc->mutex);
    }
    const bool ok = job->task.ok;
    if (ok && out_gpu_ms != NULL) {
        *out_gpu_ms = job->gpu_ms;
    }
    if (ok && out_fsr_ms != NULL) {
        *out_fsr_ms = job->stages.fsr_orig_ms;
    }
    *job = (OrigStageJob){0};
    end_task_wait(proc);
    pthread_mutex_unlock(&proc->mutex);
    return ok;
}

/* 阻塞等待异步原帧渲染阶段结束并返回该阶段实际 GPU 耗时。 */
bool mali_gles_finish_orig_stage(MaliGlesProcessor* proc, float* out_gpu_ms)
{
    return collect_orig_stage(proc, out_gpu_ms, NULL);
}

/* 分配基准测试使用的 RGBA8888 硬件图形缓冲区（AHardwareBuffer）。 */
static bool allocate_bench_buffer(int w, int h, uint64_t usage, AHardwareBuffer** out)
{
    const AHardwareBuffer_Desc desc = {
        .width = (uint32_t)w, .height = (uint32_t)h, .layers = 1,
        .format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM, .usage = usage
    };
    return AHardwareBuffer_allocate(&desc, out) == 0;
}

/* 向基准测试缓冲区写入带平移偏移量的圆环/棋盘/斜线合成图案，用于检验光流与锐化效果。 */
static bool fill_bench_buffer(AHardwareBuffer* buffer, int dx, int dy)
{
    AHardwareBuffer_Desc desc = {0};
    AHardwareBuffer_describe(buffer, &desc);
    void* addr = NULL;
    if (AHardwareBuffer_lock(buffer, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, NULL, &addr) != 0) {
        return false;
    }
    const int64_t radius = (desc.width < desc.height ? desc.width : desc.height) / 4;
    const int64_t inner = radius > 4 ? radius - 4 : 0;
    for (uint32_t y = 0; y < desc.height; ++y) {
        uint8_t* row = (uint8_t*)addr + (size_t)y * desc.stride * 4;
        for (uint32_t x = 0; x < desc.width; ++x) {
            const int64_t px = (int64_t)x - dx;
            const int64_t py = (int64_t)y - dy;
            const int64_t rx = px - desc.width / 2;
            const int64_t ry = py - desc.height / 2;
            const int64_t distance2 = rx * rx + ry * ry;
            const bool ring = distance2 >= inner * inner && distance2 <= radius * radius;
            const bool checker = (((px + 32) / 32 + (py + 32) / 32) % 2) != 0;
            const bool diagonal = (px + py + 64) % 47 < 3;
            row[x * 4 + 0] = ring ? 255 : (diagonal ? 40 : (checker ? 150 : 40));
            row[x * 4 + 1] = ring ? 245 : (diagonal ? 205 : (checker ? 96 : 32));
            row[x * 4 + 2] = ring ? 190 : (diagonal ? 240 : (checker ? 46 : 105));
            row[x * 4 + 3] = 255;
        }
    }
    return AHardwareBuffer_unlock(buffer, NULL) == 0;
}

/* 将 RGBA8888 硬件缓冲区锁定读取并转储为二进制 P6 PPM 图像文件，便于离线画质检查。 */
static bool dump_ppm(const char* dir, const char* name, AHardwareBuffer* buffer)
{
    const size_t path_size = strlen(dir) + strlen(name) + 2;
    char* path = malloc(path_size);
    if (path == NULL) {
        return false;
    }
    snprintf(path, path_size, "%s/%s", dir, name);
    FILE* file = fopen(path, "wb");
    free(path);
    if (file == NULL) {
        return false;
    }

    AHardwareBuffer_Desc desc = {0};
    AHardwareBuffer_describe(buffer, &desc);
    const size_t row_bytes = (size_t)desc.width * 3;
    uint8_t* row = malloc(row_bytes);
    void* addr = NULL;
    bool ok = row != NULL &&
              AHardwareBuffer_lock(buffer, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, NULL,
                                   &addr) == 0;
    if (ok) {
        ok = fprintf(file, "P6\n%" PRIu32 " %" PRIu32 "\n255\n",
                     desc.width, desc.height) > 0;
        for (uint32_t y = 0; ok && y < desc.height; ++y) {
            const uint8_t* src = (const uint8_t*)addr + (size_t)y * desc.stride * 4;
            for (size_t x = 0; x < desc.width; ++x) {
                memcpy(row + x * 3, src + x * 4, 3);
            }
            ok = fwrite(row, 1, row_bytes, file) == row_bytes;
        }
        ok = AHardwareBuffer_unlock(buffer, NULL) == 0 && ok;
    }
    free(row);
    return fclose(file) == 0 && ok;
}

/* 运行离线端到端基准测试（含 3 轮预热、NPU/GPU 异步重叠计时与可选 PPM 图像转储）。 */
bool mali_gles_run_benchmark(MaliGlesProcessor* proc, RknnFlowEstimator* npu,
                            int src_w, int src_h, int dst_w, int dst_h, int iterations,
                            bool demo_split, const char* dump_dir, RifeBenchmarkReport* out_report,
                            char* err_buf, size_t err_cap)
{
    const ErrorBuffer error = {err_buf, err_cap};
    if (err_buf != NULL && err_cap != 0) {
        err_buf[0] = '\0';
    }
    if (out_report != NULL) {
        *out_report = (RifeBenchmarkReport){0};
    }
    const bool use_npu = rknn_flow_is_ready(npu);
    if (!mali_gles_is_ready(proc) || out_report == NULL ||
        iterations <= 0 || !valid_texture_size(proc, src_w, src_h) ||
        !valid_texture_size(proc, dst_w, dst_h) ||
        (use_npu && (proc->input_w != rknn_flow_input_width(npu) ||
                     proc->input_h != rknn_flow_input_height(npu)))) {
        return fail(error, "Invalid benchmark arguments or mismatched model input dimensions");
    }

    const int flow_w = use_npu ? rknn_flow_output_width(npu) : proc->input_w;
    const int flow_h = use_npu ? rknn_flow_output_height(npu) : proc->input_h;
    if (!valid_texture_size(proc, flow_w, flow_h)) {
        return fail(error, "Model flow output exceeds GLES texture limits");
    }
    if ((size_t)flow_w > SIZE_MAX / (4 * sizeof(float)) / (size_t)flow_h) {
        return fail(error, "Benchmark flow buffer size exceeds addressable memory");
    }
    const size_t rgb_bytes = (size_t)proc->input_w * (size_t)proc->input_h * 3;
    const size_t flow_pixels = (size_t)flow_w * (size_t)flow_h;
    const bool dump = dump_dir != NULL && dump_dir[0] != '\0';
    const uint64_t src_usage = AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE |
                               AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                               (dump ? AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN : 0);
    const uint64_t dst_usage = AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT |
                               AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE |
                               (dump ? AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN : 0);

    enum { SRC0, SRC1, MID, ORIG, BUFFER_COUNT };
    AHardwareBuffer* buffers[BUFFER_COUNT] = {0};
    uint8_t* rgb0 = malloc(rgb_bytes);
    uint8_t* rgb1 = malloc(rgb_bytes);
    float* flow = use_npu ? malloc(flow_pixels * 4 * sizeof(*flow))
                          : calloc(flow_pixels, 4 * sizeof(*flow));
    float* mask = malloc(flow_pixels * sizeof(*mask));
    const char* problem = "Could not allocate benchmark CPU buffers";
    if (rgb0 == NULL || rgb1 == NULL || flow == NULL || mask == NULL) {
        goto cleanup;
    }

    if (!use_npu) {
        for (size_t i = 0; i < flow_pixels; ++i) {
            mask[i] = 0.5f;
        }
    }

    problem = "Could not allocate benchmark hardware buffers";
    if (!allocate_bench_buffer(src_w, src_h, src_usage, &buffers[SRC0]) ||
        !allocate_bench_buffer(src_w, src_h, src_usage, &buffers[SRC1]) ||
        !allocate_bench_buffer(dst_w, dst_h, dst_usage, &buffers[MID]) ||
        !allocate_bench_buffer(dst_w, dst_h, dst_usage, &buffers[ORIG])) {
        goto cleanup;
    }
    problem = "Could not fill benchmark hardware buffers";
    if (!fill_bench_buffer(buffers[SRC0], 0, 0) || !fill_bench_buffer(buffers[SRC1], 14, 6)) {
        goto cleanup;
    }

    /* Simulate the previous frame's RGB slot already being populated. */
    problem = "Benchmark previous-frame downscale failed";
    if (!mali_gles_downscale_to_rgb888(proc, buffers[SRC0], rgb0, NULL)) {
        goto cleanup;
    }

    const RifeGlesRenderParams params = {
        .do_rife = true, .do_fsr = true, .demo_split = demo_split,
        .fsr_sharpness = 0.65f, .fsr_coring = 0.025f, .flow_gain = 1.0f
    };
    GpuStageTimes stages = {0};
    RenderTask mid_render = {
        .prev_src = buffers[SRC0], .curr_src = buffers[SRC1], .flow = flow, .mask = mask,
        .flow_w = flow_w, .flow_h = flow_h, .out_mid = buffers[MID],
        .params = &params, .stages = &stages
    };
    double downscale_sum = 0.0, npu_sum = 0.0, warp_sum = 0.0;
    double mid_sum = 0.0, orig_sum = 0.0, pair_sum = 0.0;
    for (int i = -3; i < iterations; ++i) {
        float scale1, npu_ms = 0.0f;
        const double start = monotonic_ms();
        problem = "Benchmark downscale failed";
        if (!mali_gles_downscale_to_rgb888(proc, buffers[SRC1], rgb1, &scale1)) {
            goto cleanup;
        }
        problem = "Could not queue benchmark original-frame render";
        if (!queue_orig_stage(proc, buffers[SRC1], buffers[ORIG], &params, true)) {
            goto cleanup;
        }
        const bool npu_ok = !use_npu ||
                            rknn_flow_estimate_buffers(npu, rgb0, rgb1, flow, mask, &npu_ms);
        float fsr_orig_ms;
        const bool orig_ok = collect_orig_stage(proc, NULL, &fsr_orig_ms);
        if (!npu_ok || !orig_ok) {
            problem = npu_ok ? "Benchmark original-frame render failed"
                             : "Benchmark RKNN inference failed";
            goto cleanup;
        }
        problem = "Benchmark midpoint render failed";
        if (!run_on_gl_thread(proc, render_task, &mid_render)) {
            goto cleanup;
        }
        if (i >= 0) {
            pair_sum += monotonic_ms() - start;
            downscale_sum += scale1;
            npu_sum += npu_ms;
            warp_sum += stages.warp_ms;
            mid_sum += stages.fsr_mid_ms;
            orig_sum += fsr_orig_ms;
        }
    }

    if (dump) {
        problem = "Could not write benchmark PPM files";
        if ((mkdir(dump_dir, 0755) != 0 && errno != EEXIST) ||
            !dump_ppm(dump_dir, "bench_in0.ppm", buffers[SRC0]) ||
            !dump_ppm(dump_dir, "bench_in1.ppm", buffers[SRC1]) ||
            !dump_ppm(dump_dir, "bench_mid_rife_fsr.ppm", buffers[MID]) ||
            !dump_ppm(dump_dir, "bench_orig_fsr.ppm", buffers[ORIG])) {
            goto cleanup;
        }
    }

    *out_report = (RifeBenchmarkReport){
        .iterations = iterations, .src_w = src_w, .src_h = src_h, .dst_w = dst_w, .dst_h = dst_h,
        .avg_downscale_ms = (float)(downscale_sum / iterations),
        .avg_npu_ms = (float)(npu_sum / iterations),
        .avg_warp_ms = (float)(warp_sum / iterations),
        .avg_fsr_mid_ms = (float)(mid_sum / iterations),
        .avg_fsr_orig_ms = (float)(orig_sum / iterations),
        .avg_total_pair_ms = (float)(pair_sum / iterations)
    };
    problem = NULL;

cleanup:
    for (size_t i = 0; i < BUFFER_COUNT; ++i) {
        if (buffers[i] != NULL) {
            AHardwareBuffer_release(buffers[i]);
        }
    }
    free(mask);
    free(flow);
    free(rgb1);
    free(rgb0);
    return problem == NULL || fail(error, problem);
}
