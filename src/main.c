#define _POSIX_C_SOURCE 200809L

#include "common/bundle_format.h"
#include "common/rife_ipc.h"
#include "engine/rknn_flow.h"
#include "engine/mali_gles.h"
#include "engine/rife_service.h"
#include "hud/rife_hud.h"

#include <dirent.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <unistd.h>
#include <time.h>

#define EXTRACT_DIR "/data/local/tmp/rife_extract"
#define VENDOR_LIB "/vendor/lib"
//画面参数结构体
typedef struct {
    RifeEngineConfig cfg;
    RifeHudPosition hud_pos;
    bool hud_enabled;
    bool no_inject;
    bool bench;
    const char* plugin_path;
    const char* model_path;
    const char* dump_dir;
    int src_w, src_h;
    int dst_w, dst_h;
    int iters;
} Options;

typedef struct VendorLibOverlay {
    const char* runtime_dir;
    char orig_hw[256];
    bool dir_created;
    bool tmpfs_mounted;
    bool orig_hw_bound;
    bool overlay_mounted;
    bool vendor_hw_bound;
} VendorLibOverlay;

static volatile sig_atomic_t g_stop_requested = 0;

/* 信号处理回调：收到 SIGINT/SIGTERM 时置位退出标志，驱动主循环安全收尾。 */
static void request_stop(int signum)
{
    (void)signum;
    g_stop_requested = 1;
}

/* 向指定输出流打印命令行参数帮助信息。 */
static void usage(FILE* out, const char* name)
{
    fprintf(out,
            "Usage: %s [options]\n"
            "  --rife | --no-rife       Enable or disable RIFE (on)\n"
            "  --fsr | --no-fsr         Enable or disable live FSR (on)\n"
            "  --hud | --no-hud         Enable or disable the floating HUD (on)\n"
            "  --hud-pos <top-center|top-left|top-right> (top-center)\n"
            "  --fsr-sharpness <float>  Live FSR sharpness (0.65)\n"
            "  --fsr-coring <float>     Live FSR coring (0.025)\n"
            "  --max-fsr-scale <float>  Live FSR scale limit (2.0)\n"
            "  --max-size <WxH>         Live FSR size limit (1920x1080)\n"
            "  --demo-split             Show a split-screen comparison\n"
            "  --passthrough            Disable live filtering\n"
            "  --no-inject              Run the engine and HUD without mounting /vendor/lib\n"
            "  --plugin <path>          Override the bundled 32-bit plugin\n"
            "  --model <path>           Override the bundled RKNN model\n"
            "  --bench                  Run the offline GPU stages and optional RKNN inference\n"
            "  --src <WxH>              Benchmark input size (960x540)\n"
            "  --dst <WxH>              Benchmark output size (1920x1080)\n"
            "  --iters <N>              Benchmark iteration count (30)\n"
            "  --dump-dir <dir>         Benchmark PPM directory (/data/local/tmp/rife_bench)\n"
            "  -h | --help              Show this help\n", name);
}

/* 解析十进制正整数（1..INT_MAX），并通过 end 返回解析结束位置。 */
static bool parse_positive_int(const char* str, char** end, int* out)
{
    if (*str < '0' || *str > '9') {
        return false;
    }
    errno = 0;
    const long value = strtol(str, end, 10);
    if (errno != 0 || value <= 0 || value > INT_MAX) {
        return false;
    }
    *out = (int)value;
    return true;
}

/* 解析 "WxH" 格式的分辨率字符串。 */
static bool parse_size(const char* str, int* width, int* height)
{
    char* end;
    return parse_positive_int(str, &end, width) && (*end == 'x' || *end == 'X') &&
           parse_positive_int(end + 1, &end, height) && *end == '\0';
}

/* 解析有限浮点数并按 [lower, normalized ? 1.0 : +inf) 范围校验。 */
static bool parse_float(const char* str, float lower, bool normalized, float* out)
{
    char* end;
    errno = 0;
    const float value = strtof(str, &end);
    if (errno != 0 || end == str || *end != '\0' || !isfinite(value) ||
        value < lower || (normalized && value > 1.0f)) {
        return false;
    }
    *out = value;
    return true;
}

/* 解析全部命令行选项写入 opt；返回 0 成功、1 请求帮助、-1 参数非法。 */
static int parse_options(int argc, char** argv, Options* opt)
{
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            return 1;
        }
        if (strcmp(arg, "--rife") == 0 || strcmp(arg, "--no-rife") == 0) {
            opt->cfg.rife_enabled = strcmp(arg, "--rife") == 0;
        } else if (strcmp(arg, "--fsr") == 0 || strcmp(arg, "--no-fsr") == 0) {
            opt->cfg.fsr_enabled = strcmp(arg, "--fsr") == 0;
        } else if (strcmp(arg, "--hud") == 0 || strcmp(arg, "--no-hud") == 0) {
            opt->hud_enabled = strcmp(arg, "--hud") == 0;
        } else if (strcmp(arg, "--demo-split") == 0) {
            opt->cfg.demo_split = 1;
        } else if (strcmp(arg, "--passthrough") == 0) {
            opt->cfg.enabled = 0;
        } else if (strcmp(arg, "--no-inject") == 0) {
            opt->no_inject = true;
        } else if (strcmp(arg, "--bench") == 0) {
            opt->bench = true;
        } else {
            const char* value = i + 1 < argc ? argv[i + 1] : "";
            bool valid = value[0] != '\0' && strncmp(value, "--", 2) != 0 &&
                         strcmp(value, "-h") != 0;
            if (valid && strcmp(arg, "--hud-pos") == 0) {
                if (strcmp(value, "top-center") == 0) {
                    opt->hud_pos = RIFE_HUD_POS_TOP_CENTER;
                } else if (strcmp(value, "top-left") == 0) {
                    opt->hud_pos = RIFE_HUD_POS_TOP_LEFT;
                } else if (strcmp(value, "top-right") == 0) {
                    opt->hud_pos = RIFE_HUD_POS_TOP_RIGHT;
                } else {
                    valid = false;
                }
            } else if (valid && strcmp(arg, "--fsr-sharpness") == 0) {
                valid = parse_float(value, 0.0f, true, &opt->cfg.fsr_sharpness);
            } else if (valid && strcmp(arg, "--fsr-coring") == 0) {
                valid = parse_float(value, 0.0f, true, &opt->cfg.fsr_coring);
            } else if (valid && strcmp(arg, "--max-fsr-scale") == 0) {
                valid = parse_float(value, 1.0f, false, &opt->cfg.max_fsr_scale);
            } else if (valid && strcmp(arg, "--max-size") == 0) {
                int width, height;
                valid = parse_size(value, &width, &height);
                if (valid) {
                    opt->cfg.max_out_width = (uint32_t)width;
                    opt->cfg.max_out_height = (uint32_t)height;
                }
            } else if (valid && strcmp(arg, "--src") == 0) {
                valid = parse_size(value, &opt->src_w, &opt->src_h);
            } else if (valid && strcmp(arg, "--dst") == 0) {
                valid = parse_size(value, &opt->dst_w, &opt->dst_h);
            } else if (valid && strcmp(arg, "--iters") == 0) {
                char* end;
                valid = parse_positive_int(value, &end, &opt->iters) && *end == '\0';
            } else if (valid && strcmp(arg, "--dump-dir") == 0) {
                opt->dump_dir = value;
            } else if (valid && strcmp(arg, "--plugin") == 0) {
                opt->plugin_path = value;
            } else if (valid && strcmp(arg, "--model") == 0) {
                opt->model_path = value;
            } else {
                valid = false;
            }
            if (!valid) {
                fprintf(stderr, "[ERR] Unknown option or invalid value for %s\n", arg);
                return -1;
            }
            ++i;
        }
    }
    return 0;
}

/* 遍历 /proc 向 android.hardware.media.c2@1.1-service 发送 SIGTERM，由 init 重启加载插件。 */
static bool restart_codec2_service(void)
{
    const char service[] = "android.hardware.media.c2@1.1-service";
    DIR* proc = opendir("/proc");
    if (proc == NULL) {
        perror("[ERR] Open /proc");
        return false;
    }

    const pid_t self = getpid();
    bool signaled = false;
    struct dirent* entry;
    while ((entry = readdir(proc)) != NULL) {
        int pid;
        char* end;
        if (!parse_positive_int(entry->d_name, &end, &pid) || *end != '\0' ||
            pid <= 1 || pid == self) {
            continue;
        }
        char path[64];
        snprintf(path, sizeof(path), "/proc/%d/cmdline", pid);
        FILE* file = fopen(path, "rb");
        if (file == NULL) {
            continue;
        }
        char cmdline[4096];
        const size_t size = fread(cmdline, 1, sizeof(cmdline), file);
        fclose(file);
        if (memchr(cmdline, '\0', size) == NULL) {
            continue;
        }
        const char* basename = strrchr(cmdline, '/');
        if (strcmp(basename == NULL ? cmdline : basename + 1, service) == 0) {
            if (kill((pid_t)pid, SIGTERM) == 0) {
                signaled = true;
            } else if (errno != ESRCH) {
                perror("[ERR] Signal Codec2 service");
            }
        }
    }
    closedir(proc);
    if (!signaled) {
        fprintf(stderr, "[WARN] Could not signal %s\n", service);
    }
    return signaled;
}

/* 将 32 位插件文件拷贝到 OverlayFS upper 目录并赋予 0644 权限。 */
static int copy_plugin(const char* src_path, const char* dst_path)
{
    FILE* src = fopen(src_path, "rb");
    if (src == NULL) {
        return -1;
    }
    FILE* dst = fopen(dst_path, "wb");
    int error = dst == NULL ? errno : 0;
    if (dst != NULL) {
        unsigned char buffer[16384];
        size_t size;
        while ((size = fread(buffer, 1, sizeof(buffer), src)) != 0) {
            if (fwrite(buffer, 1, size, dst) != size) {
                error = errno != 0 ? errno : EIO;
                break;
            }
        }
        if (ferror(src) && error == 0) {
            error = errno != 0 ? errno : EIO;
        }
        if (fclose(dst) != 0 && error == 0) {
            error = errno;
        }
        if (error == 0 && chmod(dst_path, 0644) != 0) {
            error = errno;
        }
    }
    fclose(src);
    errno = error;
    return error == 0 ? 0 : -1;
}

/* 在 /vendor/lib 挂载 OverlayFS 注入 libc2filterplugin.so，同时通过 orig_hw 反向绑定保留原 /vendor/lib/hw 防止 Gralloc4 双实例崩溃。 */
static bool overlay_setup(VendorLibOverlay* ovl, const char* runtime_dir,
                          const char* plugin_path, char* err, size_t err_cap)
{
    ovl->runtime_dir = runtime_dir;
    char upper[256], work[256], plugin[sizeof(upper) + sizeof("/libc2filterplugin.so")];
    const int upper_len = snprintf(upper, sizeof(upper), "%s/ovl_upper", runtime_dir);
    const int work_len = snprintf(work, sizeof(work), "%s/ovl_work", runtime_dir);
    const int orig_hw_len = snprintf(ovl->orig_hw, sizeof(ovl->orig_hw), "%s/orig_hw", runtime_dir);
    if (upper_len < 0 || (size_t)upper_len >= sizeof(upper) ||
        work_len < 0 || (size_t)work_len >= sizeof(work) ||
        orig_hw_len < 0 || (size_t)orig_hw_len >= sizeof(ovl->orig_hw)) {
        snprintf(err, err_cap, "OverlayFS runtime path is too long");
        return false;
    }
    snprintf(plugin, sizeof(plugin), "%s/libc2filterplugin.so", upper);
    char mount_opts[640];
    snprintf(mount_opts, sizeof(mount_opts), "lowerdir=" VENDOR_LIB ",upperdir=%s,workdir=%s",
             upper, work);

    const char* operation = "Create OverlayFS runtime directory";
    if (mkdir(runtime_dir, 0755) == 0) {
        ovl->dir_created = true;
    } else if (errno == EEXIST) {
        struct stat st;
        if (stat(runtime_dir, &st) != 0 || !S_ISDIR(st.st_mode)) {
            goto fail;
        }
        ovl->dir_created = true;
    } else {
        goto fail;
    }
    if (chmod(runtime_dir, 0755) != 0) {
        goto fail;
    }
    operation = "Mount executable tmpfs";
    if (mount("tmpfs", runtime_dir, "tmpfs", MS_NOSUID, "size=64M,mode=0755") != 0) {
        goto fail;
    }
    ovl->tmpfs_mounted = true;
    operation = "Create OverlayFS upper and work directories";
    if (mkdir(upper, 0755) != 0 || mkdir(work, 0755) != 0 ||
        chmod(upper, 0755) != 0 || chmod(work, 0755) != 0) {
        goto fail;
    }
    operation = "Create original vendor hw bind directory";
    if (mkdir(ovl->orig_hw, 0755) != 0 || chmod(ovl->orig_hw, 0755) != 0) {
        goto fail;
    }
    operation = "Copy libc2filterplugin.so";
    if (copy_plugin(plugin_path, plugin) != 0) {
        goto fail;
    }
    operation = "Preserve " VENDOR_LIB "/hw";
    if (mount(VENDOR_LIB "/hw", ovl->orig_hw, NULL, MS_BIND, NULL) != 0) {
        goto fail;
    }
    ovl->orig_hw_bound = true;
    operation = "Mount OverlayFS on " VENDOR_LIB;
    if (mount("overlay", VENDOR_LIB, "overlay", 0, mount_opts) != 0) {
        goto fail;
    }
    ovl->overlay_mounted = true;
    operation = "Restore " VENDOR_LIB "/hw";
    if (mount(ovl->orig_hw, VENDOR_LIB "/hw", NULL, MS_BIND, NULL) != 0) {
        goto fail;
    }
    ovl->vendor_hw_bound = true;
    return true;

fail:
    snprintf(err, err_cap, "%s: %s", operation, strerror(errno));
    return false;
}

/* 按挂载逆序卸载 /vendor/lib/hw、/vendor/lib、orig_hw 和 tmpfs，并清理临时目录。 */
static bool overlay_teardown(VendorLibOverlay* ovl)
{
    if (ovl->vendor_hw_bound && umount2(VENDOR_LIB "/hw", MNT_DETACH) != 0) {
        perror("[ERR] Unmount " VENDOR_LIB "/hw");
        return false;
    }
    ovl->vendor_hw_bound = false;
    if (ovl->overlay_mounted && umount2(VENDOR_LIB, MNT_DETACH) != 0) {
        perror("[ERR] Unmount " VENDOR_LIB);
        return false;
    }
    ovl->overlay_mounted = false;
    if (ovl->orig_hw_bound && umount2(ovl->orig_hw, MNT_DETACH) != 0) {
        perror("[ERR] Unmount original vendor hw bind");
        return false;
    }
    ovl->orig_hw_bound = false;
    if (ovl->tmpfs_mounted && umount2(ovl->runtime_dir, MNT_DETACH) != 0) {
        perror("[ERR] Unmount runtime tmpfs");
        return false;
    }
    ovl->tmpfs_mounted = false;
    if (ovl->dir_created && rmdir(ovl->runtime_dir) != 0 && errno != ENOENT && errno != EBUSY) {
        perror("[ERR] Remove OverlayFS runtime directory");
        return false;
    }
    return true;
}

/* 格式化输出离线 --bench 各阶段耗时及 30->60fps 预算达标判定。 */
static void print_benchmark(const RifeBenchmarkReport* report, bool use_npu)
{
    const double budget_ms = 1000.0 / 30.0;
    printf("RK3568B2 benchmark | %dx%d -> %dx%d | %d pairs\n"
           "  Downscale (one frame) %8.2f ms\n"
           "  RKNPU2                %8.2f ms%s\n"
           "  Warp                  %8.2f ms\n"
           "  FSR Mid               %8.2f ms\n"
           "  FSR Orig              %8.2f ms\n"
           "  Total / pair          %8.2f ms\n"
           "  30 -> 60 fps pair budget %.2f ms: %s\n",
           report->src_w, report->src_h, report->dst_w, report->dst_h, report->iterations,
           report->avg_downscale_ms, report->avg_npu_ms, use_npu ? "" : " (skipped)",
           report->avg_warp_ms, report->avg_fsr_mid_ms, report->avg_fsr_orig_ms,
           report->avg_total_pair_ms, budget_ms,
           report->avg_total_pair_ms <= budget_ms ? "PASS" : "FAIL");
}

/* 常驻主循环：每 2 秒轮询引擎遥测数据并输出 [LIVE] 状态行，直到收到退出信号。 */
static void run_live_loop(RifeEngineService* svc)
{
    const struct timespec tick = {.tv_nsec = 100000000L};
    uint64_t last_total = 0;
    while (!g_stop_requested) {
        for (int i = 0; i < 20 && !g_stop_requested; ++i) {
            nanosleep(&tick, NULL);
        }
        if (g_stop_requested) {
            break;
        }
        RifeEngineTelemetry tel;
        rife_service_get_telemetry(svc, &tel);
        if (tel.total_calls != last_total) {
            last_total = tel.total_calls;
            printf("[LIVE] stream#%" PRIu64 " %ux%u->%ux%u | NPU=%.2fms GPU=%.2fms"
                   " | calls=%" PRIu64 " RIFE=%" PRIu64 " FSR=%" PRIu64
                   " cuts=%" PRIu64 " pass=%" PRIu64 "\n",
                   tel.active_stream, tel.last_src_w, tel.last_src_h, tel.last_dst_w,
                   tel.last_dst_h, tel.ema_npu_ms, tel.ema_gpu_ms, tel.total_calls,
                   tel.rife_frames, tel.fsr_frames, tel.scene_cuts, tel.passthroughs);
            fflush(stdout);
        }
    }
}

/* 程序主入口：负责参数解析、自解压、NPU/GLES 初始化、服务注册、HUD 启动、OverlayFS 注入及安全回收。 */
int main(int argc, char** argv)
{
    Options opt = {
        .hud_enabled = true, .hud_pos = RIFE_HUD_POS_TOP_CENTER,
        .plugin_path = "", .model_path = "", .dump_dir = "/data/local/tmp/rife_bench",
        .src_w = 960, .src_h = 540, .dst_w = 1920, .dst_h = 1080, .iters = 30
    };
    rife_engine_config_init_default(&opt.cfg);
    const int parse_result = parse_options(argc, argv, &opt);
    if (parse_result != 0) {
        usage(parse_result > 0 ? stdout : stderr, argv[0]);
        return parse_result > 0 ? EXIT_SUCCESS : 2;
    }
//按下ctrl+c时，调用request_stop函数，设置g_stop_requested为1
    struct sigaction action = {.sa_handler = request_stop};
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, NULL) != 0 || sigaction(SIGTERM, &action, NULL) != 0) {
        perror("[ERR] Install signal handlers");
        return EXIT_FAILURE;
    }

    int rc = EXIT_FAILURE;
    char err[256];
    RifeExtractedBundle bundle;
    RknnFlowEstimator* npu = NULL;
    MaliGlesProcessor* gles = NULL;
    RifeEngineService* svc = NULL;
    RifeHudOverlay* hud = NULL;
    VendorLibOverlay ovl = {0};

    struct stat extract_info;
    const bool extract_dir_missing = lstat(EXTRACT_DIR, &extract_info) != 0 && errno == ENOENT;
    const int extracted = rife_extract_self_bundle(EXTRACT_DIR, &bundle, err, sizeof(err));
    if (extracted < 0) {
        fprintf(stderr, "[ERR] Extract bundle: %s\n", err);
        if (extract_dir_missing) {
            rmdir(EXTRACT_DIR);
        }
        goto done;
    }
    if (extracted == 1) {
        if (opt.plugin_path[0] == '\0') {
            opt.plugin_path = bundle.plugin_path;
        }
        if (opt.model_path[0] == '\0' && bundle.model_size != 0) {
            opt.model_path = bundle.model_path;
        }
    }
    if (opt.cfg.rife_enabled) {
        if (opt.model_path[0] == '\0') {
            fprintf(stderr, "[WARN] No RKNN model; RIFE inference disabled\n");
            opt.cfg.rife_enabled = 0;
        } else {
            npu = rknn_flow_create(opt.model_path, err, sizeof(err));
            if (npu == NULL) {
                fprintf(stderr, "[ERR] Initialize RKNPU2: %s\n", err);
                goto done;
            }
        }
    }
    const int flow_w = npu ? rknn_flow_input_width(npu) : 256;
    const int flow_h = npu ? rknn_flow_input_height(npu) : 160;
    gles = mali_gles_create(flow_w, flow_h, err, sizeof(err));
    if (gles == NULL) {
        fprintf(stderr, "[ERR] Initialize Mali GLES: %s\n", err);
        goto done;
    }
    if (opt.bench) {
        RifeBenchmarkReport report;
        if (!mali_gles_run_benchmark(gles, npu, opt.src_w, opt.src_h, opt.dst_w, opt.dst_h,
                                     opt.iters, opt.cfg.demo_split != 0, opt.dump_dir, &report,
                                     err, sizeof(err))) {
            fprintf(stderr, "[ERR] Benchmark: %s\n", err);
            goto done;
        }
        print_benchmark(&report, rknn_flow_is_ready(npu));
        rc = EXIT_SUCCESS;
        goto done;
    }

    svc = rife_service_create(npu, gles, &opt.cfg);
    if (svc == NULL) {
        fprintf(stderr, "[ERR] Create RIFE engine service\n");
        goto done;
    }
    if (!rife_service_register(svc, err, sizeof(err))) {
        fprintf(stderr, "[ERR] Register RIFE engine service: %s\n", err);
        goto done;
    }
    if (opt.hud_enabled) {
        char hud_err[256];
        hud = rife_hud_start(svc, opt.hud_pos, hud_err, sizeof(hud_err));
        if (hud != NULL) {
            puts("[OK] Top-most floating HUD enabled");
        } else {
            fprintf(stderr, "[WARN] Floating HUD unavailable: %s\n", hud_err);
        }
    }
    if (!opt.no_inject && !g_stop_requested) {
        if (geteuid() != 0 || opt.plugin_path[0] == '\0') {
            fprintf(stderr, "[ERR] Codec2 injection requires root and a 32-bit plugin\n");
            goto done;
        }
        if (!overlay_setup(&ovl, "/data/local/tmp/rife_ovl", opt.plugin_path, err, sizeof(err))) {
            fprintf(stderr, "[ERR] OverlayFS setup: %s\n", err);
            goto done;
        }
        if (!restart_codec2_service()) {
            goto done;
        }
        puts("[OK] Codec2 restart requested");
    }
    puts("[OK] RIFE engine registered. Press Ctrl+C to stop.");
    fflush(stdout);
    run_live_loop(svc);
    rc = EXIT_SUCCESS;

done:
    if (svc != NULL) {
        rife_service_set_enabled(svc, false);
        rife_hud_stop(hud);
        struct timespec grace = {.tv_nsec = 150000000L};
        while (nanosleep(&grace, &grace) != 0 && errno == EINTR) {
        }
    }
    const bool restart = ovl.overlay_mounted;
    if (!overlay_teardown(&ovl)) {
        rc = EXIT_FAILURE;
    }
    if (restart && !ovl.overlay_mounted && !restart_codec2_service()) {
        rc = EXIT_FAILURE;
    }
    rife_service_destroy(svc);
    mali_gles_destroy(gles);
    rknn_flow_destroy(npu);
    if (extracted == 1) {
        if (unlink(bundle.plugin_path) != 0 && errno != ENOENT) {
            perror("[ERR] Remove extracted plugin");
            rc = EXIT_FAILURE;
        }
        if (unlink(bundle.model_path) != 0 && errno != ENOENT) {
            perror("[ERR] Remove extracted model");
            rc = EXIT_FAILURE;
        }
        if (rmdir(EXTRACT_DIR) != 0 && errno != ENOENT) {
            perror("[ERR] Remove bundle runtime directory");
            rc = EXIT_FAILURE;
        }
    }
    return rc;
}
