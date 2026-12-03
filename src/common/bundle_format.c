#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64

#include "bundle_format.h"

#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

/* 增量计算 IEEE 802.3 CRC32（多项式 0xEDB88320），首次调用传入 crc=0。 */
uint32_t rife_crc32_update(uint32_t crc, const uint8_t* data, size_t len)
{
    crc ^= UINT32_MAX;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (unsigned bit = 0; bit < 8; ++bit) {
            const uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return crc ^ UINT32_MAX;
}

/* 校验负载区间 [offset, offset + size) 是否合法且不越出 Footer 边界（防整型溢出）。 */
static bool payload_fits(uint64_t offset, uint64_t size, uint64_t payload_end)
{
#if SIZE_MAX < UINT64_MAX
    if (size > SIZE_MAX) {
        return false;
    }
#endif
    return offset <= payload_end && size <= payload_end - offset;
}

/* 从可执行文件指定偏移读取负载到堆内存，调用方负责释放 *data。 */
static bool read_payload(FILE* exe, uint64_t offset, uint64_t size, uint8_t** data)
{
    if (size == 0) {
        return true;
    }

    *data = malloc((size_t)size);
    return *data != NULL && fseeko(exe, (off_t)offset, SEEK_SET) == 0 &&
           fread(*data, 1, (size_t)size, exe) == (size_t)size;
}

/* 将负载写入 mkstemp 临时文件并设置权限，写失败时自动 unlink 清理。 */
static bool stage_payload(char* temp_path, const uint8_t* data, size_t size, mode_t mode)
{
    int fd = mkstemp(temp_path);
    if (fd < 0) {
        return false;
    }

    FILE* file = fdopen(fd, "wb");
    if (file == NULL) {
        close(fd);
        unlink(temp_path);
        return false;
    }

    bool written = size == 0 || fwrite(data, 1, size, file) == size;
    if (fclose(file) != 0) {
        written = false;
    }
    if (!written || chmod(temp_path, mode) != 0) {
        unlink(temp_path);
        return false;
    }
    return true;
}

/* 持目录排他锁原子替换模型与插件文件；若插件替换失败则自动回滚旧模型。 */
static const char* install_payloads(const char* runtime_dir, const RifeExtractedBundle* bundle,
                                    const char* plugin_temp, const char* model_temp)
{
    int dir_fd = open(runtime_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd < 0) {
        return "Could not open the bundle runtime directory";
    }
    int lock_result;
    do {
        lock_result = flock(dir_fd, LOCK_EX);
    } while (lock_result != 0 && errno == EINTR);
    if (lock_result != 0) {
        close(dir_fd);
        return "Could not lock the bundle runtime directory";
    }

    char backup[sizeof(bundle->model_path) + sizeof(".XXXXXX.previous")];
    snprintf(backup, sizeof(backup), "%s.previous", model_temp);
    const bool saved = link(bundle->model_path, backup) == 0;
    bool keep_backup = false;
    const char* error = NULL;
    if (!saved && errno != ENOENT) {
        error = "Could not preserve the previous bundled model";
    } else if (rename(model_temp, bundle->model_path) != 0) {
        error = "Could not install the bundled model";
    } else if (rename(plugin_temp, bundle->plugin_path) != 0) {
        error = "Could not install the bundled plugin";
        const int rollback = saved ? rename(backup, bundle->model_path)
                                   : unlink(bundle->model_path);
        if (rollback != 0) {
            error = "Could not install the bundled plugin or roll back the model";
            keep_backup = true;
        }
    }
    if (saved && !keep_backup) {
        unlink(backup);
    }
    close(dir_fd);
    return error;
}

/* 解析 /proc/self/exe 尾部 RIFEBNDL 打包信息，校验 CRC32 后自解压插件和 RKNN 模型到 runtime_dir；返回 1 已解压、0 独立二进制、-1 错误。 */
int rife_extract_self_bundle(const char* runtime_dir, RifeExtractedBundle* out,
                             char* err_buf, size_t err_cap)
{
    if (err_buf != NULL && err_cap > 0) {
        err_buf[0] = '\0';
    }
    if (out != NULL) {
        *out = (RifeExtractedBundle){0};
    }

    int result = -1;
    const char* error = NULL;
    uint8_t* plugin = NULL;
    uint8_t* model = NULL;
    bool plugin_staged = false;
    bool model_staged = false;
    RifeExtractedBundle bundle = {0};
    char plugin_temp[sizeof(bundle.plugin_path) + sizeof(".XXXXXX")];
    char model_temp[sizeof(bundle.model_path) + sizeof(".XXXXXX")];
    //打开当前进程正在运行的可执行文件
    FILE* exe = fopen("/proc/self/exe", "rb");
    if (exe == NULL) {
        error = "Could not open /proc/self/exe";
        goto done;
    }

    if (fseeko(exe, 0, SEEK_END) != 0) {
        error = "Could not seek to the end of /proc/self/exe";
        goto done;
    }
    const off_t total_size = ftello(exe);
    if (total_size < 0) {
        error = "Could not determine the size of /proc/self/exe";
        goto done;
    }

    RifeBundleFooter footer;
    if (total_size < (off_t)sizeof(footer)) {
        result = 0;
        goto done;
    }
    const off_t footer_offset = total_size - (off_t)sizeof(footer);
    /* Both Android targets use the same little-endian layout as the packer. */
    if (fseeko(exe, footer_offset, SEEK_SET) != 0 ||
        fread(&footer, sizeof(footer), 1, exe) != 1) {
        error = "Could not read the bundle footer";
        goto done;
    }
    if (memcmp(footer.magic, RIFE_BUNDLE_MAGIC, sizeof(footer.magic)) != 0) {
        result = 0;
        goto done;
    }
    if (footer.version != RIFE_BUNDLE_VERSION) {
        error = "Unsupported bundle version";
        goto done;
    }
    if (!payload_fits(footer.plugin_offset, footer.plugin_size, (uint64_t)footer_offset) ||
        !payload_fits(footer.model_offset, footer.model_size, (uint64_t)footer_offset)) {
        error = "Bundle payload is out of bounds";
        goto done;
    }
    if (out == NULL || runtime_dir == NULL || runtime_dir[0] == '\0') {
        error = "A runtime directory and bundle output are required";
        goto done;
    }

    const int plugin_len = snprintf(bundle.plugin_path, sizeof(bundle.plugin_path),
                                    "%s/libc2filterplugin.so", runtime_dir);
    const int model_len = snprintf(bundle.model_path, sizeof(bundle.model_path),
                                   "%s/rife_flow.rknn", runtime_dir);
    if (plugin_len < 0 || (size_t)plugin_len >= sizeof(bundle.plugin_path) ||
        model_len < 0 || (size_t)model_len >= sizeof(bundle.model_path)) {
        error = "Bundle output path is too long";
        goto done;
    }

    if (!read_payload(exe, footer.plugin_offset, footer.plugin_size, &plugin)) {
        error = "Could not load the bundled plugin";
        goto done;
    }
    if (!read_payload(exe, footer.model_offset, footer.model_size, &model)) {
        error = "Could not load the bundled model";
        goto done;
    }
    uint32_t crc = rife_crc32_update(0, plugin, (size_t)footer.plugin_size);
    crc = rife_crc32_update(crc, model, (size_t)footer.model_size);
    if (crc != footer.payload_crc32) {
        error = "Bundle payload CRC32 mismatch";
        goto done;
    }

    if (mkdir(runtime_dir, 0755) != 0) {
        struct stat info;
        if (errno != EEXIST || stat(runtime_dir, &info) != 0 || !S_ISDIR(info.st_mode)) {
            error = "Could not create the bundle runtime directory";
            goto done;
        }
    }

    /* Stage both complete payloads before replacing either final file. */
    snprintf(plugin_temp, sizeof(plugin_temp), "%s.XXXXXX", bundle.plugin_path);
    snprintf(model_temp, sizeof(model_temp), "%s.XXXXXX", bundle.model_path);
    plugin_staged = stage_payload(plugin_temp, plugin, (size_t)footer.plugin_size, 0755);
    if (!plugin_staged) {
        error = "Could not write the bundled plugin";
        goto done;
    }
    model_staged = stage_payload(model_temp, model, (size_t)footer.model_size, 0644);
    if (!model_staged) {
        error = "Could not write the bundled model";
        goto done;
    }
    error = install_payloads(runtime_dir, &bundle, plugin_temp, model_temp);
    if (error != NULL) {
        goto done;
    }
    plugin_staged = false;
    model_staged = false;

    bundle.plugin_size = footer.plugin_size;
    bundle.model_size = footer.model_size;
    bundle.crc32 = crc;
    *out = bundle;
    result = 1;

done:
    if (plugin_staged) {
        unlink(plugin_temp);
    }
    if (model_staged) {
        unlink(model_temp);
    }
    if (exe != NULL) {
        fclose(exe);
    }
    free(model);
    free(plugin);
    if (error != NULL && err_buf != NULL && err_cap > 0) {
        snprintf(err_buf, err_cap, "%s", error);
    }
    return result;
}
