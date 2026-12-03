#ifndef RIFE_BUNDLE_FORMAT_H
#define RIFE_BUNDLE_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RIFE_BUNDLE_MAGIC "RIFEBNDL"
#define RIFE_BUNDLE_VERSION 1u

//用于检验加载的模型以及libc2filterplugin.so是否有误
typedef struct __attribute__((packed)) RifeBundleFooter {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    uint64_t plugin_offset;
    uint64_t plugin_size;
    uint64_t model_offset;
    uint64_t model_size;
    uint32_t payload_crc32;
    uint32_t reserved;
} RifeBundleFooter;

#if !defined(__cplusplus)
_Static_assert(sizeof(RifeBundleFooter) == 56, "RifeBundleFooter must be 56 bytes");
#else
static_assert(sizeof(RifeBundleFooter) == 56, "RifeBundleFooter must be 56 bytes");
#endif

//解包后的bundle信息结构体
typedef struct RifeExtractedBundle {
    char plugin_path[256];//解包后的codec2插件路径，为/data/local/tmp/rife_extract/libc2filterplugin.so
    char model_path[256];//解包后的RKNN模型路径，为/data/local/tmp/rife_extract/rknn_model.rknn
    uint64_t plugin_size;//插件.so文件的字节数
    uint64_t model_size;//RKNN模型文件的字节数
    uint32_t crc32;//解包后的插件和模型文件的CRC32校验值
} RifeExtractedBundle;

/* Start with crc == 0, then pass each returned CRC to the next call. */
uint32_t rife_crc32_update(uint32_t crc, const uint8_t* data, size_t len);

/* Returns 1 after extraction, 0 for a standalone executable, or -1 on error. */
int rife_extract_self_bundle(const char* runtime_dir, RifeExtractedBundle* out,
                             char* err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif
