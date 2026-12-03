#define LOG_TAG "RifeFilterPlugin"

#include <codec2/hidl/plugin/FilterPlugin.h>
#include <C2AllocatorGralloc.h>
#include <C2Buffer.h>
#include <C2Config.h>
#include <C2PlatformSupport.h>
#include <util/C2InterfaceHelper.h>
#include <android/log.h>
#include <cutils/native_handle.h>
#include <hardware/gralloc.h>
#include <system/graphics.h>

#include "common/rife_ipc.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstring>
#include <list>
#include <mutex>
#include <thread>
#include <utility>
#include <unistd.h>

namespace android {
namespace {

using namespace std::chrono_literals;

constexpr char kName[] = "c2.rife.memc.fsr";
constexpr char kMediaType[] = "video/raw";
constexpr uint32_t kOutputUsage =
        GRALLOC_USAGE_HW_RENDER | GRALLOC_USAGE_HW_TEXTURE | GRALLOC_USAGE_HW_COMPOSER;
const FilterPlugin_V1::Descriptor kDescriptor = {
    {},
    {C2StreamPictureSizeInfo::output::PARAM_TYPE, C2StreamCropRectInfo::output::PARAM_TYPE},
};

class FilterInterface final : public C2ComponentInterface {
public:
    // 构造过滤器组件接口并初始化 Codec2 参数反射器辅助对象。
    FilterInterface(c2_node_id_t id, const std::shared_ptr<C2ReflectorHelper>& reflector)
        : mId(id), mHelper(reflector) {}

    // 返回过滤器组件名称（c2.rife.memc.fsr）。
    C2String getName() const override { return kName; }
    // 返回当前过滤器实例分配的 Codec2 节点 ID。
    c2_node_id_t getId() const override { return mId; }

    // 查询当前过滤器接口参数值（支持栈上参数与堆上索引查询）。
    c2_status_t query_vb(const std::vector<C2Param*>& stack,
                         const std::vector<C2Param::Index>& indices, c2_blocking_t block,
                         std::vector<std::unique_ptr<C2Param>>* const heap) const override {
        return mHelper.query(stack, indices, block, heap);
    }

    // 配置过滤器参数；当收到输入尺寸或裁剪矩形时自动同步复制到输出端几何参数。
    c2_status_t config_vb(const std::vector<C2Param*>& params, c2_blocking_t block,
                          std::vector<std::unique_ptr<C2SettingResult>>* const failures) override {
        std::vector<C2Param*> updates(params);
        std::vector<std::unique_ptr<C2Param>> geometry;
        for (const C2Param* param : params) {
            if (C2StreamPictureSizeInfo::input::From(param) ||
                C2StreamCropRectInfo::input::From(param)) {
                // FilterWrapper supplies decoder geometry before the first frame.
                geometry.push_back(C2Param::CopyAsStream(*param, true, param->stream()));
                updates.push_back(geometry.back().get());
            }
        }
        return mHelper.config(updates, block, failures);
    }

    // 返回过滤器接口支持的所有 Codec2 参数描述符列表。
    c2_status_t querySupportedParams_nb(
            std::vector<std::shared_ptr<C2ParamDescriptor>>* const params) const override {
        return mHelper.querySupportedParams(params);
    }
    // 查询指定参数字段所支持的取值范围。
    c2_status_t querySupportedValues_vb(std::vector<C2FieldSupportedValuesQuery>& fields,
                                        c2_blocking_t block) const override {
        return mHelper.querySupportedValues(fields, block);
    }
    // 隧道模式未实现，返回 C2_OMITTED。
    c2_status_t createTunnel_sm(c2_node_id_t) override { return C2_OMITTED; }
    // 隧道模式释放未实现，返回 C2_OMITTED。
    c2_status_t releaseTunnel_sm(c2_node_id_t) override { return C2_OMITTED; }

    // 读取当前配置的输出图形块池 ID，未配置时默认回退到 BASIC_GRAPHIC。
    C2BlockPool::local_id_t getPoolId() {
        auto lock = mHelper.lock();
        return mHelper.poolIds->flexCount() ? mHelper.poolIds->m.values[0]
                                            : C2BlockPool::BASIC_GRAPHIC;
    }

    // 更新过滤器接口记录的输出画面尺寸与裁剪矩形，以便框架查询最新几何信息。
    void setOutputGeometry(C2StreamPictureSizeInfo::output* size,
                           C2StreamCropRectInfo::output* crop) {
        std::vector<std::unique_ptr<C2SettingResult>> failures;
        mHelper.config({size, crop}, C2_MAY_BLOCK, &failures);
    }

private:
    struct Helper final : C2InterfaceHelper {
        // 注册过滤器全部 Codec2 静态与可配置参数（媒体类型、延迟、块池及输入输出几何）。
        explicit Helper(const std::shared_ptr<C2ReflectorHelper>& reflector)
            : C2InterfaceHelper(reflector) {
            setDerivedInstance(this);
            addParameter(DefineParam(features, C2_PARAMKEY_API_FEATURES)
                    .withConstValue(new C2ApiFeaturesSetting(C2Config::api_feature_t(
                            API_REFLECTION | API_VALUES | API_CURRENT_VALUES |
                            API_DEPENDENCY | API_SAME_INPUT_BUFFER))).build());
            name = C2ComponentNameSetting::AllocShared(sizeof(kName));
            std::memcpy(name->m.value, kName, sizeof(kName));
            addParameter(DefineParam(name, C2_PARAMKEY_COMPONENT_NAME).withConstValue(name).build());
            addParameter(DefineParam(kind, C2_PARAMKEY_COMPONENT_KIND)
                    .withConstValue(new C2ComponentKindSetting(C2Component::KIND_OTHER)).build());
            addParameter(DefineParam(domain, C2_PARAMKEY_COMPONENT_DOMAIN)
                    .withConstValue(new C2ComponentDomainSetting(C2Component::DOMAIN_VIDEO)).build());
            inMedia = C2PortMediaTypeSetting::input::AllocShared(sizeof(kMediaType));
            outMedia = C2PortMediaTypeSetting::output::AllocShared(sizeof(kMediaType));
            std::memcpy(inMedia->m.value, kMediaType, sizeof(kMediaType));
            std::memcpy(outMedia->m.value, kMediaType, sizeof(kMediaType));
            addParameter(DefineParam(inMedia, C2_PARAMKEY_INPUT_MEDIA_TYPE)
                    .withConstValue(inMedia).build());
            addParameter(DefineParam(outMedia, C2_PARAMKEY_OUTPUT_MEDIA_TYPE)
                    .withConstValue(outMedia).build());
            addParameter(DefineParam(inType, C2_PARAMKEY_INPUT_STREAM_BUFFER_TYPE)
                    .withConstValue(new C2StreamBufferTypeSetting::input(0u, C2BufferData::GRAPHIC))
                    .build());
            addParameter(DefineParam(outType, C2_PARAMKEY_OUTPUT_STREAM_BUFFER_TYPE)
                    .withConstValue(new C2StreamBufferTypeSetting::output(0u, C2BufferData::GRAPHIC))
                    .build());
            addParameter(DefineParam(inStreams, C2_PARAMKEY_INPUT_STREAM_COUNT)
                    .withConstValue(new C2PortStreamCountTuning::input(1u)).build());
            addParameter(DefineParam(outStreams, C2_PARAMKEY_OUTPUT_STREAM_COUNT)
                    .withConstValue(new C2PortStreamCountTuning::output(1u)).build());
            addParameter(DefineParam(inDelay, C2_PARAMKEY_INPUT_DELAY)
                    .withConstValue(new C2PortActualDelayTuning::input(1u)).build());
            addParameter(DefineParam(outDelay, C2_PARAMKEY_OUTPUT_DELAY)
                    .withConstValue(new C2PortActualDelayTuning::output(4u)).build());
            addParameter(DefineParam(pipelineDelay, C2_PARAMKEY_PIPELINE_DELAY)
                    .withConstValue(new C2ActualPipelineDelayTuning(1u)).build());

            C2BlockPool::local_id_t defaultPool[] = {C2BlockPool::BASIC_GRAPHIC};
            addParameter(DefineParam(poolIds, C2_PARAMKEY_OUTPUT_BLOCK_POOLS)
                    .withDefault(C2PortBlockPoolsTuning::output::AllocShared(defaultPool))
                    .withFields({C2F(poolIds, m.values[0]).any(), C2F(poolIds, m.values).inRange(0, 1)})
                    .withSetter(Accept<C2PortBlockPoolsTuning::output>).build());

            addParameter(DefineParam(inSize, C2_PARAMKEY_PICTURE_SIZE)
                    .withDefault(new C2StreamPictureSizeInfo::input(0u, 0u, 0u))
                    .withFields({C2F(inSize, width).any(), C2F(inSize, height).any()})
                    .withSetter(Accept<C2StreamPictureSizeInfo::input>).build());
            addParameter(DefineParam(outSize, C2_PARAMKEY_PICTURE_SIZE)
                    .withDefault(new C2StreamPictureSizeInfo::output(0u, 0u, 0u))
                    .withFields({C2F(outSize, width).any(), C2F(outSize, height).any()})
                    .withSetter(Accept<C2StreamPictureSizeInfo::output>).build());
            addParameter(DefineParam(inCrop, C2_PARAMKEY_CROP_RECT)
                    .withDefault(new C2StreamCropRectInfo::input(0u, C2Rect(0, 0)))
                    .withFields({C2F(inCrop, width).any(), C2F(inCrop, height).any(),
                                 C2F(inCrop, left).any(), C2F(inCrop, top).any()})
                    .withSetter(Accept<C2StreamCropRectInfo::input>).build());
            addParameter(DefineParam(outCrop, C2_PARAMKEY_CROP_RECT)
                    .withDefault(new C2StreamCropRectInfo::output(0u, C2Rect(0, 0)))
                    .withFields({C2F(outCrop, width).any(), C2F(outCrop, height).any(),
                                 C2F(outCrop, left).any(), C2F(outCrop, top).any()})
                    .withSetter(Accept<C2StreamCropRectInfo::output>).build());
        }

        // 通用参数校验回调，无条件接受框架下发的参数配置。
        template<class T>
        static C2R Accept(bool, C2P<T>&) { return C2R::Ok(); }

        std::shared_ptr<C2ApiFeaturesSetting> features;
        std::shared_ptr<C2ComponentNameSetting> name;
        std::shared_ptr<C2ComponentKindSetting> kind;
        std::shared_ptr<C2ComponentDomainSetting> domain;
        std::shared_ptr<C2PortMediaTypeSetting::input> inMedia;
        std::shared_ptr<C2PortMediaTypeSetting::output> outMedia;
        std::shared_ptr<C2StreamBufferTypeSetting::input> inType;
        std::shared_ptr<C2StreamBufferTypeSetting::output> outType;
        std::shared_ptr<C2PortStreamCountTuning::input> inStreams;
        std::shared_ptr<C2PortStreamCountTuning::output> outStreams;
        std::shared_ptr<C2PortActualDelayTuning::input> inDelay;
        std::shared_ptr<C2PortActualDelayTuning::output> outDelay;
        std::shared_ptr<C2ActualPipelineDelayTuning> pipelineDelay;
        std::shared_ptr<C2PortBlockPoolsTuning::output> poolIds;
        std::shared_ptr<C2StreamPictureSizeInfo::input> inSize;
        std::shared_ptr<C2StreamPictureSizeInfo::output> outSize;
        std::shared_ptr<C2StreamCropRectInfo::input> inCrop;
        std::shared_ptr<C2StreamCropRectInfo::output> outCrop;
    };

    const c2_node_id_t mId;
    Helper mHelper;
};

class ScopedUnwrappedHandle {
public:
    // 解包 Codec2 Gralloc 句柄并提取底层 native_handle 与宽/高/格式/stride/usage 元数据。
    explicit ScopedUnwrappedHandle(const C2Handle* c2Handle)
        : mHandle(c2Handle ? UnwrapNativeCodec2GrallocHandle(c2Handle) : nullptr) {
        if (mHandle) {
            uint32_t generation, slot;
            uint64_t bqId;
            _UnwrapNativeCodec2GrallocMetadata(c2Handle, &meta.width, &meta.height, &meta.format,
                                               &meta.usage, &meta.stride, &generation, &bqId, &slot);
        }
    }
    // RAII 析构：释放解包后的 native_handle_t 内存（不关闭底层由 C2Buffer 持有的 fd）。
    ~ScopedUnwrappedHandle() {
        if (mHandle) {
            native_handle_delete(mHandle);
        }
    }
    ScopedUnwrappedHandle(const ScopedUnwrappedHandle&) = delete;
    ScopedUnwrappedHandle& operator=(const ScopedUnwrappedHandle&) = delete;
    // 返回解包得到的只读 native_handle_t 指针，无效时为 nullptr。
    const native_handle_t* get() const { return mHandle; }

    RifeBufferMeta meta{};
private:
    native_handle_t* const mHandle;
};

struct FrameGeometry {
    uint32_t width = 0;
    uint32_t height = 0;
    C2Rect crop{0, 0};

    // 比较两帧的缓冲区宽高及裁剪矩形是否完全一致。
    bool operator==(const FrameGeometry& other) const {
        return width == other.width && height == other.height &&
               crop.width == other.crop.width && crop.height == other.crop.height &&
               crop.left == other.crop.left && crop.top == other.crop.top;
    }
};

// 清理输出帧中过期的几何参数更新，并在分辨率或裁剪变化时向接口与下游同步新尺寸。
static void updateOutputGeometry(C2FrameData& output, FilterInterface& intf,
                                 const FrameGeometry& geometry, FrameGeometry& lastGeometry) {
    auto& params = output.configUpdate;
    if (!geometry.width || !geometry.height) {
        return;
    }
    const auto stale = std::remove_if(params.begin(), params.end(),
            [](const std::unique_ptr<C2Param>& param) {
                return C2StreamPictureSizeInfo::output::From(param.get()) ||
                       C2StreamCropRectInfo::output::From(param.get());
            });
    const bool hadGeometryUpdate = stale != params.end();
    params.erase(stale, params.end());
    if (!(geometry == lastGeometry) || hadGeometryUpdate) {
        auto size = std::make_unique<C2StreamPictureSizeInfo::output>(
                0u, geometry.width, geometry.height);
        auto crop = std::make_unique<C2StreamCropRectInfo::output>(0u, geometry.crop);
        intf.setOutputGeometry(size.get(), crop.get());
        params.push_back(std::move(size));
        params.push_back(std::move(crop));
        lastGeometry = geometry;
    }
}

// 安全提取 C2Buffer 中的图形块数组，空指针时返回空向量。
static std::vector<C2ConstGraphicBlock> graphicBlocks(const std::shared_ptr<C2Buffer>& buffer) {
    return buffer ? buffer->data().graphicBlocks() : std::vector<C2ConstGraphicBlock>{};
}

// 按输出与源缓冲区的宽高比例等比映射有效可视裁剪矩形（C2Rect）。
static C2Rect scaleCrop(const C2Rect& crop, uint32_t srcW, uint32_t srcH,
                       uint32_t outW, uint32_t outH) {
    // Map the visible rectangle into the scaled backing allocation.
    const uint32_t left = uint64_t(crop.left) * outW / srcW;
    const uint32_t top = uint64_t(crop.top) * outH / srcH;
    const uint32_t right = (uint64_t(crop.left) + crop.width) * outW / srcW;
    const uint32_t bottom = (uint64_t(crop.top) + crop.height) * outH / srcH;
    return C2Rect(right - left, bottom - top).at(left, top);
}

struct FilteredPair {
    std::shared_ptr<C2Buffer> mid;
    std::shared_ptr<C2Buffer> orig;
    FrameGeometry geometry;
};

// 诊断日志节流辅助函数：前 first 次必打，之后每 60 次输出一次。
static bool shouldLog(uint64_t count, uint64_t first) {
    return count <= first || count % 60 == 0;
}

// 从图形块池申请指定尺寸的 RGBA8888 块；遇 C2_BLOCKING 时带短休眠重试，支持被 flush/stop 中断。
template <typename ShouldStop>
static c2_status_t fetchGraphicBlockWithRetry(C2BlockPool& pool, uint32_t width, uint32_t height,
                                              unsigned maxAttempts, const ShouldStop& shouldStop,
                                              std::shared_ptr<C2GraphicBlock>* block) {
    const auto usage = C2AndroidMemoryUsage::FromGrallocUsage(kOutputUsage);
    c2_status_t rc = C2_BAD_STATE;
    for (unsigned attempt = 0; attempt < maxAttempts && !shouldStop(); ++attempt) {
        rc = pool.fetchGraphicBlock(width, height, HAL_PIXEL_FORMAT_RGBA_8888, usage, block);
        if (rc != C2_BLOCKING || attempt + 1 == maxAttempts || shouldStop()) {
            break;
        }
        std::this_thread::sleep_for(2ms);
    }
    return rc;
}

// 处理单对视频帧：等待输入 fence、获取/缓存图形块池、申请输出块并经 Binder 调用引擎完成插帧与超分。
template <typename ShouldStop>
static FilteredPair processPair(RifeIpcClient& cli, uint64_t streamId, C2BlockPool::local_id_t poolId,
                                const std::weak_ptr<C2Component>& self,
                                C2BlockPool::local_id_t& cachedPoolId,
                                std::shared_ptr<C2BlockPool>& cachedPool,
                                const RifeEngineConfig& cfg, const ScopedUnwrappedHandle& curr,
                                const C2ConstGraphicBlock& currBlock, const C2Handle* prevHandle,
                                bool wantRife, bool historyCurrent, const ShouldStop& shouldStop,
                                bool& ipcOk) {
    const bool wantFsr = cfg.fsr_enabled != 0;
    const bool wantOrigOut = cfg.fsr_enabled || cfg.rife_enabled;
    if (!wantOrigOut) {
        static thread_local uint64_t skipped = 0;
        if (shouldLog(++skipped, 10)) {
            __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                "streamId=%" PRIu64 " processPair skipped: RIFE and FSR disabled",
                                streamId);
        }
        return {};
    }

    C2Rect srcCrop = currBlock.crop();
    const C2Rect srcBounds(curr.meta.width, curr.meta.height);
    if (!srcCrop || srcCrop.width == 0 || srcCrop.height == 0) {
        srcCrop = srcBounds;
    } else if (!srcBounds.contains(srcCrop)) {
        const uint32_t left = std::min(srcCrop.left, srcBounds.width);
        const uint32_t top = std::min(srcCrop.top, srcBounds.height);
        const uint32_t width = std::min(srcCrop.width, srcBounds.width - left);
        const uint32_t height = std::min(srcCrop.height, srcBounds.height - top);
        if (width == 0 || height == 0) {
            static thread_local uint64_t failures = 0;
            if (shouldLog(++failures, 10)) {
                __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                    "streamId=%" PRIu64 " srcCrop has no intersection:"
                                    " crop=%" PRIu32 "x%" PRIu32 "+%" PRIu32 "+%" PRIu32
                                    " bounds=%" PRIu32 "x%" PRIu32,
                                    streamId, srcCrop.width, srcCrop.height, srcCrop.left,
                                    srcCrop.top, srcBounds.width, srcBounds.height);
            }
            return {};
        }
        srcCrop = C2Rect(width, height).at(left, top);
    }

    const c2_status_t fenceRc = currBlock.fence().wait(5'000'000);
    if (fenceRc != C2_OK) {
        static thread_local uint64_t failures = 0;
        if (shouldLog(++failures, 10)) {
            __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                "streamId=%" PRIu64 " curr fence.wait rc=%d",
                                streamId, static_cast<int>(fenceRc));
        }
        return {};
    }
    const ScopedUnwrappedHandle prev(prevHandle);
    if (wantRife && !prev.get()) {
        static thread_local uint64_t failures = 0;
        if (shouldLog(++failures, 10)) {
            __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                "streamId=%" PRIu64 " prev unwrap returned null", streamId);
        }
        return {};
    }
    uint32_t outW, outH;
    rife_engine_config_compute_output_size(&cfg, curr.meta.width, curr.meta.height,
                                            &outW, &outH, nullptr);

    auto component = self.lock();
    if (!component) {
        static thread_local uint64_t skipped = 0;
        if (shouldLog(++skipped, 10)) {
            __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                "streamId=%" PRIu64 " component expired before pool lookup",
                                streamId);
        }
        return {};
    }
    if (!cachedPool || cachedPoolId != poolId) {
        cachedPool.reset();
        std::shared_ptr<C2BlockPool> pool;
        c2_status_t poolRc = GetCodec2BlockPool(poolId, component, &pool);
        const bool fallback = (poolRc != C2_OK || !pool) && poolId != C2BlockPool::BASIC_GRAPHIC;
        if (fallback) {
            static thread_local uint64_t failures = 0;
            if (shouldLog(++failures, 10)) {
                __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                    "streamId=%" PRIu64 " GetCodec2BlockPool poolId=%" PRIu64
                                    " rc=%d falling back to BASIC_GRAPHIC",
                                    streamId, static_cast<uint64_t>(poolId), static_cast<int>(poolRc));
            }
            pool.reset();
            poolRc = GetCodec2BlockPool(C2BlockPool::BASIC_GRAPHIC, component, &pool);
        }
        if (poolRc != C2_OK || !pool) {
            static thread_local uint64_t failures = 0;
            if (shouldLog(++failures, 10)) {
                __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                    "streamId=%" PRIu64 " GetCodec2BlockPool poolId=%" PRIu64
                                    " failed rc=%d hasPool=%d fallback=%d",
                                    streamId, static_cast<uint64_t>(poolId), static_cast<int>(poolRc),
                                    pool != nullptr, fallback);
            }
            return {};
        }
        cachedPoolId = poolId;
        cachedPool = std::move(pool);
        __android_log_print(ANDROID_LOG_INFO, LOG_TAG,
                            "streamId=%" PRIu64 " block pool requestedId=%" PRIu64
                            " actualId=%" PRIu64 " fallback=%d",
                            streamId, static_cast<uint64_t>(poolId),
                            static_cast<uint64_t>(cachedPool->getLocalId()), fallback);
    }

    std::shared_ptr<C2GraphicBlock> origBlock, midBlock;
    const c2_status_t origRc = fetchGraphicBlockWithRetry(*cachedPool, outW, outH, 25, shouldStop,
                                                         &origBlock);
    if (origRc != C2_OK || !origBlock) {
        static thread_local uint64_t failures = 0;
        if (shouldLog(++failures, 10)) {
            __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                "streamId=%" PRIu64 " fetchGraphicBlock orig poolId=%" PRIu64
                                " out=%" PRIu32 "x%" PRIu32 " rc=%d hasBlock=%d",
                                streamId, static_cast<uint64_t>(poolId), outW, outH,
                                static_cast<int>(origRc), origBlock != nullptr);
        }
        return {};
    }
    if (wantRife) {
        const c2_status_t midRc = fetchGraphicBlockWithRetry(*cachedPool, outW, outH, 5, shouldStop,
                                                            &midBlock);
        if (midRc != C2_OK || !midBlock) {
            static thread_local uint64_t failures = 0;
            if (shouldLog(++failures, 10)) {
                __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                    "streamId=%" PRIu64 " fetchGraphicBlock mid poolId=%" PRIu64
                                    " out=%" PRIu32 "x%" PRIu32 " rc=%d hasBlock=%d"
                                    " wantRife=0",
                                    streamId, static_cast<uint64_t>(poolId), outW, outH,
                                    static_cast<int>(midRc), midBlock != nullptr);
            }
            midBlock.reset();
            wantRife = false;
        }
    }
    if (shouldStop()) {
        static thread_local uint64_t skipped = 0;
        if (shouldLog(++skipped, 10)) {
            __android_log_print(ANDROID_LOG_INFO, LOG_TAG,
                                "streamId=%" PRIu64 " processPair canceled by flush or stop",
                                streamId);
        }
        return {};
    }
    const ScopedUnwrappedHandle orig(origBlock->handle());
    static thread_local uint64_t origAllocations = 0;
    if (orig.get() && shouldLog(++origAllocations, 3)) {
        __android_log_print(ANDROID_LOG_INFO, LOG_TAG,
                            "streamId=%" PRIu64 " orig.meta=%" PRIu32 "x%" PRIu32
                            " format=0x%" PRIx32 " stride=%" PRIu32 " usage=0x%" PRIx64,
                            streamId, orig.meta.width, orig.meta.height, orig.meta.format,
                            orig.meta.stride, orig.meta.usage);
    }
    const ScopedUnwrappedHandle mid(midBlock ? midBlock->handle() : nullptr);
    if (!orig.get() || (wantRife && !mid.get())) {
        static thread_local uint64_t origFailures = 0;
        static thread_local uint64_t midFailures = 0;
        auto& failures = orig.get() ? midFailures : origFailures;
        if (shouldLog(++failures, 10)) {
            __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                "streamId=%" PRIu64 " output unwrap failed poolId=%" PRIu64
                                " origOk=%d midOk=%d wantRife=%d",
                                streamId, static_cast<uint64_t>(poolId), orig.get() != nullptr,
                                mid.get() != nullptr, wantRife);
        }
        return {};
    }

    uint32_t flags = RIFE_FLAG_WANT_ORIG_OUT;
    if (prev.get()) {
        flags |= RIFE_FLAG_HAS_PREV_FRAME;
    }
    if (wantRife) {
        flags |= RIFE_FLAG_WANT_RIFE;
    }
    if (wantFsr) {
        flags |= RIFE_FLAG_WANT_FSR;
    }
    // After a skipped transaction, reseed the engine's RGB ring with the actual previous frame.
    if (wantRife && !historyCurrent) {
        rife_ipc_client_reset_stream(&cli, streamId);
    }
    RifeProcessResult result{};
    ipcOk = rife_ipc_client_process_pair(&cli, streamId, flags, prev.get(), &prev.meta,
                                        curr.get(), &curr.meta, mid.get(), &mid.meta,
                                        orig.get(), &orig.meta, &result);
    if (!ipcOk || result.status != 0) {
        static thread_local uint64_t failures = 0;
        if (shouldLog(++failures, 10)) {
            __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                "streamId=%" PRIu64 " rife_ipc_client_process_pair"
                                " ipcOk=%d status=%" PRId32 " flags=0x%" PRIx32,
                                streamId, ipcOk, result.status, flags);
        }
        return {};
    }

    const C2Rect crop = scaleCrop(srcCrop, curr.meta.width, curr.meta.height, outW, outH);
    FilteredPair pair;
    pair.orig = C2Buffer::CreateGraphicBuffer(origBlock->share(crop, C2Fence()));
    if (!pair.orig) {
        static thread_local uint64_t failures = 0;
        if (shouldLog(++failures, 10)) {
            __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                "streamId=%" PRIu64 " CreateGraphicBuffer orig returned null",
                                streamId);
        }
        return {};
    }
    pair.geometry = {outW, outH, crop};
    if (result.did_rife && midBlock) {
        pair.mid = C2Buffer::CreateGraphicBuffer(midBlock->share(crop, C2Fence()));
    }
    static thread_local uint64_t successes = 0;
    if (shouldLog(++successes, 5)) {
        __android_log_print(ANDROID_LOG_INFO, LOG_TAG,
                            "streamId=%" PRIu64 " processed=%" PRIu64 " out=%" PRIu32 "x%" PRIu32
                            " did_rife=%" PRIu32 " did_fsr=%" PRIu32 " scene_cut=%" PRIu32
                            " npu_ms=%.2f gpu_ms=%.2f",
                            streamId, successes, outW, outH, result.did_rife, result.did_fsr,
                            result.scene_cut, result.npu_ms, result.gpu_ms);
    }
    return pair;
}

class RifeFilter final : public C2Component, public std::enable_shared_from_this<RifeFilter> {
public:
    // 构造 RifeFilter 组件：生成基于 PID 与节点 ID 的唯一流 ID，并初始化接口与工作队列。
    RifeFilter(c2_node_id_t id, const std::shared_ptr<C2ReflectorHelper>& reflector)
        : mIntf(std::make_shared<FilterInterface>(id, reflector)),
          mStreamId((uint64_t(getpid()) << 32) | id), mQueue(std::make_shared<WorkQueue>()) {}
    // 析构时安全停机并释放工作线程与待处理任务队列。
    ~RifeFilter() override { shutdown(RELEASED, false, true); }

    // 绑定 Codec2 框架的异步事件监听器（仅允许在 STOPPED 状态下设置）。
    c2_status_t setListener_vb(const std::shared_ptr<Listener>& listener, c2_blocking_t) override {
        std::lock_guard lock(mQueue->mutex);
        if (mQueue->mState != STOPPED) {
            return C2_BAD_STATE;
        }
        mListener = listener;
        return C2_OK;
    }

    // 启动过滤器组件：切换至 RUNNING 状态并拉起后台帧处理线程。
    c2_status_t start() override {
        std::lock_guard lock(mQueue->mutex);
        if (mQueue->mState != STOPPED) {
            return C2_BAD_STATE;
        }
        mQueue->mFlushRequested.store(false);
        mQueue->mState = RUNNING;
        __android_log_print(ANDROID_LOG_INFO, LOG_TAG,
                            "RifeFilter::start streamId=%" PRIu64 " poolId=%" PRIu64,
                            mStreamId, static_cast<uint64_t>(mIntf->getPoolId()));
        mThread = std::thread(processLoop, mQueue, mIntf, mListener,
                              std::weak_ptr<C2Component>(weak_from_this()), mStreamId);
        return C2_OK;
    }

    // 非阻塞入队来自解码器的待处理 C2Work 列表，并唤醒后台工作线程。
    c2_status_t queue_nb(std::list<std::unique_ptr<C2Work>>* const items) override {
        if (!items) {
            return C2_BAD_VALUE;
        }
        std::lock_guard lock(mQueue->mutex);
        if (mQueue->mState != RUNNING) {
            return C2_BAD_STATE;
        }
        mQueue->items.splice(mQueue->items.end(), *items);
        mQueue->mQueueCondition.notify_one();
        return C2_OK;
    }

    // 不支持提前工作预告，返回 C2_OMITTED。
    c2_status_t announce_nb(const std::vector<C2WorkOutline>&) override { return C2_OMITTED; }

    // 清空尚未开始处理的排队任务，设置 flush 标志并唤醒工作线程重置插帧历史状态。
    c2_status_t flush_sm(flush_mode_t mode,
                         std::list<std::unique_ptr<C2Work>>* const flushed) override {
        if (!flushed || mode != FLUSH_COMPONENT) {
            return C2_BAD_VALUE;
        }
        std::lock_guard lock(mQueue->mutex);
        if (mQueue->mState != RUNNING) {
            return C2_BAD_STATE;
        }
        flushed->splice(flushed->end(), mQueue->items);
        mQueue->mFlushRequested.store(true);
        mQueue->mQueueCondition.notify_one();
        return C2_OK;
    }

    // 响应排空请求（无内置缓冲延迟链，拒绝 DRAIN_CHAIN，其余直接返回 C2_OK）。
    c2_status_t drain_nb(drain_mode_t mode) override {
        std::lock_guard lock(mQueue->mutex);
        if (mQueue->mState != RUNNING) {
            return C2_BAD_STATE;
        }
        return mode == DRAIN_CHAIN ? C2_BAD_VALUE : C2_OK;
    }

    // 停止运行中的过滤器组件并回退至 STOPPED 状态。
    c2_status_t stop() override { return shutdown(STOPPED, true); }
    // 强制重置过滤器组件并回到 STOPPED 状态。
    c2_status_t reset() override { return shutdown(STOPPED, false); }
    // 永久释放过滤器组件并转入 RELEASED 终态。
    c2_status_t release() override { return shutdown(RELEASED, false); }
    // 返回本过滤器对应的 Codec2 组件接口实例。
    std::shared_ptr<C2ComponentInterface> intf() override { return mIntf; }

private:
    enum State { STOPPED, RUNNING, STOPPING, RELEASED };

    struct WorkQueue {
        // 默认构造任务队列，初始组件状态为 STOPPED。
        WorkQueue() : mState(STOPPED) {}
        std::mutex mutex;
        std::condition_variable mQueueCondition;
        std::list<std::unique_ptr<C2Work>> items;
        std::atomic<bool> mFlushRequested{false};
        State mState;
    };

    // 统一状态停机流程：丢弃排队工作、唤醒并汇合/分离工作线程，最后迁移至目标状态。
    c2_status_t shutdown(State target, bool runningRequired, bool destroying = false) {
        std::list<std::unique_ptr<C2Work>> discarded;
        {
            std::lock_guard lock(mQueue->mutex);
            if (mQueue->mState == STOPPING || mQueue->mState == RELEASED) {
                return C2_DUPLICATE;
            }
            if (runningRequired && mQueue->mState != RUNNING) {
                return C2_BAD_STATE;
            }
            if (!destroying && mThread.get_id() == std::this_thread::get_id()) {
                return C2_BLOCKING;
            }
            mQueue->mState = STOPPING;
            discarded.swap(mQueue->items);
            mQueue->mQueueCondition.notify_one();
        }
        if (mThread.joinable()) {
            if (mThread.get_id() == std::this_thread::get_id()) {
                // A pool lookup can drop the last component reference on this thread.
                mThread.detach();
            } else {
                mThread.join();
            }
        }
        std::lock_guard lock(mQueue->mutex);
        mQueue->mState = target;
        return C2_OK;
    }

    // 后台视频帧过滤主循环：定期同步引擎配置、计算帧率并调度插帧/超分及双帧回调输出。
    static void processLoop(const std::shared_ptr<WorkQueue>& queue,
                            const std::shared_ptr<FilterInterface>& mIntf,
                            const std::shared_ptr<Listener>& listener,
                            const std::weak_ptr<C2Component>& self, uint64_t mStreamId) {
        RifeIpcClient cli;
        rife_ipc_client_init(&cli);
        RifeEngineConfig cfg{};
        auto refreshAt = std::chrono::steady_clock::time_point::min();
        std::shared_ptr<C2BlockPool> cachedPool;
        C2BlockPool::local_id_t cachedPoolId = C2BlockPool::BASIC_GRAPHIC;
        std::shared_ptr<C2Buffer> prevBuffer;
        FrameGeometry prevGeometry, lastOutputGeometry;
        int64_t prevTsUs = 0;
        double emaDeltaUs = 0.0;
        bool historyCurrent = false;
        uint64_t frameCount = 0;
        const auto shouldStop = [&] {
            std::lock_guard lock(queue->mutex);
            return queue->mFlushRequested.load() || queue->mState != RUNNING;
        };

        for (;;) {
            std::unique_ptr<C2Work> work;
            bool flush;
            {
                std::unique_lock lock(queue->mutex);
                queue->mQueueCondition.wait(lock, [&] {
                    return queue->mState != RUNNING || queue->mFlushRequested.load() ||
                           !queue->items.empty();
                });
                if (queue->mState != RUNNING) {
                    __android_log_print(ANDROID_LOG_INFO, LOG_TAG,
                                        "streamId=%" PRIu64 " processLoop stopped state=%d",
                                        mStreamId, static_cast<int>(queue->mState));
                    break;
                }
                flush = queue->mFlushRequested.exchange(false);
                if (!queue->items.empty()) {
                    work = std::move(queue->items.front());
                    queue->items.pop_front();
                }
            }
            if (flush) {
                prevBuffer.reset();
                emaDeltaUs = 0.0;
                historyCurrent = false;
                lastOutputGeometry = {};
                rife_ipc_client_reset_stream(&cli, mStreamId);
            }
            if (!work) {
                static thread_local uint64_t emptyWakes = 0;
                if (shouldLog(++emptyWakes, 10)) {
                    __android_log_print(ANDROID_LOG_INFO, LOG_TAG,
                                        "streamId=%" PRIu64 " no queued work flush=%d",
                                        mStreamId, flush);
                }
                continue;
            }
            const auto& inputs = work->input.buffers;
            const auto now = std::chrono::steady_clock::now();
            if (!inputs.empty() && now >= refreshAt) {
                if (!rife_ipc_client_get_config(&cli, &cfg)) {
                    static thread_local uint64_t failures = 0;
                    if (shouldLog(++failures, 10)) {
                        __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                            "streamId=%" PRIu64 " get_config failed ipcOk=0",
                                            mStreamId);
                    }
                    cfg.enabled = 0;
                }
                refreshAt = now + 250ms;
            }
            std::list<std::unique_ptr<C2Work>> done;
            if (work->worklets.size() != 1 || !work->worklets.front()) {
                work->result = C2_BAD_VALUE;
                work->workletsProcessed = 0;
                static thread_local uint64_t failures = 0;
                if (shouldLog(++failures, 10)) {
                    __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                        "streamId=%" PRIu64 " invalid worklet count=%zu rc=%d",
                                        mStreamId, work->worklets.size(),
                                        static_cast<int>(work->result));
                }
            } else if (inputs.empty()) {
                // The asynchronous decoder acknowledges consumed packets with empty works.
                const bool flushRequested = queue->mFlushRequested.load();
                const bool isEos = (work->input.flags & C2FrameData::FLAG_END_OF_STREAM) != 0;
                if (flushRequested || isEos) {
                    prevBuffer.reset();
                    emaDeltaUs = 0.0;
                    historyCurrent = false;
                }
                C2FrameData& output = work->worklets.front()->output;
                output = {};
                output.flags = work->input.flags;
                output.ordinal = work->input.ordinal;
                work->result = flushRequested ? C2_NOT_FOUND : C2_OK;
                work->workletsProcessed = flushRequested ? 0 : 1;
                if (!flushRequested) {
                    output.configUpdate = std::move(work->input.configUpdate);
                    output.infoBuffers = std::move(work->input.infoBuffers);
                }
            } else {
                ++frameCount;
                if (work->input.ordinal.frameIndex.peekll() == INT64_MAX &&
                    work->input.ordinal.customOrdinal.peekll() == 0 &&
                    work->input.ordinal.timestamp.peekll() != 0) {
                    // FilterWrapper::PassingListener replaces input.ordinal.timestamp with
                    // the decoder's output PTS while keeping customOrdinal=0 on detached
                    // async works; align customOrdinal so CCodecBufferChannel preserves PTS.
                    work->input.ordinal.customOrdinal = work->input.ordinal.timestamp;
                }
                C2FrameData& output = work->worklets.front()->output;
                output = {};
                output.flags = work->input.flags;
                output.ordinal = work->input.ordinal;
                const auto inBuf = inputs.size() == 1 ? inputs.front() : nullptr;
                const auto blocks = graphicBlocks(inBuf);
                const auto* currBlock = blocks.size() == 1 ? &blocks.front() : nullptr;
                const ScopedUnwrappedHandle curr(currBlock ? currBlock->handle() : nullptr);
                const bool validCurr = curr.get() && curr.meta.width && curr.meta.height;
                FrameGeometry geometry;
                if (validCurr) {
                    geometry = {curr.meta.width, curr.meta.height, currBlock->crop()};
                }

                FilteredPair filtered;
                const int64_t tsUs = work->input.ordinal.timestamp.peekll();
                const uint64_t dtUs = uint64_t(tsUs) - uint64_t(prevTsUs);
                int64_t midTsUs = tsUs;
                const bool usable = cfg.enabled && (cfg.rife_enabled || cfg.fsr_enabled) &&
                        validCurr && !(work->input.flags &
                                (C2FrameData::FLAG_DROP_FRAME | C2FrameData::FLAG_CODEC_CONFIG));
                const C2Handle* prevHandle = nullptr;
                bool wantRife = false;
                if (usable) {
                    const bool monotonicPair = prevBuffer && geometry == prevGeometry &&
                                               tsUs > prevTsUs && dtUs > 1 && dtUs <= 250000;
                    emaDeltaUs = monotonicPair
                            ? (emaDeltaUs > 0.0 ? 0.8 * emaDeltaUs + 0.2 * dtUs : double(dtUs))
                            : 0.0;
                    const double fps = emaDeltaUs > 0.0 ? 1000000.0 / emaDeltaUs : 0.0;
                    const auto prevBlocks = monotonicPair ? graphicBlocks(prevBuffer)
                                                           : std::vector<C2ConstGraphicBlock>{};
                    if (prevBlocks.size() == 1) {
                        const c2_status_t prevFenceRc = prevBlocks.front().fence().wait(0);
                        if (prevFenceRc == C2_OK) {
                            prevHandle = prevBlocks.front().handle();
                            wantRife = cfg.rife_enabled && fps >= cfg.min_input_fps &&
                                       fps <= cfg.max_input_fps;
                        } else {
                            static thread_local uint64_t failures = 0;
                            if (shouldLog(++failures, 10)) {
                                __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                                    "streamId=%" PRIu64 " prev fence.wait rc=%d",
                                                    mStreamId, static_cast<int>(prevFenceRc));
                            }
                        }
                    }
                }

                const auto poolId = mIntf->getPoolId();
                if (shouldLog(frameCount, 5)) {
                    const auto srcCrop = currBlock ? currBlock->crop() : C2Rect(0, 0);
                    __android_log_print(ANDROID_LOG_INFO, LOG_TAG,
                                        "streamId=%" PRIu64 " frameIndex=%" PRIu64
                                        " tsUs=%" PRId64 " inBuf=%zu blocks=%zu"
                                        " inFlags=0x%x customOrdinal=%" PRId64
                                        " dtUs=%" PRIu64 " emaDeltaUs=%.1f"
                                        " currBlock=%" PRIu32 "x%" PRIu32
                                        " curr.meta=%" PRIu32 "x%" PRIu32 " format=0x%" PRIx32
                                        " stride=%" PRIu32 " usage=0x%" PRIx64
                                        " numFds=%d numInts=%d"
                                        " srcCrop=%" PRIu32 "x%" PRIu32 "+%" PRIu32 "+%" PRIu32
                                        " cfg.enabled=%" PRIu32 " cfg.rife_enabled=%" PRIu32
                                        " cfg.fsr_enabled=%" PRIu32 " cfg.demo_split=%" PRIu32
                                        " wantRife=%d poolId=%" PRIu64,
                                        mStreamId, static_cast<uint64_t>(
                                                work->input.ordinal.frameIndex.peekll()),
                                        tsUs, inputs.size(), blocks.size(),
                                        static_cast<unsigned>(work->input.flags),
                                        static_cast<int64_t>(work->input.ordinal.customOrdinal.peekll()),
                                        dtUs, emaDeltaUs,
                                        currBlock ? currBlock->width() : uint32_t{0},
                                        currBlock ? currBlock->height() : uint32_t{0},
                                        curr.meta.width, curr.meta.height, curr.meta.format,
                                        curr.meta.stride, curr.meta.usage,
                                        curr.get() ? curr.get()->numFds : 0,
                                        curr.get() ? curr.get()->numInts : 0,
                                        srcCrop.width, srcCrop.height, srcCrop.left, srcCrop.top,
                                        cfg.enabled, cfg.rife_enabled, cfg.fsr_enabled,
                                        cfg.demo_split, wantRife, static_cast<uint64_t>(poolId));
                }
                if (usable) {
                    bool ipcOk = true;
                    filtered = processPair(cli, mStreamId, poolId, self, cachedPoolId, cachedPool,
                                           cfg, curr, *currBlock, prevHandle, wantRife, historyCurrent,
                                           shouldStop, ipcOk);
                    if (!ipcOk) {
                        cfg.enabled = 0;
                    }
                    if (filtered.mid) {
                        midTsUs = prevTsUs + int64_t(dtUs / 2);
                    }
                } else if (!validCurr) {
                    static thread_local uint64_t handleFailures = 0;
                    static thread_local uint64_t metaFailures = 0;
                    auto& failures = curr.get() ? metaFailures : handleFailures;
                    if (shouldLog(++failures, 10)) {
                        __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                            "streamId=%" PRIu64 " invalid curr buffer:"
                                            " currOk=%d curr.meta=%" PRIu32 "x%" PRIu32
                                            " inBuf=%zu blocks=%zu",
                                            mStreamId, curr.get() != nullptr, curr.meta.width,
                                            curr.meta.height, inputs.size(), blocks.size());
                    }
                } else {
                    static thread_local uint64_t skipped = 0;
                    if (shouldLog(++skipped, 10)) {
                        __android_log_print(ANDROID_LOG_INFO, LOG_TAG,
                                            "streamId=%" PRIu64 " filtering skipped:"
                                            " enabled=%" PRIu32 " rife=%" PRIu32
                                            " fsr=%" PRIu32 " inputFlags=0x%" PRIx32,
                                            mStreamId, cfg.enabled, cfg.rife_enabled, cfg.fsr_enabled,
                                            static_cast<uint32_t>(work->input.flags));
                    }
                }
                const bool flushRequested = queue->mFlushRequested.load();
                historyCurrent = filtered.orig && !flushRequested &&
                                 !(work->input.flags & C2FrameData::FLAG_END_OF_STREAM);
                // Retain the decoder input only when the pool buffer replaces it downstream.
                if (historyCurrent && cfg.enabled && cfg.rife_enabled) {
                    prevBuffer = inBuf;
                    prevGeometry = geometry;
                    prevTsUs = tsUs;
                } else {
                    prevBuffer.reset();
                }
                if (!historyCurrent) {
                    emaDeltaUs = 0.0;
                }

                if (flushRequested) {
                    work->result = C2_NOT_FOUND;
                    work->workletsProcessed = 0;
                    static thread_local uint64_t skipped = 0;
                    if (shouldLog(++skipped, 10)) {
                        __android_log_print(ANDROID_LOG_INFO, LOG_TAG,
                                            "streamId=%" PRIu64 " work flushed rc=%d",
                                            mStreamId, static_cast<int>(work->result));
                    }
                } else {
                    work->result = C2_OK;
                    work->workletsProcessed = 1;
                    output.buffers = inputs;
                    output.configUpdate = std::move(work->input.configUpdate);
                    output.infoBuffers = std::move(work->input.infoBuffers);
                    if (filtered.orig) {
                        output.buffers.front() = std::move(filtered.orig);
                        geometry = filtered.geometry;
                    }
                    if (filtered.mid) {
                        auto midWork = std::make_unique<C2Work>();
                        midWork->input.ordinal = work->input.ordinal;
                        midWork->worklets.emplace_back(std::make_unique<C2Worklet>());
                        midWork->worklets.front()->component = work->worklets.front()->component;
                        auto& midOut = midWork->worklets.front()->output;
                        midOut.flags = C2FrameData::FLAG_INCOMPLETE;
                        midOut.ordinal = output.ordinal;
                        midOut.ordinal.timestamp = midTsUs;
                        midOut.buffers.push_back(std::move(filtered.mid));
                        midWork->result = C2_OK;
                        midWork->workletsProcessed = 1;
                        updateOutputGeometry(midOut, *mIntf, geometry, lastOutputGeometry);
                        done.push_back(std::move(midWork));
                    }
                    updateOutputGeometry(output, *mIntf, geometry, lastOutputGeometry);
                }
            }
            done.push_back(std::move(work));
            if (listener && !self.expired()) {
                listener->onWorkDone_nb(self, std::move(done));
            } else {
                static thread_local uint64_t skipped = 0;
                if (shouldLog(++skipped, 10)) {
                    __android_log_print(ANDROID_LOG_WARN, LOG_TAG,
                                        "streamId=%" PRIu64 " work callback skipped:"
                                        " hasListener=%d componentExpired=%d",
                                        mStreamId, listener != nullptr, self.expired());
                }
            }
        }

        rife_ipc_client_unregister_stream(&cli, mStreamId);
        rife_ipc_client_disconnect(&cli);
    }

    const std::shared_ptr<FilterInterface> mIntf;
    const uint64_t mStreamId;
    const std::shared_ptr<WorkQueue> mQueue;
    std::shared_ptr<Listener> mListener;
    std::thread mThread;
};

class RifeComponentStore final : public C2ComponentStore {
public:
    // 返回插件私有 Codec2 组件存储区名称。
    C2String getName() const override { return "rife.filter-plugin-store"; }

    // 按名称实例化 RifeFilter 组件对象。
    c2_status_t createComponent(C2String name,
                                std::shared_ptr<C2Component>* const component) override {
        if (name != kName || !component) {
            return C2_BAD_VALUE;
        }
        *component = std::make_shared<RifeFilter>(++mNodeId, mReflector);
        return C2_OK;
    }

    // 按名称单独实例化 FilterInterface 组件接口对象。
    c2_status_t createInterface(C2String name,
                                std::shared_ptr<C2ComponentInterface>* const intf) override {
        if (name != kName || !intf) {
            return C2_BAD_VALUE;
        }
        *intf = std::make_shared<FilterInterface>(++mNodeId, mReflector);
        return C2_OK;
    }

    // 枚举本存储区提供的 Codec2 过滤器组件特征列表（供 FilterWrapper 发现加载）。
    std::vector<std::shared_ptr<const C2Component::Traits>> listComponents() override {
        auto traits = std::make_shared<C2Component::Traits>();
        if (!C2InterfaceUtils::FillTraitsFromInterface(
                    traits.get(), std::make_shared<FilterInterface>(0u, mReflector))) {
            __android_log_print(ANDROID_LOG_ERROR, LOG_TAG,
                                "Could not read Codec2 traits for %s", kName);
            return {};
        }
        return {traits};
    }

    // 不支持存储区级图形缓冲拷贝，返回 C2_OMITTED。
    c2_status_t copyBuffer(std::shared_ptr<C2GraphicBuffer>,
                           std::shared_ptr<C2GraphicBuffer>) override { return C2_OMITTED; }

    // 查询存储区级参数值。
    c2_status_t query_sm(const std::vector<C2Param*>& stack,
                         const std::vector<C2Param::Index>& indices,
                         std::vector<std::unique_ptr<C2Param>>* const heap) const override {
        return mHelper.query(stack, indices, C2_MAY_BLOCK, heap);
    }

    // 配置存储区级参数值。
    c2_status_t config_sm(const std::vector<C2Param*>& params,
                          std::vector<std::unique_ptr<C2SettingResult>>* const failures) override {
        return mHelper.config(params, C2_MAY_BLOCK, failures);
    }

    // 返回本存储区使用的 Codec2 参数反射器。
    std::shared_ptr<C2ParamReflector> getParamReflector() const override { return mReflector; }

    // 返回存储区支持的参数描述符列表。
    c2_status_t querySupportedParams_nb(
            std::vector<std::shared_ptr<C2ParamDescriptor>>* const params) const override {
        return mHelper.querySupportedParams(params);
    }

    // 查询存储区参数字段支持的取值范围。
    c2_status_t querySupportedValues_sm(
            std::vector<C2FieldSupportedValuesQuery>& fields) const override {
        return mHelper.querySupportedValues(fields, C2_MAY_BLOCK);
    }

private:
    const std::shared_ptr<C2ReflectorHelper> mReflector = std::make_shared<C2ReflectorHelper>();
    struct StoreHelper final : C2InterfaceHelper {
        // 初始化组件存储区的 Codec2 参数接口辅助基类。
        explicit StoreHelper(const std::shared_ptr<C2ReflectorHelper>& reflector)
            : C2InterfaceHelper(reflector) {}
    } mHelper{mReflector};
    std::atomic<c2_node_id_t> mNodeId{0};
};

class RifeFilterPlugin final : public FilterPlugin_V1 {
public:
    // 返回过滤器插件内部持有的 RifeComponentStore 单例。
    std::shared_ptr<C2ComponentStore> getComponentStore() override { return mStore; }

    // 向 FilterWrapper 描述本插件会改写的输出参数（输出尺寸与输出裁剪矩形）。
    bool describe(C2String name, Descriptor* desc) override {
        if (name != kName || !desc) {
            return false;
        }
        *desc = kDescriptor;
        return true;
    }

    // 查询当前是否应对指定过滤器组件启用在线插帧/超分过滤。
    bool isFilteringEnabled(const std::shared_ptr<C2ComponentInterface>& intf) override {
        return intf && intf->getName() == kName && IsFilteringEnabled();
    }

    // 返回需向前置视频解码器协商注入的输出参数列表。
    c2_status_t queryParamsForPreviousComponent(
            const std::shared_ptr<C2ComponentInterface>& intf,
            std::vector<std::unique_ptr<C2Param>>* params) override {
        if (!intf || intf->getName() != kName || !params) {
            return C2_BAD_VALUE;
        }
        return QueryParamsForPreviousComponent(params);
    }

private:
    // 通过临时 Binder 查询引擎服务端实时开关状态，决定是否启用过滤并记录状态切换日志。
    static bool IsFilteringEnabled() {
        RifeIpcClient cli;
        rife_ipc_client_init(&cli);
        RifeEngineConfig cfg{};
        const bool ok = rife_ipc_client_get_config(&cli, &cfg);
        rife_ipc_client_disconnect(&cli);
        const bool enabled = ok && cfg.enabled && (cfg.rife_enabled || cfg.fsr_enabled);
        static std::atomic<int> lastEnabled{-1};
        if (lastEnabled.exchange(enabled, std::memory_order_relaxed) != enabled) {
            __android_log_print(ok ? ANDROID_LOG_INFO : ANDROID_LOG_WARN, LOG_TAG,
                                "IsFilteringEnabled enabled=%d get_config ipcOk=%d"
                                " cfg.enabled=%" PRIu32 " cfg.rife_enabled=%" PRIu32
                                " cfg.fsr_enabled=%" PRIu32,
                                enabled, ok, cfg.enabled, cfg.rife_enabled, cfg.fsr_enabled);
        }
        return enabled;
    }

    // 向前置解码器追加 HW_TEXTURE_READ 用途标志，确保解码帧可直接零拷贝导入 GLES 纹理。
    static c2_status_t QueryParamsForPreviousComponent(
            std::vector<std::unique_ptr<C2Param>>* params) {
        params->emplace_back(new C2StreamUsageTuning::output(
                0u, C2AndroidMemoryUsage::HW_TEXTURE_READ));
        return C2_OK;
    }

    const std::shared_ptr<C2ComponentStore> mStore = std::make_shared<RifeComponentStore>();
};

}  // namespace
}  // namespace android

extern "C" {

// 导出符号：向 Codec2 HIDL 服务声明本过滤插件遵循 FilterPlugin_V1 ABI 版本。
__attribute__((visibility("default"))) int32_t GetFilterPluginVersion() {
    return android::FilterPlugin_V1::VERSION;
}

// 导出符号：创建并返回 RifeFilterPlugin 插件实例指针。
__attribute__((visibility("default"))) void* CreateFilterPlugin() {
    return new android::RifeFilterPlugin;
}

// 导出符号：销毁由 CreateFilterPlugin 创建的插件实例。
__attribute__((visibility("default"))) void DestroyFilterPlugin(void* plugin) {
    delete static_cast<android::RifeFilterPlugin*>(plugin);
}

}  // extern "C"
