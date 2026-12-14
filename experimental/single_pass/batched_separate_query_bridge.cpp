// Isolated ABI3 bridge: raw NoPE/RoPE are loaded directly by the Cube reader.
// No packed-query allocation, query copy, cat or helper kernel occurs here.
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <acl/acl_base.h>
#include <cmath>
#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <tuple>
#include "batched_separate_query_host_span.h"
#include "batched_separate_query_optional_capabilities.h"

namespace {
using recent128_single_pass::NoPackQuerySpan;
uint8_t *Ptr(const at::Tensor &value){return reinterpret_cast<uint8_t *>(value.data_ptr());}
void Check(const at::Tensor &value,c10::Device device,std::initializer_list<int64_t> shape,
           at::ScalarType type,const char *name)
{
    TORCH_CHECK(value.defined() && value.device()==device && value.scalar_type()==type &&
        value.is_contiguous() && !value.requires_grad(),name," device/dtype/contiguity mismatch");
    TORCH_CHECK(value.sizes().equals(at::IntArrayRef(shape)),name," shape mismatch");
}
NoPackQuerySpan CheckQuery(const at::Tensor &value,c10::Device device,int64_t tokens,
    int64_t heads,int64_t width,const char *name)
{
    TORCH_CHECK(value.defined() && value.device()==device && value.scalar_type()==at::kBFloat16 &&
        !value.requires_grad(),name," requires original inference BF16 on the plan device");
    TORCH_CHECK(value.sizes().equals(at::IntArrayRef({tokens,heads,width})),name," shape mismatch");
    // TorchNPU logical strides alone do not describe private NZ storage.
    // The verified v2.10 API reads its host storage descriptor only: no format
    // cast, NPU kernel, synchronization or tensor-value extraction occurs.
    const auto physicalFormat=at_npu::native::get_npu_format(value);
    TORCH_CHECK(recent128_single_pass::NoPackIsPlainQueryFormat(physicalFormat,ACL_FORMAT_ND,ACL_FORMAT_NCHW),
                name," requires physical ND or unpadded NCHW base storage for direct raw addressing, got format=",
                physicalFormat,"; retain packed fallback for private/unknown formats");
    const auto layout=recent128_single_pass::MakeNoPackQuerySpan(tokens,heads,width,
        value.stride(0),value.stride(1),value.stride(2),reinterpret_cast<uintptr_t>(value.data_ptr()));
    TORCH_CHECK(value.storage_offset()>=0,"NoPack raw query requires a nonnegative storage offset");
    const auto offset=recent128_single_pass::NoPackCheckedMul(value.storage_offset(),value.element_size());
    const auto storageBytes=static_cast<uint64_t>(value.storage().nbytes());
    TORCH_CHECK(offset<=storageBytes && layout.bytes<=storageBytes-offset,
                name," strided span exceeds its original backing storage");
    return layout;
}
const char *ReductionEntry(bool head4)
{
    return head4 ? "qsfa_kv_split_reduce_head4_fp32_states" : "qsfa_kv_split_reduce_fp32_states";
}
pybind11::dict Configuration()
{
    pybind11::dict result;
    result["abi_version"]=QsfaBatchedKvSplitNoPackAbiVersion();
    result["buffers_bytes"]=QsfaBatchedKvSplitNoPackBuffersBytes();
    result["tiling_bytes"]=QsfaBatchedKvSplitNoPackTilingBytes();
    result["kernel_entry"]=recent128_single_pass::SeparateQuerySplitEntry();
    result["va_b_reader_version"]=recent128_single_pass::VaBReaderVersion();
    result["direct_query_inputs"]=true;
    result["query_pack_kernel_launches"]=0;
    result["query_strides_unit"]="BF16_elements";
    result["required_raw_query_format"]="ACL_FORMAT_ND_or_NCHW";
    result["head4_reducer_enabled"]=QsfaBatchedKvSplitNoPackReduceHead4Enabled()==1;
    result["tag_prefetch_enabled"]=QsfaBatchedKvSplitNoPackTagPrefetchEnabled()==1;
    result["reduction_entry"]=ReductionEntry(QsfaBatchedKvSplitNoPackReduceHead4Enabled()==1);
    result["large_t_direct_query"]=recent128_single_pass::SeparateQueryLargeTAvailable();
    result["native_tiling_bytes"]=recent128_single_pass::SeparateQueryLargeTAvailable()?72:0;
    result["large_t_kernel_entry"]="qsfa_recent128_batched_serving_nopack";
    result["large_t_tag_prefetch_enabled"]=recent128_single_pass::SeparateQueryServingTagPrefetchEnabled();
    result["native_max_aic"]=recent128_single_pass::SeparateQueryServingMaxAic();
    result["split_policy"]="T<=4:S4,T<=8:S2; T>8:native-S1 only with additive capability; otherwise ABI2 fallback";
    result["heads_per_group"]=64;
    result["sticky_device_faults"]=true;
    result["kv_split"]=true;
    result["device_validation"]="PENDING";
    return result;
}

class Prepared {
public:
    Prepared(const at::Tensor &reference,int64_t batches,int64_t keys,int64_t columns,
             int64_t capacity,int64_t pools,double scale,int64_t headBegin,int64_t headCount,int64_t maxAic)
        :device_(reference.device()),queries_(reference.dim()>0?reference.size(0):0),
         batches_(batches),keys_(keys),columns_(columns),capacity_(capacity),pools_(pools),
         headBegin_(headBegin),headCount_(headCount),requestedMaxAic_(maxAic)
    {
        TORCH_CHECK(device_.type()==c10::DeviceType::PrivateUse1,"NPU template required");
        Check(reference,device_,{queries_,64,576},at::kBFloat16,"metadata template");
        TORCH_CHECK(queries_>0 && queries_<=INT32_MAX && batches_>0 && batches_<=INT32_MAX,
                    "Invalid NoPack T/B geometry");
        TORCH_CHECK(keys_>=2048 && keys_<=INT32_MAX && keys_%128==0 &&
                    columns_>0 && columns_<=keys_/128,"Invalid NoPack cold pool/table width");
        TORCH_CHECK(capacity_>=128 && capacity_<=INT32_MAX && capacity_%128==0 &&
                    pools_>0 && pools_<=INT32_MAX,"Invalid NoPack hot geometry");
        TORCH_CHECK(std::isfinite(scale) && scale>0 && std::isfinite(static_cast<float>(scale)) &&
                    static_cast<float>(scale)>0,"Finite positive FP32 scale required");
        recent128_single_pass::ValidateNoPackHeadGroup(headBegin_,headCount_);
        TORCH_CHECK(QsfaBatchedKvSplitNoPackAbiVersion()==3 &&
                    QsfaBatchedKvSplitNoPackBuffersBytes()==sizeof(BatchedSeparateQueryBuffers) &&
                    QsfaBatchedKvSplitNoPackTilingBytes()==sizeof(recent128_single_pass::SplitTiling),
                    "NoPack requires its own ABI3/208B descriptor and112B tiling");
        splits_=recent128_single_pass::BatchedKvSplitCount(queries_);
        TORCH_CHECK(splits_>1 || recent128_single_pass::SeparateQueryLargeTAvailable(),
                    "This ABI3 library lacks the additive native-S1 NoPack capability; retain the packed fallback");
        TORCH_CHECK(maxAic>0 && maxAic<=32,"NoPack native AIC limit must be in[1,32]");
        aic_=splits_>1 ? queries_*splits_ : std::min<int64_t>(
            std::min<int64_t>(queries_,maxAic),recent128_single_pass::SeparateQueryServingMaxAic());
        head4_=splits_>1 && QsfaBatchedKvSplitNoPackReduceHead4Enabled()==1;
        prefetch_=splits_>1 ? QsfaBatchedKvSplitNoPackTagPrefetchEnabled()==1 :
            recent128_single_pass::SeparateQueryServingTagPrefetchEnabled();
        c10_npu::NPUGuard guard(device_);
        output_=at::empty({queries_,64,512},reference.options());
        faults_=at::zeros({queries_},reference.options().dtype(at::kInt));
        if(splits_>1){
            const auto value=recent128_single_pass::MakeBatchedKvSplitTiling(
                queries_,batches_,keys_,columns_,splits_,static_cast<float>(scale));
            workspaceBytes_=value.splitParams.workspaceBytes;
            workspace_=at::empty({workspaceBytes_/4},reference.options().dtype(at::kFloat));
            const auto &split=value.splitParams;
            partialOutput_=workspace_.narrow(0,split.partialOutputOffsetBytes/4,queries_*splits_*64*512)
                .view({queries_,splits_,64,512});
            partialMaximum_=workspace_.narrow(0,split.partialMaximumOffsetBytes/4,queries_*splits_*64)
                .view({queries_,splits_,64});
            partialSum_=workspace_.narrow(0,split.partialSumOffsetBytes/4,queries_*splits_*64)
                .view({queries_,splits_,64});
            auto host=at::empty({static_cast<int64_t>(sizeof(value))},
                at::TensorOptions().device(at::kCPU).dtype(at::kByte));
            std::memcpy(host.data_ptr(),&value,sizeof(value));
            tiling_=host.to(device_,at::kByte,false,true);
        }else{
            const auto value=recent128_single_pass::MakeBatchedServingNoPackTiling(
                queries_,batches_,keys_,columns_,aic_,static_cast<float>(scale));
            workspaceBytes_=1;
            workspace_=at::empty({1},reference.options().dtype(at::kByte));
            partialOutput_=at::empty({0},reference.options().dtype(at::kFloat));
            partialMaximum_=partialSum_=partialOutput_;
            auto host=at::empty({static_cast<int64_t>(sizeof(value))},
                at::TensorOptions().device(at::kCPU).dtype(at::kByte));
            std::memcpy(host.data_ptr(),&value,sizeof(value));
            tiling_=host.to(device_,at::kByte,false,true);
        }
    }

    at::Tensor RunDirect(const at::Tensor &query,const at::Tensor &queryRope,
        const at::Tensor &cold,const at::Tensor &indices,const at::Tensor &table,
        const at::Tensor &qcum,const at::Tensor &kvlen,const at::Tensor &hot,
        const at::Tensor &hotRope,const at::Tensor &tags,const at::Tensor &positions,
        const at::Tensor &banks,const at::Tensor &epochs,const at::Tensor &epochTags,
        const at::Tensor &valid)
    {
        // Strides are metadata, freshly bound per call. Original raw tensors
        // may be separate allocations or noncontiguous views of one backing.
        const auto queryLayout=CheckQuery(query,device_,queries_,headCount_,512,"raw query NoPE");
        const auto ropeLayout=CheckQuery(queryRope,device_,queries_,headCount_,64,"raw query RoPE");
        Check(cold,device_,{keys_/128,128,1,400},at::kChar,"cold");
        Check(indices,device_,{queries_,1,2048},at::kInt,"indices");
        Check(table,device_,{batches_,columns_},at::kInt,"table");
        Check(qcum,device_,{batches_},at::kInt,"qcum");
        Check(kvlen,device_,{batches_},at::kInt,"kvlen");
        Check(hot,device_,{pools_,capacity_,512},at::kBFloat16,"hot");
        Check(hotRope,device_,{pools_,capacity_,64},at::kBFloat16,"hot RoPE");
        Check(tags,device_,{pools_,capacity_},at::kLong,"tags");
        Check(epochTags,device_,{pools_,capacity_},at::kLong,"epoch tags");
        Check(positions,device_,{queries_},at::kLong,"positions");
        Check(banks,device_,{batches_},at::kInt,"request banks");
        Check(epochs,device_,{batches_},at::kLong,"request epochs");
        Check(valid,device_,{queries_},at::kBool,"query valid");
        const std::array<at::Tensor,15> inputs={query,queryRope,cold,indices,table,qcum,kvlen,
            hot,hotRope,tags,positions,banks,epochs,epochTags,valid};
        for(const auto &written:{output_,faults_,workspace_,tiling_}){
            const auto begin=reinterpret_cast<uintptr_t>(written.data_ptr());
            const auto bytes=recent128_single_pass::NoPackCheckedMul(written.numel(),written.element_size());
            for(size_t index=0;index<inputs.size();++index){
                const auto &input=inputs[index];
                const uint64_t span=index==0 ? queryLayout.bytes : index==1 ? ropeLayout.bytes :
                    recent128_single_pass::NoPackCheckedMul(input.numel(),input.element_size());
                TORCH_CHECK(!recent128_single_pass::NoPackRangesOverlap(begin,bytes,
                    reinterpret_cast<uintptr_t>(input.data_ptr()),span),"NoPack input/output storage overlap");
            }
        }
        c10_npu::NPUGuard guard(device_);
        BatchedSeparateQueryBuffers buffers{};
        auto &serving=buffers.serving;
        auto &base=serving.base;
        base.query=Ptr(query);base.cold=Ptr(cold);base.indices=Ptr(indices);base.blockTable=Ptr(table);
        base.actualQuery=Ptr(qcum);base.actualKv=Ptr(kvlen);base.hotLatent=Ptr(hot);base.hotRope=Ptr(hotRope);
        base.ringTags=Ptr(tags);base.queryPositions=Ptr(positions);base.output=Ptr(output_);
        base.workspace=Ptr(workspace_);base.tiling=Ptr(tiling_);
        serving.requestBanks=Ptr(banks);serving.requestEpochs=Ptr(epochs);serving.ringEpochs=Ptr(epochTags);
        serving.queryValid=Ptr(valid);serving.faults=Ptr(faults_);
        buffers.queryRope=Ptr(queryRope);
        buffers.queryTokenStride=queryLayout.tokenStride;buffers.queryHeadStride=queryLayout.headStride;
        buffers.ropeTokenStride=ropeLayout.tokenStride;buffers.ropeHeadStride=ropeLayout.headStride;
        buffers.headBegin=static_cast<uint32_t>(headBegin_);buffers.headCount=static_cast<uint32_t>(headCount_);
        TORCH_CHECK(recent128_single_pass::SeparateQuerySourceLayoutValid(buffers,queries_,
                        splits_>1?8:INT32_MAX),
                    "NoPack raw Q/RoPE descriptor is outside the isolated candidate source-layout contract");
        const auto stream=c10_npu::getCurrentNPUStream(device_.index());
        for(const auto &input:inputs)
            c10_npu::NPUCachingAllocator::recordStream(input.storage().data_ptr(),stream);
        for(const auto &value:{output_,faults_,workspace_,tiling_})
            c10_npu::NPUCachingAllocator::recordStream(value.storage().data_ptr(),stream);
        // Native-S1 may leave padding/unmapped rows unwritten. Preserve the
        // original native fallback's output initialization on every replay.
        if(splits_==1) output_.zero_();
        const auto result=splits_>1 ?
            QsfaBatchedKvSplitLaunchNoPack(stream.stream(),&buffers,aic_,capacity_,pools_,queries_,splits_) :
            QsfaBatchedServingLaunchNoPack(stream.stream(),&buffers,aic_,capacity_,pools_,queries_);
        TORCH_CHECK(result==0,"NoPack separate-query launch rejected");
        return output_;
    }

    pybind11::dict PlanConfiguration()const
    {
        pybind11::dict result;
        result["selected_path"]=splits_>1?"kv_split_nopack":"batched_v4_nopack";
        result["kernel_entry"]=splits_>1?recent128_single_pass::SeparateQuerySplitEntry():
            "qsfa_recent128_batched_serving_nopack";
        result["reduction_entry"]=splits_>1?ReductionEntry(head4_):"";
        result["head4_reducer_enabled"]=head4_;
        result["tag_prefetch_enabled"]=prefetch_;
        result["split_count"]=splits_;result["aic_count"]=aic_;
        result["requested_native_aic_limit"]=requestedMaxAic_;
        result["native_max_aic"]=recent128_single_pass::SeparateQueryServingMaxAic();
        result["queries"]=queries_;result["batches"]=batches_;
        result["head_begin"]=headBegin_;result["head_count"]=headCount_;
        result["workspace_bytes"]=workspaceBytes_;result["tiling_bytes"]=splits_>1?112:72;
        result["abi_version"]=3;result["buffers_bytes"]=208;
        result["direct_query_inputs"]=true;result["raw_query_strides_per_call"]=true;
        result["required_raw_query_format"]="ACL_FORMAT_ND_or_NCHW";
        result["query_pack_kernel_launches"]=0;
        result["attention_launches"]=1;result["reduction_launches"]=splits_>1?1:0;
        result["native_output_zero_init"]=splits_==1;
        result["device_validation"]="PENDING";
        return result;
    }
    at::Tensor Output()const{return output_;}
    at::Tensor Faults()const{return faults_;}
    void ResetFaults(){c10_npu::NPUGuard guard(device_);faults_.zero_();}
    std::tuple<at::Tensor,at::Tensor,at::Tensor> Partials()const
    {return {partialOutput_,partialMaximum_,partialSum_};}
private:
    c10::Device device_;
    int64_t queries_,batches_,keys_,columns_,capacity_,pools_,headBegin_,headCount_,requestedMaxAic_,workspaceBytes_;
    uint32_t splits_,aic_;
    bool head4_=false,prefetch_=false;
    at::Tensor output_,faults_,workspace_,tiling_,partialOutput_,partialMaximum_,partialSum_;
};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,module){
    module.def("configuration",&Configuration);
    pybind11::class_<Prepared,std::shared_ptr<Prepared>>(module,"BatchedKvSplitNoPackPlan")
        .def("run_direct",&Prepared::RunDirect).def("output",&Prepared::Output)
        .def("faults",&Prepared::Faults).def("reset_faults",&Prepared::ResetFaults)
        .def("configuration",&Prepared::PlanConfiguration).def("partials",&Prepared::Partials);
    module.def("prepare_direct",[](const at::Tensor &reference,int64_t batches,int64_t keys,
        int64_t columns,int64_t capacity,int64_t pools,double scale,int64_t headBegin,int64_t headCount,int64_t maxAic){
        return std::make_shared<Prepared>(reference,batches,keys,columns,capacity,pools,scale,headBegin,headCount,maxAic);
    },pybind11::arg("reference"),pybind11::arg("batches"),pybind11::arg("keys"),
       pybind11::arg("columns"),pybind11::arg("capacity"),pybind11::arg("pools"),
       pybind11::arg("scale"),pybind11::arg("head_begin"),pybind11::arg("head_count"),
       pybind11::arg("max_aic")=16);
}
