// Separate Torch bridge for the explicitly selected batched KV-split ABI2.
// The old batched_serving_bridge.cpp does not link these new exports.
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <tuple>
#include "batched_kv_split_api.h"
#include "batched_optional_capabilities.h"

namespace {
uint8_t *Ptr(const at::Tensor &value){return reinterpret_cast<uint8_t *>(value.data_ptr());}
void Check(const at::Tensor &value,c10::Device device,std::initializer_list<int64_t> shape,
           at::ScalarType type,const char *name)
{
    TORCH_CHECK(value.defined() && value.device()==device && value.scalar_type()==type &&
        value.is_contiguous() && !value.requires_grad(),name," device/dtype/contiguity mismatch");
    TORCH_CHECK(value.sizes().equals(at::IntArrayRef(shape)),name," shape mismatch");
}
pybind11::dict Configuration()
{
    pybind11::dict result;
    result["abi_version"]=QsfaBatchedKvSplitAbiVersion();
    result["buffers_bytes"]=QsfaBatchedKvSplitBuffersBytes();
    result["tiling_bytes"]=QsfaBatchedKvSplitTilingBytes();
    result["kernel_entry"]="qsfa_recent128_batched_kv_split_attention";
    result["head4_reducer_enabled"]=recent128_single_pass::BatchedReduceHead4Enabled();
    result["tag_prefetch_enabled"]=recent128_single_pass::BatchedTagPrefetchEnabled();
    result["reduction_entry"]=recent128_single_pass::BatchedReductionEntry(recent128_single_pass::BatchedReduceHead4Enabled());
    result["fallback_kernel_entry"]="qsfa_recent128_batched_serving";
    result["split_policy"]="T<=4:S4,T<=8:S2,otherwise:batched_v4";
    result["maximum_split_tasks"]=16;
    result["heads_per_group"]=64;
    result["batched_tnd"]=true;
    result["epoch_checked"]=true;
    result["sticky_device_faults"]=true;
    result["fault_reset_automatic"]=false;
    result["kv_split"]=true;
    result["partial_dtype"]="float32";
    result["attention_launches_per_split_run"]=1;
    result["reduction_launches_per_split_run"]=1;
    result["device_validation"]="PENDING";
    return result;
}

class Prepared {
public:
    Prepared(const at::Tensor &query,int64_t batches,int64_t keys,int64_t columns,
             int64_t capacity,int64_t pools,double scale)
        : device_(query.device()),queries_(query.size(0)),batches_(batches),keys_(keys),
          columns_(columns),capacity_(capacity),pools_(pools)
    {
        TORCH_CHECK(device_.type()==c10::DeviceType::PrivateUse1,"NPU query required");
        TORCH_CHECK(queries_>0 && queries_<=INT32_MAX && batches_>0 && batches_<=INT32_MAX,
                    "Invalid T/B geometry");
        Check(query,device_,{queries_,64,576},at::kBFloat16,"query");
        TORCH_CHECK(keys_>=128 && keys_<=INT32_MAX && keys_%128==0 &&
                    columns_>0 && columns_<=keys_/128,"Invalid cold pool/table width");
        TORCH_CHECK(capacity_>=128 && capacity_<=INT32_MAX && capacity_%128==0 &&
                    pools_>0 && pools_<=INT32_MAX,"Invalid hot geometry");
        TORCH_CHECK(std::isfinite(scale) && scale>0 && std::isfinite(static_cast<float>(scale)) &&
                    static_cast<float>(scale)>0,"Finite positive FP32 scale required");
        TORCH_CHECK(QsfaBatchedKvSplitAbiVersion()==2 &&
                    QsfaBatchedKvSplitBuffersBytes()==sizeof(BatchedServingBuffers) &&
                    QsfaBatchedKvSplitTilingBytes()==sizeof(recent128_single_pass::SplitTiling),
                    "Batched KV-split requires ABI2/160B and SplitTiling/112B");
        TORCH_CHECK(QsfaBatchedServingAbiVersion()==1 &&
                    QsfaBatchedServingBuffersBytes()==sizeof(BatchedServingBuffers),
                    "Explicit large-T fallback requires the unchanged batched ABI1/160B");
        splits_=keys_>=2048 ? recent128_single_pass::BatchedKvSplitCount(queries_) : 1;
        head4Reducer_=recent128_single_pass::BatchedReduceHead4Enabled();
        tagPrefetch_=recent128_single_pass::BatchedTagPrefetchEnabled();
        aic_=splits_>1 ? queries_*splits_ : std::min<int64_t>(16,queries_);
        c10_npu::NPUGuard guard(device_);
        output_=at::empty({queries_,64,512},query.options());
        faults_=at::zeros({queries_},query.options().dtype(at::kInt));
        empty_=at::empty({0},query.options().dtype(at::kFloat));
        if(splits_>1){
            const auto value=recent128_single_pass::MakeBatchedKvSplitTiling(
                queries_,batches_,keys_,columns_,splits_,static_cast<float>(scale));
            workspaceBytes_=value.splitParams.workspaceBytes;
            workspace_=at::empty({workspaceBytes_/4},query.options().dtype(at::kFloat));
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
            const auto value=recent128_single_pass::MakeBatchedServingTiling(
                queries_,batches_,keys_,columns_,aic_,static_cast<float>(scale));
            workspaceBytes_=1;
            workspace_=at::empty({1},query.options().dtype(at::kByte));
            auto host=at::empty({static_cast<int64_t>(sizeof(value))},
                at::TensorOptions().device(at::kCPU).dtype(at::kByte));
            std::memcpy(host.data_ptr(),&value,sizeof(value));
            tiling_=host.to(device_,at::kByte,false,true);
            partialOutput_=partialMaximum_=partialSum_=empty_;
        }
    }

    at::Tensor Run(const at::Tensor &query,const at::Tensor &cold,const at::Tensor &indices,
        const at::Tensor &table,const at::Tensor &qcum,const at::Tensor &kvlen,
        const at::Tensor &hot,const at::Tensor &rope,const at::Tensor &tags,
        const at::Tensor &positions,const at::Tensor &banks,const at::Tensor &epochs,
        const at::Tensor &epochTags,const at::Tensor &valid)
    {
        Check(query,device_,{queries_,64,576},at::kBFloat16,"query");
        Check(cold,device_,{keys_/128,128,1,400},at::kChar,"cold");
        Check(indices,device_,{queries_,1,2048},at::kInt,"indices");
        Check(table,device_,{batches_,columns_},at::kInt,"table");
        Check(qcum,device_,{batches_},at::kInt,"qcum");
        Check(kvlen,device_,{batches_},at::kInt,"kvlen");
        Check(hot,device_,{pools_,capacity_,512},at::kBFloat16,"hot");
        Check(rope,device_,{pools_,capacity_,64},at::kBFloat16,"rope");
        Check(tags,device_,{pools_,capacity_},at::kLong,"tags");
        Check(epochTags,device_,{pools_,capacity_},at::kLong,"epoch_tags");
        Check(positions,device_,{queries_},at::kLong,"positions");
        Check(banks,device_,{batches_},at::kInt,"request_banks");
        Check(epochs,device_,{batches_},at::kLong,"request_epochs");
        Check(valid,device_,{queries_},at::kBool,"query_valid");
        const std::initializer_list<at::Tensor> inputs={query,cold,indices,table,qcum,kvlen,
            hot,rope,tags,positions,banks,epochs,epochTags,valid};
        for(const auto &written:{output_,faults_,workspace_,tiling_}){
            const auto begin=reinterpret_cast<uintptr_t>(written.data_ptr());
            const auto end=begin+written.numel()*written.element_size();
            for(const auto &input:inputs){
                const auto left=reinterpret_cast<uintptr_t>(input.data_ptr());
                const auto right=left+input.numel()*input.element_size();
                TORCH_CHECK(right<=begin || end<=left,"Serving input/output overlap");
            }
        }
        c10_npu::NPUGuard guard(device_);
        // Split reduction overwrites EVERY T/head output, including explicit
        // zero-mass tasks. Only the original native fallback keeps its zero_.
        if(splits_==1) output_.zero_();
        BatchedServingBuffers buffers{};
        auto &base=buffers.base;
        base.query=Ptr(query);base.cold=Ptr(cold);base.indices=Ptr(indices);base.blockTable=Ptr(table);
        base.actualQuery=Ptr(qcum);base.actualKv=Ptr(kvlen);base.hotLatent=Ptr(hot);base.hotRope=Ptr(rope);
        base.ringTags=Ptr(tags);base.queryPositions=Ptr(positions);base.output=Ptr(output_);
        base.workspace=Ptr(workspace_);base.tiling=Ptr(tiling_);
        buffers.requestBanks=Ptr(banks);buffers.requestEpochs=Ptr(epochs);buffers.ringEpochs=Ptr(epochTags);
        buffers.queryValid=Ptr(valid);buffers.faults=Ptr(faults_);
        const auto stream=c10_npu::getCurrentNPUStream(device_.index());
        for(const auto &value:inputs)c10_npu::NPUCachingAllocator::recordStream(value.storage().data_ptr(),stream);
        for(const auto &value:{output_,faults_,workspace_,tiling_})
            c10_npu::NPUCachingAllocator::recordStream(value.storage().data_ptr(),stream);
        const auto result=splits_>1
            ? QsfaBatchedKvSplitLaunch(stream.stream(),&buffers,aic_,capacity_,pools_,queries_,splits_)
            : QsfaBatchedServingLaunch(stream.stream(),&buffers,aic_,capacity_,pools_,queries_);
        TORCH_CHECK(result==0,"Batched KV-split/native-fallback launch rejected");
        return output_;
    }

    pybind11::dict PlanConfiguration()const
    {
        pybind11::dict result;
        result["split_count"]=splits_;
        result["aic_count"]=aic_;
        result["selected_path"]=splits_>1 ? "kv_split" : "batched_v4";
        result["kernel_entry"]=splits_>1 ? "qsfa_recent128_batched_kv_split_attention" : "qsfa_recent128_batched_serving";
        result["reduction_entry"]=splits_>1 ? recent128_single_pass::BatchedReductionEntry(head4Reducer_) : "";
        result["head4_reducer_enabled"]=head4Reducer_;
        result["tag_prefetch_enabled"]=tagPrefetch_;
        result["queries"]=queries_;
        result["batches"]=batches_;
        result["workspace_bytes"]=workspaceBytes_;
        result["tiling_bytes"]=splits_>1 ? 112 : 72;
        result["attention_launches"]=1;
        result["reduction_launches"]=splits_>1 ? 1 : 0;
        result["fallback_reason"]=splits_>1 ? "" : keys_<2048 ? "cold_keys_below_2048" : "T_above_8";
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
    int64_t queries_,batches_,keys_,columns_,capacity_,pools_,workspaceBytes_;
    uint32_t splits_,aic_;
    bool head4Reducer_=false,tagPrefetch_=false;
    at::Tensor output_,faults_,workspace_,tiling_,empty_;
    at::Tensor partialOutput_,partialMaximum_,partialSum_;
};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,module){
    module.def("configuration",&Configuration);
    pybind11::class_<Prepared,std::shared_ptr<Prepared>>(module,"BatchedKvSplitPlan")
        .def("run",&Prepared::Run).def("output",&Prepared::Output)
        .def("faults",&Prepared::Faults).def("reset_faults",&Prepared::ResetFaults)
        .def("configuration",&Prepared::PlanConfiguration).def("partials",&Prepared::Partials);
    module.def("prepare_batched",[](const at::Tensor &query,int64_t batches,int64_t keys,
        int64_t columns,int64_t capacity,int64_t pools,double scale){
        return std::make_shared<Prepared>(query,batches,keys,columns,capacity,pools,scale);
    });
}
