# 修复NoPack格式门禁：复用已编译的P库

## 已定位的代码问题

主分支8a9feca报告P新库已构建、全部能力值已确认，但首个b1_q4门禁因`query_requires_nd_format`选回packed路径。这是执行前的选路失败，不是新kernel的数值失败。

直接代码缺陷是Python使用`type(format_value) is int`。官方Torch-NPU 2.10的`get_npu_format()`包装层返回`Format(IntEnum)`，即使值是合法ND=2也被错误拒绝。报告没有记录实际返回值，不能把本机具体值猜成NCHW=0；新版runner会同时保留返回值与真实类型。

本轮一起修复：

- Python接受排除bool的int子类，再归一化为整数；只放行ND=2或NCHW=0。
- C++薄bridge也明确接受ND/NCHW普通线性存储。三维NCHW仅在storage shape前补1，不重排数据；原feature stride、行步长、对齐、storage span和输出不重叠检查保留。
- NZ=29、NC1HWC0=3、其他未确认格式、字符串/浮点/布尔值、探针失败继续拒绝或明确回退。**不是仅凭`is_contiguous()`放行**。
- runner在检查实际入口前先保存Q/RoPE的格式原值、类型、shape/stride/offset、逻辑连续性和选路信息。即使第一例失败，results.json也保留诊断。
- runner继续使用同一固定merged storage中的Q/RoPE视图；不在调用内插入`.contiguous()`，避免新增拷贝、分配或Graph回放读旧数据。

源合同已核实：[官方Format枚举与包装](https://github.com/Ascend/pytorch/blob/304cdca09979f491610628ac3099ccdf6994f8e2/torch_npu/npu/_format.py)、[普通存储shape](https://github.com/Ascend/pytorch/blob/304cdca09979f491610628ac3099ccdf6994f8e2/torch_npu/csrc/framework/FormatHelper.cpp)、[base格式仅修改描述符](https://github.com/Ascend/pytorch/blob/304cdca09979f491610628ac3099ccdf6994f8e2/torch_npu/csrc/aten/common/FormatCastHelper.cpp)。

## 内网一次执行

更新至本轮`sfa-host-reduce-next`源码，保留已成功构建的`/tmp/hot128_serving/reader-build-p-nopack/libqsfa_recent128_direct.so`。

**无需重新编译ASC、升级CANN或重建算子包。** 本次只改Python和薄C++ bridge；loader按源文件/头文件hash自动编译新的bridge，放在匹配环境中完成即可。不要覆盖工作服务库或清空现有缓存。

撤销现场临时`.contiguous()` runner改法，用本次提交原版runner。先沿用原命令和一个全新输出目录：

```bash
SFA_RECENT128_DIRECT_QUERY=1 python experimental/single_pass/run_batched_smoke.py \
  --library-dir /tmp/hot128_serving/reader-build-p-nopack \
  --kernel batched_kv_split4 --heads 64 --keys 4096 \
  --graph --poison-invalid-topk \
  --require-direct-query --require-large-t-direct-query \
  --case b1_q4 --case b1_q32 --case b1_q128 --case b8_q4 \
  --output /tmp/p-nopack-format-fixed-check
```

实际local H为128时使用`--heads 128`；保持已有SDK、ninja和Torch扩展缓存环境。已有P优化整包及启用开关不变，见[P_PREFILL_NOPACK_TASK](P_PREFILL_NOPACK_TASK.md)。常规编译或API问题由内网agent在原环境自行修复，保存最小diff及原始错误，不逐项让用户中转。

门禁要求实际`direct_query=true`，小T入口为`qsfa_recent128_batched_kv_split_attention_nopack`；大T入口为`qsfa_recent128_batched_serving_nopack`且`reduction_launches=0`。数学、fault和固定地址Graph输入变更检查全部通过后，才准备服务overlay给用户手动重启。不自动启停P/D，不重新要求一整轮性能测试。

若仍失败，只回传失败case的`query_inputs`、`reader_entry_not_replay_evidence`和traceback；这些字段已自动落盘，无需让用户执行额外探针或上传整份trace。

## 关于已有D侧结果

用户当前给出的D侧TPOT为15.6ms，纯C4为14.95ms：差0.65ms，约4.35%。这是现用部署的有效实测基线，本次修格式门禁不否定这组数据。

但不能仅凭开关已设1就宣称NoPack已实际运行。完整kernel名能区分：packed名称没有`_nopack`后缀；直接路径带该后缀。按旧名称前缀搜索会同时匹配两者，因此应查看完整名称和`last_call_metadata`，不以74.80us这个耗时判断选路。若旧trace只返回了缩略名称，则结论仍待确认。

宿主检查是代码回归，不等于修复后A5数学/Graph已通过，也不预报新的TPOT。
