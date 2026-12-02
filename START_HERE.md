# 当前紧急修复：NoPack格式门禁

代码已推`sfa-host-reduce-next`：`8e1534ace21d9cf0bdc30a1b5136bd023d3ac6cc`。本分支只同步任务，runtime取该精确源码commit。

执行 [FORMAT_GATE_FIX_TASK](framework_integration/FORMAT_GATE_FIX_TASK.md)。根因是Python `type(value) is int`误拒绝Torch-NPU 2.10返回的Format(IntEnum)。Python与C++格式策略已一起修，保留原stride/对齐/storage检查，接受ND2/NCHW0，拒绝私有格式和未知值。

**复用现有已构建的P NoPack库，不要重新编译ASC、升级CANN或重新搭环境。** 更新源码后只会按hash自动编译薄C++ bridge。用提交中的原版runner，撤销现场临时.contiguous改动；参数与原门禁相同，改新输出目录即可。实际入口必须带_nopack，失败时原始format值/类型已经自动落盘。

506项宿主检查完成：504通过、2项旧fixture跳过；10个发布blob逐项SHA核对。A5门禁仍需内网结果。用户当前D TPOT15.6ms对纯C4 14.95ms作为有效基线保留，无需重做整轮性能；之后若测现有性能，先确认实际NoPack入口。

全部P融合6b576b6保留，不拆分追加候选；内网agent自行处理普通编译/API问题。不要自动启停服务，由用户控制重启。
