# 当前：P侧融合整包，一次拉取完成构建和验证

实现已推 `sfa-host-reduce-next`，精确commit：`6b576b628032468e413d672f8bd855e6f823eb70`。

执行 [P_PREFILL_NOPACK_TASK](framework_integration/P_PREFILL_NOPACK_TASK.md)。本分支此次仅同步交接说明和宿主证据，**工作runtime在上述源码commit，不能只拉本分支就当优化接入**。

本轮一起交付：
- P大T原生S1 NoPack，Q/RoPE直接搬入既有L1，取消外部pack；
- 新P入口启用已有标签预取，按实际硬件最多32 AIC；单次attention，无外部reduce；
- 完整DSACP分片直接使用缓存路由视图，取消每层4次route copy；尾分片继续补齐；
- 同时启用每步路由融合，大T形状的外部pack仅作不支持直接读取时的融合fallback；
- 保留小T/D已验证S4/S2，保留APC/PD/Graph/MTP/chunk生命周期和缓存布局。

一次取得这份匹配的源码、Python与构建选项：
```bash
git fetch origin sfa-host-reduce-next
git worktree add --detach /tmp/qsfa-p-nopack-src-6b576b6 6b576b628032468e413d672f8bd855e6f823eb70
```
目录已存在时检查HEAD后复用，不覆盖现有工作目录。进入该目录按任务文档独立构建并跑完整门禁；内网agent自行处理常规构建问题、保存最小错误/diff，避免反复让用户中转。通过后准备P overlay和新library_dir供用户一次手动重启，不自动停止服务。D无需为这轮P优化反复重启。

499项宿主回归完成（497通过、2项旧fixture跳过），另1项实际Head4 VF检查通过；23个发布Git blob逐项匹配本地SHA。新P的A5编译、设备数学/Graph及TTFT收益尚待结果，不能宣称已达到纯C4性能。

BF16 ring写入仍是独立有序调用；S1 mask/多head组输出拼接仍保留，不把它们冒称已融合。新的性能修复不是GPQA问题已解决的证据。
