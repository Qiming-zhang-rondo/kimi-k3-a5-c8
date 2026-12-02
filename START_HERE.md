# 当前：修P侧大chunk仍走旧reader

执行 [P_PREFILL_NOPACK_TASK](framework_integration/P_PREFILL_NOPACK_TASK.md)。本轮一次交付P整套：原生S1 NoPack（Q/RoPE→L1）、标签批量预取、实际核数最多32 AIC、每步路由融合、完整DSACP路由视图复用、大T外部pack融合回退。P单次attention、72B tiling、无外部归约；T<=8已验证S4/S2路径保留。

新库可选能力使旧724库仍能跑小T，但大T旧库fallback不算本轮优化生效。请先在独立构建/输出目录完成数学、空侧、Graph更新门禁，再交付P侧使用；服务仍由用户手动启停。

源码/宿主检查已完成，A5构建与P侧收益尚待返回证据。不预报TTFT降幅，也不将本次优化误称为GPQA问题已修复。
