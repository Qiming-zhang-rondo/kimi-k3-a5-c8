# a51a677：候选上传缓存的Graph预热崩溃修复

错误来自本项目新加的优化，不是算子数值、容量、APC或PD协议问题。VA的`_EXTRA_CTX`是懒代理；`getattr(proxy, "capturing", None)`会调用`get_forward_context()`，dummy metadata阶段上下文未建立即断言。旧宿主fixture用了SimpleNamespace，未覆盖实际代理行为；本次补齐对应回归。

## 本次Python修复

先从已加载的`vllm.forward_context`模块读取真实`is_forward_context_available()`。明确True后才读取vendor代理；API缺失、False或探测异常时，当前lane永久保留原请求表上传，避免未知Graph上传节点让缓存签名失真。可选探测异常保护不包围实际`copy_`，真正设备上传失败仍抛出。

这只跳过无法证明安全的H2D复用优化，**不关闭Graph、APC、PD、MTP或chunked prefill**。Prefix空闲快路、S4直接IO和prefetch库独立保留。dummy阶段未建context会导致该lane后续不再复用上传，不能继续把此缓存宣传为Graph性能收益。

## 内网执行：不用重编算子

拉取`sfa-e2e-perf-2cc1723`的新hotfix提交，只更新两节点当前overlay实际使用的`framework_integration/sfa_recent128/serving_state.py`，按已有部署manifest复核来源/SHA。不要只更新payload而漏掉实际overlay；不要修改vLLM/VA官方forward-context源码。宿主测试文件用于回归，不需要安装进服务包。

复用已经完成22/22、18/18、18/18等控制的prefetch库与ABI2产物；本次无设备源码变化，不重复编库或改CANN。D本次启动进程已退出，由用户手动重新启动，内网agent不自动启停服务。P若仍运行，不为这个D启动期问题擅自停止；其已加载Python不会随磁盘文件自动热更新。

先确认D通过同一FULL_DECODE_ONLY dummy/capture阶段，再由用户发一个原请求。失败保留首次traceback；成功继续原无profiler公平压测，不在测量中加入同步诊断。启动成功不等于性能达标，22.3ms vs14.55ms回退仍待候选实际验证。

已核实精确公共源码：VA c09d3e20b9c45c80b34ae3781440d90904a44023 的`_ExtraForwardContextProxy`；vLLM ced6857afa0ea7b2e3f0846a62e1394e90f15607 的`is_forward_context_available()`只检查`_forward_context is not None`。没有猜测另一套runner私有变量。
