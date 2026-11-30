# 当前任务：旧 wheel 无 disconnect_all_peers，改为连接前注册

内网 agent 只执行 [PD_TAIL_INTEGRATION_TASK](framework_integration/PD_TAIL_INTEGRATION_TASK.md) 的当前步骤。已重写该任务，旧的刷新接口要求不再生效。

新候选在外层Multi构造前登记真实arena计划，再包装原global_te getter：保留原调用者、参数、环境和引擎，在引擎返回给Store/native调用者之前注册arena。因此Store-first和Mooncake-first都能先注册后建client，不依赖新API/重连/包升级。实际worker采用同一已注册arena，P协议和服务保持不动。

仅更新D runtime、原参数启动新worker。预检应SUPPORTED_PRECONNECT_REGISTRATION，disconnect_all_peers=false正常。验收PRECONNECT_REGISTER → CLIENT_READY strategy=before_multi_children → READ_END ret0 → tail imported，无KV-load-failure重算。

236项框架宿主检查通过、1项本地source fixture跳过，另23项arena/传输检查通过；A5实际效果仍待验证。任务给了单curl、首错标签、engine_preexisting及脱敏回传范围，不上传私有源/大日志，不让用户继续转述。
