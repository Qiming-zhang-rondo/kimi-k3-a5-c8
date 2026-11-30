# 现在只改配置：关闭两层前缀复用，保留Mooncake PD

当前438c0db报错来自AscendStore的KVpool命中2048；vLLM的APC关闭不控制它。此轮用户同意暂时关闭前缀复用隔离PD，不使用新设计、不更新runtime、不自动操作服务。

## 内网agent立即做完后停下

1. P/D两侧保持 `--no-enable-prefix-caching`（或对应false）。
2. 从两侧实际启动配置制作隔离副本：保留现有外层Multi/AscendMulti；只删除connectors中的AscendStoreConnector整项；原MooncakeConnectorV1整项、所有地址/端口/角色/engine标识/prefill/decode额外参数原样保留。不要改成另一个MooncakeConnector名字，不卸载Mooncake库、不清空共享KVpool。
3. 核对实际启动链最终引用此副本，没有上游环境变量覆盖成旧双子配置。P32/Q1024/当前可启动显存比例、D原参数、量化/Graph/MTP/TP/CP保持不动。
4. 给用户最终P/D配置路径、实际手动启动入口和小型参数差异，然后停下。**不得启动/重启/停止服务，不发curl或benchmark。**

可用配置工具（仅stdlib，无NPU导入，无服务操作）：

```bash
python framework_integration/prepare_pd_only_config.py \
  --input "$ACTUAL_ORIGINAL_CONFIG_JSON" \
  --output "$NEW_PD_ONLY_CONFIG_JSON"
```

分别对P、D实际JSON执行。支持裸kv-transfer-config JSON，以及包含dict/JSON字符串kv_transfer_config的完整engine JSON。输出必须是新文件；不覆盖原配置，不打印密钥。工具只删Store，不修改APC开关，开关仍须在实际启动链核对为false。

若连接器原名并非MooncakeConnectorV1或存在未知子项，工具会拒绝；不要为了过检查重命名/重注册，报告实际原名和已知实现路径即可，不上传私有源码/完整配置。

## Store与PD的区别

Store是额外的历史KV池/前缀复用模块；原生MooncakeConnectorV1负责P→D。审查的VA c09中，外层Multi支持只保留一个Mooncake子项，预注册arena也不依赖Store。移除Store会失去pool复用/写入功能，但不会删除Mooncake PD通道。这是隔离配置，不是完整Store/APC适配。

`consumer_is_to_load=false`只在Store子角色为consumer时阻止lookup，不能关闭P producer的lookup；`load_async=false`也不是关闭缓存命中。不要猜一个P侧disable_lookup参数。

源码依据：[Store lookup角色判断](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L616)、[原生Mooncake PD](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1914)。

## 用户启动之后的后续验证（本轮agent不执行）

现有runtime需包含b58a68a的回收修复；只读检查，缺项报告，不自行更新。compact新设计只在experimental目录，不能作为运行时替换。

用户启动后，先测试端并发1、连续不同前缀短请求，核对D READ ret0、BF16导入、各相关P worker SOURCE_RELEASE和串行收尾pending归零，再逐步加2/4/8。HTTP有输出或32槽没用满都不算闭环。失败时保留首错，不换新设计掩盖。

本轮成功只算“无本地APC、无Store复用”的PD通过；APC/Store高精度历史恢复及公平性能对比仍需后续完成。
