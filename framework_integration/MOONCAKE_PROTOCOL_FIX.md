# 当前Mooncake启动异常：先修配置，保留Recent128接入

针对回传5e800908的首个错误，已核对与现场相同的vllm-ascend commit c09d3e20b9c45c80b34ae3781440d90904a44023。失败在ensure_kv_transfer_initialized→AscendStoreConnector→MooncakeBackend构造，尚未执行替换的attention内核。

## 最小修正

恢复被删除配置的私有备份，或在独立测试目录以同版本GLM-5.3 A5 1P1D模板生成新副本。只纠正下列两项，保留实际master地址、1GiB容量、原connector列表和其他有效配置：

```json
{
  "metadata_server": "P2PHANDSHAKE",
  "protocol": "ascend"
}
```

上面的片段不是完整配置文件，不要据此丢弃master_server_address等原字段。device_name空字符串正确。mode=embedded不被这个backend读取，不能靠它切换传输模式。MOONCAKE_MASTER若存在会覆盖JSON地址，两端应指向实际同一个master；MOONCAKE_CONFIG_PATH应指向容器内实际存在的新副本。主机上改文件而容器仍读旧挂载路径，不会生效。

现场匹配的MXLLM GLM-5.3 A5 1P1D模板本来就使用ascend/P2PHANDSHAKE。此处ascend是NPU传输后端标识，不表示禁用高速网络。无需为该异常重编attention内核或升级CANN。

## 源码结论

- backend第194行明确要求protocol==ascend，rdma/tcp都会在Python层报NotImplementedError。
- from_file默认值也是ascend，不是回传报告所述rdma。
- 同commit官方配置表要求metadata_server=P2PHANDSHAKE；空字符串不符合该部署合同。
- load_from_env要求MOONCAKE_CONFIG_PATH，from_file随后直接open。因此在相同有效配置和相同connector链下，删除文件会报缺文件，并不存在自动回退defaults后成功的路径。

精确源码：[backend](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L193)、[官方配置表](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L106)。

## 内网继续执行

在实际worker环境自行核对有效的MOONCAKE_CONFIG_PATH、MOONCAKE_MASTER、backend模块文件及最终connector列表。启动模板的WITH_STORE和旧pd-only配置可能改变AscendStoreConnector是否参与；这是删除文件后health=200的待查方向，尚未证实具体是哪一项发生了变化。不要用删除配置文件或去掉Store来宣告本异常已修好。

保留原PD子connector与AscendStoreConnector，对获准的隔离测试配置修正两字段。按既有任务在授权空闲资源续跑，不操作其他服务。确认两端worker通过初始化，再跑真实P→D请求：验证原生C4 KV和BF16热尾实际导入及正常生成。health=200只说明服务就绪，不能替代PD/APC传输验收。

只回传获准脱敏的有效protocol/metadata_server、初始化是否通过、是否保持原connector链、真实PD请求/热尾校验结果和首个后续错误。完整环境、地址、路径、配置、日志与输入输出仍保留在内网。若现场源码与上述commit不一致，先在当地自行找到真实校验分支后适配，不能删掉协议检查绕过问题。

本次为源码核对与配置修正方案，尚无修正后的设备或服务结果。原Recent128部署步骤见VA_TODAY.md。
