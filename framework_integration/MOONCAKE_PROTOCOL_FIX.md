# 执行到完成：修正有效配置，再做单进程 Store 门禁

本任务接续 eaecd7e 的新错误，替代继续猜协议/端口/版本的排查。必须按下面顺序执行；某步失败就停在该步修正，不要跳过门禁拉起8个worker。仅在已授权的隔离测试资源操作；不重启其他服务、不清理其他进程、不删除配置或连接器。

## 0. 已确认的事实

报告中 protocol 已改为 ascend，但 metadata_server 仍为空，实际日志也打印 metadata_server=。上次提出的第二项修正尚未生效。本次 MXLLM/AscendStore P2PHANDSHAKE 模板要求：

```json
{
  "metadata_server": "P2PHANDSHAKE",
  "protocol": "ascend"
}
```

这是局部字段，不是完整JSON。保留实际 master_server_address、1GiB预算及其他原字段。Master地址独立保存，不能拿它替代P2PHANDSHAKE，也不为本次模板另搭Redis。现有非空的其他metadata服务配置不能被盲改，本工具会要求当地核对。

ret=-1是外层通用失败；20次Client::Create重试不是端口冲突的证明。上游v0.3.12首先执行Master ServiceReady RPC及版本检查，之后才初始化或复用TE。TCP能连上并不代表RPC/版本已通过。现场为post1，具体失败必须看本机第一条ERROR。

精确VA配置合同：[c09官方文档](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L106)。上游参考：[Client::Create](https://github.com/kvcache-ai/Mooncake/blob/v0.3.12/mooncake-store/src/client_service.cpp#L885)、[Master RPC与版本检查](https://github.com/kvcache-ai/Mooncake/blob/v0.3.12/mooncake-store/src/master_client.cpp#L416)。不要将上游tag当作本机post1二进制已匹配。

## 1. 在实际服务容器内生成新配置，不覆盖原文件

使用实际worker的Python和本次算子仓路径。先从两端私有启动脚本确认真正的MOONCAKE_CONFIG_PATH，不能猜主机文件与容器挂载是同一个。若之前删掉了文件，先从私有备份或本版本GLM-5.3 A5 1P1D模板恢复到新的测试目录，并保留实际master地址和容量。不要上传该私有文件。

下面REPO、PYTHON、MOONCAKE_CONFIG_PATH均需在当地填实际值。必须在容器内执行，不是在宿主机生成一个容器看不到的路径。

```bash
set -euo pipefail
: "${REPO:?actual repository root}" "${PYTHON:?actual worker Python}" "${MOONCAKE_CONFIG_PATH:?actual source config inside container}"
GUARD="$REPO/framework_integration/mooncake_config_guard.py"
PRIVATE_RUN=$(mktemp -d)
FIXED_STORE_CONFIG="$PRIVATE_RUN/mooncake.fixed.json"
"$PYTHON" "$GUARD" --write-fixed "$FIXED_STORE_CONFIG" | tee "$PRIVATE_RUN/repair.json"
export MOONCAKE_CONFIG_PATH="$FIXED_STORE_CONFIG"
"$PYTHON" "$GUARD" --expect-config "$FIXED_STORE_CONFIG" | tee "$PRIVATE_RUN/config-check.json"
```

要求最后退出码0、status=CONFIG_READY、metadata_server=P2PHANDSHAKE、protocol=ascend。若报BLOCKED就按errors修正，不能继续启动。已有输出会拒绝覆盖，重新使用一个新目录。工具只更改新副本的两项字段，保留原文件、地址和预算；输出不打印私有地址或路径。

若MOONCAKE_MASTER存在，它会覆盖JSON中的master地址，空环境变量也会覆盖；工具会阻止空值。根据既有真实部署在当地保留正确覆盖值或确认原本无需覆盖，不猜一个新地址。ASCEND_GLOBAL_RESOURCE_CONFIG、ASCEND_ENABLE_USE_FABRIC_MEM不得擅自清空或改成1。

## 2. 确保真正的启动进程也读取这份新文件

对P、D各自的私有测试启动脚本，在最后的环境设置/source之后、真正exec服务之前加下段。SFA_FIXED_STORE_CONFIG必须是本端容器内生成的那个实际文件，不能把示例路径原样照抄。后面不能再source或赋值覆盖它。

```bash
# 在当地填入本端FIXED_STORE_CONFIG的实际绝对路径并保留在私有脚本中。
: "${SFA_FIXED_STORE_CONFIG:?set the corrected config path in this private test launcher}"
export MOONCAKE_CONFIG_PATH="$SFA_FIXED_STORE_CONFIG"
"$PYTHON" "$REPO/framework_integration/mooncake_config_guard.py" \
  --expect-config "$SFA_FIXED_STORE_CONFIG" || exit $?
# 然后才执行原启动命令；保持原connector列表、角色、地址与端口。
```

不要只在当前交互shell中export，而让启动脚本随后又把路径改回旧文件。不要删除AscendStoreConnector来使health检查变绿。CONFIG_READY只表示这几个静态字段正确，不等于Store、设备、PD或所有参数已通过。

用相同Python在相同环境核对实际类解析，仍不启动模型：

```bash
"$PYTHON" - <<'PY'
import json
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeStoreConfig
c = MooncakeStoreConfig.load_from_env()
assert c.protocol == "ascend", "actual backend still sees wrong protocol"
assert c.metadata_server == "P2PHANDSHAKE", "actual backend still sees empty/old metadata"
assert isinstance(c.master_server_address, str) and c.master_server_address.strip(), "effective master is empty"
print(json.dumps({"status": "ACTUAL_BACKEND_CONFIG_OK", "protocol": c.protocol, "metadata_server": c.metadata_server}))
PY
```

如果本机模块结构与c09不同，在当地定位实际同义类并修正导入，保留同样断言；不能删除断言冒充通过。

## 3. 单进程客户端门禁，不先拉起8个模型worker

仅在确认已分配且空闲的卡上执行，沿用已验证的单卡可见映射；下面逻辑0必须对应该隔离映射，不可直接占其他人的物理0。没有空闲卡则先停在配置核对，不碰现有实例。

复用相同的IP/网络、master和传输环境。该版本提供官方create_scheduler_client入口，contribute_memory=False不会贡献整套KV池，先验证一次客户端初始化。它不加载模型，不替代随后worker的内存注册/PD验收。

```bash
timeout --signal=TERM --kill-after=5s 90s "$PYTHON" -u - <<'PY' > "$PRIVATE_RUN/store-client-probe.log" 2>&1
import torch
import torch_npu
from vllm.config import ParallelConfig
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend, MooncakeStoreConfig
c = MooncakeStoreConfig.load_from_env()
assert c.protocol == "ascend" and c.metadata_server == "P2PHANDSHAKE"
torch.npu.set_device(0)  # logical0 in the already authorized single-card mapping
client = MooncakeBackend.create_scheduler_client(ParallelConfig())
print("STORE_CLIENT_INITIALIZED", flush=True)
PY
```

要求退出码0并看到STORE_CLIENT_INITIALIZED。timeout缺失等普通工具问题由内网agent就地解决，例如用Python subprocess的timeout包住相同子进程；不能因此跳到整套模型。超时和非零退出均算失败，保留私有日志并进入第4步。此门禁通过后，才按既有权限和启动流程跑整套P/D一次，并验证真实请求、C4 KV和BF16热尾传输。

## 4. 若仍失败：只查首个内部错误，不再猜端口

在私有store-client-probe.log中，从第一条“Failed to create client on port”向前找第一条ERROR。保留前后40行供内网自己分析；不要仅回传最后20次重试汇总。原始日志留内网。

分支明确如下：

| 首个错误 | 当地动作 |
|---|---|
| 有Version mismatch server/client信息 | 记录实际两端版本及库来源，使用已授权且匹配的现有包/测试master；不要直接全局pip升级或重启别人的master。 |
| ServiceReady/ConnectToMaster/RPC错误 | 核对有效master地址、MOONCAKE_MASTER覆盖和该测试master真实RPC；TCP探活不作为RPC通过。 |
| metadata插件、空地址、etcd初始化 | 再核对实际构造时metadata_server是否仍为空；当前模板应P2PHANDSHAKE，不新增Redis猜配置。 |
| TransferEngine/HIXL/设备或网卡初始化错误 | 查看guard的store_setup_branch与实际是否传engine。核对已配网络环境，不擅自清空ASCEND_GLOBAL_RESOURCE_CONFIG。 |
| 明确bind/address-in-use错误 | 只定位并处理本次授权测试子进程持有的端口；没有这条证据不得归因僵尸进程，也不因猜测重启容器。 |

注意：c09共享global TE路径传host:rpc_port和engine；非空ASCEND_GLOBAL_RESOURCE_CONFIG且未启用fabric时走独立Store TE，传裸host、不传engine。上游20次自动选端口恰好来自裸host分支，因此报告声称“共享engine”与20次日志可能不一致。guard会输出分支预测；实际源码/调用值仍须当地确认，不能强行切换分支来绕过错误。

## 5. 回传清单（一次性，不用用户反复中转）

在同分支回传获准脱敏的小JSON：本次任务SHA、配置门禁退出码和报告、ACTUAL_BACKEND_CONFIG_OK是否通过、单进程probe退出码、是否看到STORE_CLIENT_INITIALIZED、实际store_setup_branch、首个错误类别及已尝试修正。全通过后补整套初始化、真实PD请求和BF16热尾校验结果。

完整配置、地址、路径、日志、库、模型和用户数据留内网。若未解决，明确停在哪一步及首个错误，不回传“健康检查200所以已恢复PD”。本轮不改attention内核、不升级CANN、不删除Store或配置；先把有效配置与真实客户端初始化闭环。
