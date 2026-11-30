# 隔离重设计：小历史、整步工作区、独立PD配额

这是已可执行的**宿主合同参考**，不是已接入的框架/runtime或已编译的AscendC算子。
不修改当前ABI1、已安装reader、Prolog/Native writer、PD线协议、配置入口或服务进程。
内网当前仍只执行 `framework_integration/CONFIG_ONLY_HANDOFF.md`，由用户手动启动服务；本目录不是新的内网执行指令。

新设计把三类资源分开：

1. 每请求、每层保留128行真正已提交的BF16历史；不随prefill chunk扩大。
2. 当前step KV按**全局token预算**分配，由有明确完成依赖的执行lane复用，不能每层各留一份。
3. MTP每层另留最多S行候选，真实接受且KV已物化后提交；PD发布配额则单独预留，不绑定 `max_num_seqs`。

## 文件与实际阶段

| 文件 | 内容 | 当前状态 |
| --- | --- | --- |
| `compact_cache.py` | 源选择、lane所有权、提交/拒绝、epoch、PD/APC精确尾部参考 | 可在宿主执行；无Torch/NPU |
| `publication_credits.py` | 提前预留、异步就绪模型、订阅/ACK/原生完成与取消 | 可在宿主执行；事件为host fake |
| `test_compact_cache.py` | 大chunk旧ring对照、attention数学源等价与负对照 | 14项通过 |
| `test_publication_credits.py` | 有界配额、就绪、重用、旧ACK、多读者、取消与原生超时 | 7项通过 |
| `DESIGN.md` | 数据布局、CP/Graph/MTP/APC/PD合同与预算 | 设计完成，设备适配待做 |
| `INTEGRATION_MAP.md` | 实际公共producer/reader/bridge接线位置 | 源码已核对，不代表接入完成 |
| `PD_PUBLICATION_DESIGN.md` | 独立发布配额和真正异步复制的完整生命周期 | 调度与事件接口尚未接入 |

## 复现宿主检查

在仓库根目录执行，不访问NPU、不启动服务：

```bash
python -m unittest discover -s experimental/compact_hotring -p 'test_*.py' -v
```

21项检查使用退出码决定通过；其中attention对照使用相同的预先给定cold数值，验证新旧源选择产生相同结果。**不测试MXFP4量化算法、BF16舍入、真实激活、模型精度或设备性能。**

## 可核算的内存变化

P32、80个本rank层、全局step预算32000、MTP宽度4、一个工作lane：

- 固定历史365MiB＋候选11.40625MiB＋当前step BF16工作区35.15625MiB＝**411.5625MiB**。
- 原按每请求Q32000分配的大ring为**89.467773GiB**；按Q1024则为3.208008GiB。
- 新工作区随全局N增长，不随“请求数×最大Q×层数”增长。

这些是payload算术，不是HBM实测；不含路由、query/output scratch、额外同时存活lane、PD arena、C4缓存和allocator。独立PD配额每槽仍约11.40625MiB/80层，需单独预算。

## 进入生产实现前仍需完成

新增隔离ABI2及真实device双来源reader；Native/Prolog原始BF16 producer；CP全局映射；有真实事件依赖的工作区复用；MTP设备接受提交；APC历史恢复；PD提前准入与异步复制事件。必须一起闭环，不能把本参考模型直接替换进forward。

历史提交/候选暂存可能增加kernel或搬运，下一使用者等待事件也可能影响重叠；尚未证明没有性能回退。当前不承诺80µs、零额外launch、服务能启动或GPQA精度恢复。
