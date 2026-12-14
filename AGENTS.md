# 12 月 14 日后续任务 · 接入 VA 并测服务性能

**单卡 B 版已完成 208 组配对。当前请切到 [glm/recent128-va-1214](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/tree/glm/recent128-va-1214) 分支，阅读该分支根目录 [AGENTS.md](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/blob/glm/recent128-va-1214/AGENTS.md) 和 [VA_TODAY.md](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/blob/glm/recent128-va-1214/VA_TODAY.md)。** 首次交付 `cc61e88`。在独立干净目录操作，不覆盖当前的测试结果或代码。

本轮需核对内网 VA 的实际写入和读取、接入 C4 + BF16 热环的小 T reader、确认真实回放命中并实测 TTFT、TPOT、吞吐。下方 `--b-task` 仅用于历史单算子复测，不能代替服务验证。仅使用已分配的空闲测试资源，禁止操作现有服务。

---

# GLM Recent-128 B 版验证任务

本说明适用于分支 `glm/recent128-b-overlap-1214` 的 A5 单算子验证。目标是 GLM，历史 KV 为 MXFP4，最近 128 个位置命中原始 TopK 时使用 BF16。设备内核用 Ascend C。

## 从仓库根目录执行

先运行 `npu-smi info`，核对已分配的空闲内网 950DT、容器逻辑卡号和物理卡号。复用已有 CANN、torch_npu 和 cloud_ops_turbo 环境。没有分配的空闲卡就记录阻塞，保留日志。不得清理其他进程、重启服务、修改已安装的算子或绕过空闲检查。

**单卡主任务只需下面一条命令。** 两个 0 依次是示例逻辑卡和物理卡，按实际分配替换。不要追加选项。

```bash
bash run-glm-ascendc.sh 0 0 --b-task
```

- 一次编译，依次跑 K4096、K8192。每个长度覆盖 R64、逻辑 R0，分别测试 128 个打散热命中、随机命中、连续热命中和零命中，共 16 组。固定 B1、Q4、H64、D512、TopK2048、S4。
- 每组必须有原 B 和五个候选 `Bstore_S4`、`Bearly_S4`、`Bdirect_S4`、`Bdual_S4`、`Bfull_S4`。旧提交 `77ad861` 只有基础 A/B/C 数据，不能据此验收。子目录的旧 FP8 实验不适用于本任务。
- 先核对精度和缓存字节，再用同一输入做 NPU Graph 配对计时。双流捕获失败时报告失败，保留错误信息，不能用单流、eager 或 CPU 数字代替。

**通信验证单独运行。** 仅在另外获分配同机 2 或 4 卡时执行。示例为物理卡 0 和 1，按实际分配和容器可见顺序替换。

```bash
bash run-glm-ascendc.sh tp 0,1 --b-task
```

TP 只跑 K8192，R64/R0 各两种命中。逐 rank 核验 Bcomm、Bhide、Bone。未测 TP 时明确写“通信待测”。这里测的是分片 KV 与重复 Q4 的独立 HCCL 实验，整网 TPOT、TTFT 需另测。

## 验收和交接

1. 命令退出码为 0，末行包含 `B_TASK_COMPLETE`，并且 `world` 与本次任务一致才算完成。单卡应有 208 条配对结果，多卡应有 8 条。通过只表示覆盖、精度和计时检查通过，耗时是否下降仍看实测值。
2. 保留终端 `Output` 所指目录的 `b-summary.tsv`、`k*/results.json`（多卡为 `k*/rank*/results.json`）、对应的 `summary.tsv`、`run.log` 及版本信息。失败时返回首次报错和对应日志。仅按获授权的范围分享脱敏数据。
3. 汇报分别列出长度、R、命中分布、基线和候选 pipeline P50、候选 P95、配对节省时间、胜场及 BF16 参考 L2。最先看 Bfull 对 Bdirect，再看 Bfull 对原 B。双流收益看 Bfull 对 Bearly，通信调度收益看 Bhide 对 Bcomm。正的 `median_saved_us` 表示节省时间。
4. 不要把 read 时延当作含写入的 pipeline 时延。通信与计算的实际重叠比例另需设备时间线，方法见 [README](README.md)。
