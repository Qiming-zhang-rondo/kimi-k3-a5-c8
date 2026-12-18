# DSv4.1 Flash · 六路 W2A8 共享融合

本次 1P1D 快照使用两台 Ascend 950DT，每台八卡，CANN 9.2.3、PyTorch 2.10、vLLM 0.34.0。P 为原生 W4A8，D 为 zipahead_shared，保持 DSpark 原精度。使用 GPQA 配置，P 开 APC、D 关 APC。性能测试时双端 APC 的配置与这里不同。

## 使用 SWR 镜像

登录有访问权限的 SWR 账户后，分别在两台机器上运行。脚本按摘要拉取，模型、驱动、网卡和 HCCL 配置由宿主提供。容器使用 host 网络，需先确认机器和端口可用。

```bash
export P_ADDR="P_IP_HERE"
export D_ADDR="D_IP_HERE"
export DS_NIC="NIC_HERE"
export MODEL_DIR=/mnt/paas/models/DeepSeek-V4.1-Flash-1214
bash launch.sh p   # 只在 P
bash launch.sh d   # 只在 D
# 等两边服务各 8 个 rank 就绪后，在 P 启动本地代理
bash launch.sh rs
```

将占位符替换成实际值。仅拉取可使用 `bash launch.sh d pull` 或 `bash launch.sh p pull`。代理监听 P 节点回环地址端口 27500。每次启动输出独立的日志目录，查看 trial/p、trial/d 和 trial/rs。容器名 dsv41-p 与 dsv41-d。

镜像路径为 swr.ap-southeast-1.myhuaweicloud.com/infer-turbo/mxllm-dev。两个标签分别是 dsv41-ep8-p-3cbdc92-20261218-gpqa 和 dsv41-ep8-d-0fee543-20261218-gpqa。均通过无卡静态检查。实际评测在相同基础镜像加挂载的代码环境中运行。

## 源码恢复

在有访问权限的 mallm 仓库里检出 378f1bfda292350b21c3426f55de7e4a5fe685f8，先执行 git apply --check，再应用 mallm.patch 即恢复 D 端 0fee543 的源码树。若需 P 端 3cbdc92，在单独的源码副本上再应用 decode-to-prefill.patch。算子源码和构建入口位于 experimental/dsv41_w2a8。保留第三方许可。

build.sh 记录构建过程，依赖事先准备好的 swr-image、repo-shared 或 repo-3cbdc92（含编译产物及 pddeps、pdenv）、arena-030 和 P 端 route/v0.1.0。公开备份不含二进制包、模型、运行数据、登录凭据或实际节点地址。直接部署请用 SWR 镜像。
