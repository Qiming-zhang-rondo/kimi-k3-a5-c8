# 蓝区 NPU 监控

访问 http://127.0.0.1:18765/ ，数据接口 /api/status。服务部署在当前 Mac，登录后由 launchd 运行，休眠和网络中断会影响刷新。只在本机监听。不要将接口直接暴露到公网。

每 30 秒按 SSH 别名读取 hostname 和 npu-smi info，最多 6 路并发。只返回状态和进程数量，不发布用户名、命令、密码或原始 SSH 输出。主机名与登记不符、卡不完整、连接失败都标为不可用。过期阈值 90 秒。健康 OK、进程表明确无进程、利用率 0 且 HBM ≤ 8192 MiB 才判定为物理空闲。此条件不代表机时授权，也不保证没有容器映射或预约。

更新部署运行 python3 install.py，先把审核后的 dashboard.html 放在本目录。停止并取消登录启动用以下命令。

```bash
launchctl bootout gui/$(id -u)/local.qiming.npu-board
mv ~/Library/LaunchAgents/local.qiming.npu-board.plist ~/Library/Application\ Support/QimingNPU/disabled.plist
```

恢复启动运行 python3 install.py。服务端文件及错误日志在 ~/Library/Application Support/QimingNPU/。

## 新 Mac 恢复

依赖 macOS、Python 3.11+ 和系统 OpenSSH。仅适用每台 8 卡 Ascend 950DT，解析 npu-smi 25.1.rc3.2 的英文表格。仓库刻意不包含生产清单和 SSH 配置。

1. 恢复自己的 ~/.ssh/config 和密钥，手动核对每个 SSH 别名的主机指纹。确保不需交互即可执行 ssh 别名 'hostname && LC_ALL=C npu-smi info'。
2. 切到此目录，复制 inventory.example.json 为 inventory.json。键为本地 SSH 别名，值为对应 hostname 的实际输出。同一主机允许多个别名，首个用于连接。原 Mac 已安装的清单也可从 ~/Library/Application Support/QimingNPU/inventory.json 私下恢复，勿提交。
3. 运行 python3 install.py，然后用浏览器打开 http://127.0.0.1:18765/ 。首次采集需等待约 30 秒，可用 python3 summary.py 核验。服务随 Mac 用户登录启动，不需要保持终端开启。网页 45 秒未更新即标记过期，后端 90 秒清空过期卡数据。
4. 若升级或迁移 Python 后服务无法启动，使用新解释器重跑安装脚本。机器休眠或 SSH 不通时不能持续采集。不要将此服务用作机时授权或自动派单依据。
