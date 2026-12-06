# Colab 操作手册

## 连接和算力

- Colab CLI 用于第一次浏览器 OAuth、查看会话和查看额度。`colab sessions` 列出会话，`colab usage` 查看账户余额与消耗速率，`colab url -s <会话名>` 返回连接现有实例的浏览器链接。授权后，项目自动化通过 runner 编排。
- 本机 CLI 将会话名和端点绑定存放在用户配置目录。换电脑后，账号可能仍有活跃端点，但新机器没有对应的本地会话记录。先在原机器核对归属，确认协调方式后再换端。保留 OAuth 凭据、会话文件和浏览器连接链接在本机。
- 有活跃会话时复用自己的会话名。确认已回收后再申请。默认按 G4、H100、A100 顺序申请。若任务允许 L4，在 `allocate` 或 `watch --auto-recover` 中显式传入 `--gpus L4`，或把 L4 放入 `--gpus` 的候选列表。Reality View 的实验继续使用项目规定的 G4、H100、A100。遇到容量不足或 503，按 45–60 秒间隔重试，设置最大轮数。若各轮都失败，核对 OAuth、可用计算单元和目标 GPU 容量。
- 启动训练前，按模型、批量、优化器、激活和缓存估算显存。A100 有多种规格，`--high-mem` 表示 CLI 的高内存请求，要单独核对显存。远端可用 `nvidia-smi --query-gpu=name,memory.total --format=csv` 实查。
- 项目保留活跃 GPU 和热缓存，直到任务负责人明确要求释放。释放前确认目标会话、回收产物并停掉对应的本机保活。使用 runner 的 `stop` 针对指定会话操作，随后用 `colab sessions` 复查。GPU 保留期间可能继续消耗计算单元。

## 启动和保活

- 用 runner 的 `exec -c '...'` 做短检查。原始同步 `colab exec` 超过 30 秒易被 WebSocket 断线卡住。runner 在隔离子进程内调用内核，子进程以 `os._exit` 退出，并受父进程超时保护。
- 长任务用 `launch` 后台运行。每个任务使用独立的 `--pid-file`、`--log` 和 `--rc-file`。同一组标记已有记录时，runner 保留原作业。断线或启动未确认时，先核对这一组标记，再接回 `watch`。
- 用 `watch --keepalive-sec 600` 保持长作业的内核活跃。后台 CUDA 进程、HTTP 日志轮询和 `sync` 无法提供 Jupyter 执行心跳。每次内核调用前刷新代理令牌，优先复用现有内核。
- Agent 编排时同时配置 `timeout --foreground -k 5 <时长>` 和外层 `run_command` 的 `NotificationTimeoutSeconds`。监控到达切片上限时会打印字节偏移并返回 124。使用同一组标记和可选的 `--offset` 接回日志。
- 作业结束到下一次启动之间，可以持续由宿主机监督现有会话。例如在 tmux 或用户级服务里运行以下命令，每两分钟发一次隧道和内核心跳。一次性验证可加 `--once`。同一会话避免多个脚本并行执行内核操作。已有保活守护进程继续运行。

```bash
python3 colab_safe_runner.py -s "$session" keepalive --interval-sec 120
```

## 文件和恢复

- 远端执行前，核对会话存活、脚本路径、缓存和关键 import。打包源码后先校验本地文件数、大小和 SHA-256。上传后核对远端摘要，再启动正式作业。已有且验证通过的热缓存直接复用。
- 小文件用 `upload 本地路径:远端路径`。大文件用下面的脚本，它分块上传并校验远端 SHA-256。远端目标文件在核验成功后发布，失败时查看输出中的临时目录再决定清理。
- 大于 12 MiB 的下载通过 `/files/` 流式传输，正常情况下每片 16 MiB。对已写完且内容固定的文件使用 `download --resume` 继续 `.part`。如果远端对象已变化，重新下载。完成后独立比对 SHA-256。
- 训练结束后先拉回权重，再做复验或审片。检查点可用 `watch --sync-dir /content/checkpoints:runs/checkpoints` 增量取回。该选项扫描目录的直接子文件。远端先写临时名，再将完整文件原子改名。对关键检查点保留内容摘要和独立副本。
- 确认实例被回收时，`/content` 上未回传的内容可能已丢失。新实例用相同源码和数据清单恢复，先检查环境，再让作业从已验证的检查点继续。runner 的可选 `watch --auto-recover` 需要同时提供 `--local-script` 和 `--remote-script`。它会重新申请允许规格，恢复小文件并重新启动脚本。训练脚本需自己识别续训点。大检查点请用分片上传单独恢复。

```bash
timeout --foreground -k 5 1800s python3 colab_upload_large.py -s "$session" \
  ./bundle.zip /content/bundle.zip

timeout --foreground -k 5 1800s python3 colab_safe_runner.py -s "$session" download --resume \
  /content/checkpoint.pt:runs/checkpoint.pt
```

## 常见故障

| 现象 | 处理 |
| --- | --- |
| `Connection was lost` 或 124 | 先核对 PID、日志、退出码。会话仍活时，接回原作业的 `watch`。 |
| `sync` 返回 75 | 本机绑定缺失或服务端实例已消失。先查 `colab sessions`，区分换机器与回收。 |
| 训练任务已在后台，GPU 仍被回收 | 检查监控空窗和内核心跳日志。复用已回传的检查点恢复。 |
| 能看到 PID，迟迟没有退出码 | 看日志和远端进程状态。进程仍运行时继续监控。进程已退出则定位退出码缺失原因后再决定重跑。 |
| 结果文件找不到 | 核对作业是否已写完、路径是否正确和会话是否存活，再下载。 |
| CUDA OOM 或缺依赖 | 对比实际显存与预估，先减小占用或换允许的大显存规格。用目标解释器预检 import，记录运行环境。 |
| 远端摘要与本地不一致 | 先核对清单和分片传输，重新传输失败对象，再执行后续步骤。 |

相关脚本借鉴 Reality View 的交接 runner、分片传输及跨任务保活经验。本工具库的保活只做连接和短内核执行，无额外 CUDA 负载。
