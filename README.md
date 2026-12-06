# Colab GPU Toolkit

一套可跨项目复用的 Colab GPU 工具，从 Reality View 的长任务经验整理而来。支持浏览器 OAuth、GPU 分配重试、后台作业、断线续看、内核保活和大文件传输。

## 安装与授权

在 Linux 或 macOS 的仓库根目录运行。下文超时示例使用 GNU `timeout`。macOS 可安装 GNU coreutils 并把示例中的 `timeout` 换成 `gtimeout`。

```bash
bash scripts/install_colab_cli.sh
~/.local/bin/colab sessions
```

安装脚本使用 Python 3.13 和已核对接口的 Colab CLI 0.8.0。新机器用有 Colab 算力的 Google 账号完成一次浏览器 OAuth。若使用自定义 uv 工具目录，可用该工具环境的 Python 直接执行下文脚本，并用安装脚本输出的 CLI 路径查询会话。

## 快速开始

选择属于此任务的会话名。先用 `sync` 查活。只有会话不存在或确认已回收时才执行 `allocate`。

```bash
session=colab-demo
timeout --foreground -k 5 45s python3 colab_safe_runner.py -s "$session" sync

# 仅在需要新实例时执行
timeout --foreground -k 5 900s python3 colab_safe_runner.py -s "$session" \
  allocate --gpus G4,H100,A100 --max-rounds 3 --retry-sec 50
```

工具支持 G4、H100、A100 和 L4。默认按 G4、H100、A100 顺序申请。允许使用 L4 的任务可以指定 `--gpus L4`，或用 `--gpus G4,H100,A100,L4` 把它放在最后。需要精确的 A100 测试环境时使用 `--gpus A100`。`--high-mem` 请求 CLI 的高内存规格。使用前仍须核对实际 GPU 型号与显存。

运行一次远端 GPU 和传输冒烟。每次新作业使用独立标记路径，并保留该路径以便重连。

```bash
job="/content/colab-toolkit-smoke/$(date -u +%Y%m%dT%H%M%SZ)"
timeout --foreground -k 5 90s python3 colab_safe_runner.py -s "$session" launch \
  --local-script examples/smoke_job.py --remote-script /content/colab_toolkit_smoke.py \
  --pid-file "$job.pid" --log "$job.log" --rc-file "$job.rc"

timeout --foreground -k 5 3600s python3 colab_safe_runner.py -s "$session" watch \
  --pid-file "$job.pid" --log "$job.log" --rc-file "$job.rc" \
  --keepalive-sec 600 --max-watch-sec 3500

timeout --foreground -k 5 60s python3 colab_safe_runner.py -s "$session" download \
  /content/colab-toolkit-smoke/result.json:runs/smoke/result.json
```

看到 `Remote job completed with rc=0` 后立即下载结果。长任务中断后，保留原作业标记路径重新执行 `watch`。监控切片到时返回 124。实例确认回收时默认返回 75。

| 工具 | 用途 |
| --- | --- |
| `colab_safe_runner.py` | 会话检查、GPU 申请、短命令、后台作业、保活、上传下载和指定会话释放 |
| `colab_upload_large.py` | 大文件按 8 MiB 上传，远端校验 SHA-256 后原子发布 |
| `scripts/install_colab_cli.sh` | 安装 uv、Python 和 Colab CLI |
| `examples/smoke_job.py` | 验证远端 GPU 和结果回收 |

现有会话可通过 `~/.local/bin/colab url -s "$session"` 生成浏览器连接链接。接力、排错、缓存恢复与计费流程见 [Colab 操作手册](docs/colab-runbook.md)。

## 本地验证

测试使用模拟传输和本地子进程。安装 CLI 后运行：

```bash
"$(uv tool dir)/google-colab-cli/bin/python" -m unittest discover -s tests -v
```

## 许可证

[MIT](LICENSE)
