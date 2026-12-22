# dsh — Headless CLI Research Agent

`dsh` 是一个命令行形式的无头研究 Agent：接收一道题，自动搜索/抓取网页、整理证据、调用 OpenAI-compatible 模型生成答案，并把结果和轨迹交给调用方。

它最初按 Harness Bench 的 Headless Agent 协议实现，也可以在本地作为普通 CLI 使用。

## 功能

- 兼容 OpenAI-compatible `/chat/completions` 接口（默认模型 `deepseek-flash`，可用 `DSH_MODEL` 覆盖）。
- 接收 `--baseurl`、`--key`、`prompt` 固定参数，输出一组 `<hb_result>...</hb_result>` JSON。
- 自动继承 `HTTP_PROXY` / `HTTPS_PROXY` 与临时 CA 配置（`SSL_CERT_FILE`、`REQUESTS_CA_BUNDLE`、`CURL_CA_BUNDLE` 等）。
- 自动下载并内联图片附件，支持文本、CSV、JSON、DOCX、XLSX、PPTX、PDF 等文件内容提取。
- 联网检索：并行搜索、网页抓取、网页正文压缩、PDF 公告检索与关键字段截取。
- 支持写出文件并登记 `outputs`，生成逐行 JSONL 轨迹并自动脱敏凭据。

## 快速开始

要求 Python 3.10+。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

设置模型密钥（不要写进代码）：

```powershell
$env:DEEPSEEK_API_KEY = "sk-你的密钥"
```

直接运行：

```powershell
python dsh.py --baseurl "https://api.deepseek.com" --key $env:DEEPSEEK_API_KEY prompt "查一下北京中轴线是哪一年列入世界遗产名录的，名录编号是多少？"
```

也可以配合 Harness Bench Runner 使用：

```powershell
python dsh.py --baseurl "<平台下发的模型地址>" --key "<临时凭据>" prompt "<完整提示词>"
```

## 打包为 exe

```powershell
pip install pyinstaller
python -m PyInstaller --noconfirm --clean dsh.spec
```

生成文件在 `dist/dsh.exe`。

## 环境变量

| 变量 | 说明 |
|---|---|
| `DSH_MODEL` | 覆盖模型名，默认 `deepseek-flash` |
| `DSH_FAST` | 设为 `0` 时关闭低 Token 快速路径，使用通用 Agent 流程；默认 `1` |
| `DSH_FAST_PLAN` | 设为 `1` 时在快速路径中启用模型规划查询 |
| `DSH_SERVER_FIRST` | 设为 `1` 时优先尝试平台服务端联网搜索工具 |
| `FIRECRAWL_API_KEY` | 可选，网页抓取备用服务密钥 |
| `HTTP_PROXY` / `HTTPS_PROXY` | 标准代理配置，会自动继承 |
| `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` | 自定义 CA 证书位置 |

## 说明

本项目最初针对 WebSearch Bench 的低 Token 场景做了检索流程优化：快速路径会使用确定性的查询模板、证据压缩和摘要生成来减少模型调用次数。若要作为完全通用的 Agent 使用，可设置：

```powershell
$env:DSH_FAST = "0"
```

通用模式会把搜索、抓取和工具调用交给模型自行规划，Token 消耗和耗时通常会更高。

## License

未指定 License；使用或分发前请自行确认。