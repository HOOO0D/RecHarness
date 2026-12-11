# AutoDL 双 RTX 4090D 复现

编排端通过 LangChain `ChatOpenAI` 使用 DeepSeek 的 OpenAI Chat Completions 接口。候选修改和训练继续由原 Claude Code CLI 完成，经 DeepSeek 的 Anthropic 兼容接口调用模型。两个入口可以使用同一 DeepSeek 账户，且模型可以分别配置。

| 入口 | 地址 | 模型 |
| --- | --- | --- |
| 编排端 `--llm-provider deepseek` | `https://api.deepseek.com` | 默认 `deepseek-flash`，也可以选 `deepseek-v4-pro` |
| Claude Code CLI | `https://api.deepseek.com/anthropic` | 由 `GAGC_CLAUDE_MODEL` 指定，建议与 `ANTHROPIC_MODEL` 一致 |

DeepSeek 的 Chat Completions 思考模式在请求携带工具定义时，要求后续请求完整回传各轮的 `reasoning_content`，甚至包括未发起工具调用的轮次。标准 `ChatOpenAI` 不提取或保留这个扩展字段，无法可靠完成该协议。编排端显式发送 `thinking={"type":"disabled"}`，保留每条原始 `AIMessage`、工具调用 ID 和对应 `ToolMessage`。这项设置仅用于编排端，不配置 Claude CLI 的思考参数。将来若启用编排端思考模式，需要先验证响应解析、后续请求序列化及 LangGraph 历史压缩后的字段保留。[DeepSeek 思考模式](https://api-docs.deepseek.com/guides/thinking_mode/)、[LangChain ChatOpenAI](https://github.com/langchain-ai/langchain/blob/master/libs/partners/openai/langchain_openai/chat_models/base.py)、[Claude Code 接入](https://api-docs.deepseek.com/quick_start/agent_integrations/claude_code/)

编排端通过 `extra_body` 发送 DeepSeek 所需的 `max_tokens`，避免它被 `ChatOpenAI` 转成 `max_completion_tokens`。[Chat Completions API](https://api-docs.deepseek.com/api/create-chat-completion/)

## 安装和配置

在 AutoDL 上激活已安装 CUDA 版 PyTorch 的 Conda 环境，从 RecHarness 根目录执行。若尚未安装 Claude Code，先按官方指引安装原版 CLI 并检查 `claude --version`。安装项目的测试依赖可用 `python -m pip install -e '.[dev]'`。

```bash
conda activate <你的环境名>
claude --version
set +x
read -r -s -p 'DeepSeek API key: ' DEEPSEEK_API_KEY
printf '\n'
export DEEPSEEK_API_KEY
unset ANTHROPIC_API_KEY
export ANTHROPIC_BASE_URL='https://api.deepseek.com/anthropic'
export ANTHROPIC_AUTH_TOKEN="$DEEPSEEK_API_KEY"
export ANTHROPIC_MODEL='deepseek-flash'
export GAGC_CLAUDE_MODEL="$ANTHROPIC_MODEL"
export ANTHROPIC_DEFAULT_OPUS_MODEL="$ANTHROPIC_MODEL"
export ANTHROPIC_DEFAULT_SONNET_MODEL="$ANTHROPIC_MODEL"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$ANTHROPIC_MODEL"
export CLAUDE_CODE_SUBAGENT_MODEL="$ANTHROPIC_MODEL"
export GAGC_ENABLE_CLAUDE_BACKEND=1
```

正式运行时，若省略 `--llm-provider`，脚本仍使用 VolcEngine 和 `glm-5.2`。`--base-url` 只影响编排端。VolcEngine 编排与 DeepSeek Claude Code 也可以组合，方式是配置 VolcEngine 编排凭据并保留上面的 Claude 环境。

密钥通过进程环境传递。RecHarness 对记录的 Claude 输出和候选日志中的已知密钥值做脱敏，编排异常记录分类与 HTTP 状态，且不会把 LangSmith 密钥写进临时 Python 启动文件。这些规则不控制 Claude CLI 本身生成的诊断文件或训练程序对环境变量的主动输出。请关闭调试跟踪，避免把环境变量或第三方原始日志发布到仓库。

## API 冒烟检查

使用相同 Conda 环境运行。命令会发起真实 API 请求并产生用量，但只运行临时 Python 探针。两份探针分别核对 Conda 解释器、Slot、`CUDA_VISIBLE_DEVICES`、文件修改及执行输出。

```bash
python -m pytest -q
python -m gagc.api_smoke --live --model-id deepseek-flash --cuda-devices 0,1 --timeout 120
```

冒烟输出为逐项 JSON，并在任一检查失败时返回非零状态。包括编排端单轮、两次工具调用及后续回复、Claude 非交互 JSON、同一账户下两个 Claude 实例并发编辑和执行。没有刻意向真实 API 触发认证失败或限流，本地 Mock 会验证 `authentication`、`rate_limit`、`timeout` 分类及脱敏。正常冒烟结果不证明生产请求峰值不会受速率限制。[DeepSeek 错误码](https://api-docs.deepseek.com/quick_start/error_codes/)

如需验证 Pro，用 `--model-id deepseek-v4-pro` 重跑。若也要验证 Pro 作为候选执行模型，请重新设置 CLI 的模型变量后再运行。

## 双 GPU 正式运行

确认 API 冒烟通过，并在 `--data-dir` 指向已准备好的四类 Amazon Reviews 划分根目录，包含 `trainval/` 和 `test/`。普通轮一次提交四个候选。GPU 0 和 GPU 1 先执行候选 0 和 1，两者完成后再执行 2 和 3，训练后的验证也在相同 GPU 环境下运行。候选结果按原顺序返回，整组晋升和记账。基线及跳跃轮仍只返回一个候选。

下面的 `7200` 秒是 Trial Floor 示例，搜索总预算仍为 `43200` 秒。默认 Trial Floor 为 `10800` 秒，四候选的估计成本会占满整个搜索预算，基线有正耗时后无法再满足这组的推荐准入门槛。应根据基线耗时和正式训练耗时估计设置 `--trial-secs`。普通组的估计门槛为四倍 Trial Floor，默认每次训练或 Claude 尝试的 Timeout 为 Trial Floor 的 1.5 倍。

```bash
bash run2.sh \
  --llm-provider deepseek --model-id deepseek-flash \
  --gpus 0,1 --cold-start sasrec_perdataset \
  --prepared-data --data-dir /绝对路径/amazon-splits \
  --budget 43200 --trial-secs 7200
```

GPU ID 应与 AutoDL 容器可访问的设备一致。每轮耗时按四个候选实际记账时间求和，GPU Wave 的墙钟时间单独记录。此次适配保留现有晋升、Thompson Sampling、Experiment Skill 与 Amazon 评价协议。
