# MC-VLN 视觉模型评测

给定一条导航指令和当前第一人称画面，模型选择一个动作。Minecraft 执行动作后返回新画面，循环到模型停止或达到决策上限。命令行每次评测一条路线。

支持能接收图像的 OpenAI 兼容 Chat Completions 接口。HTTP 客户端仅依赖 Python 标准库。其他协议可通过下文的 Python 函数接入，沿用相同的动作校验与计分规则。

## 1. 离线检查

在项目根目录运行，使用 Python 3.10 或更高版本。离线单测无需数据集、游戏、密钥或网络。已有 Pillow 时可跳过安装。

```bash
python -m pip install "Pillow>=9.1"
python -B -m unittest discover -s mcvln/api_eval -t . -v
```

实际样本来自本机的 [MC-VLN 数据集](../dataset/README.md)。仓库不附带采集数据。把下方 `episode_000001` 替换成 `dataset/index.jsonl` 中已有的 `episode_id`。每次使用全新的输出目录，放在数据集以外。示例中的 `api_runs/` 已在仓库根目录的 Git 忽略列表内。

```bash
python -B -m mcvln.api_eval --dataset dataset --episode episode_000001 --mock --replay --out api_runs/replay-01
```

回放只读采集的首帧，返回模拟动作，不执行游戏步。打开 `api_runs/replay-01/summary.json`，应看到 `ending="replay"`、`calls=1`、`sim_steps=0` 和 `scored=false`。

## 2. 运行闭环

实时运行需要可用的 [MineStudio 渲染环境](../capture/README.md) 和样本对应的世界存档。请在已配置渲染环境的机器上执行。使用无显示器的 Linux 环境时，可在以下命令前加 `xvfb-run -a`。

先试一次离线控制。去掉 `--replay` 后会启动游戏。下方模拟动作依次为前进 5 步、右转 90°、停止，预期共执行 14 个游戏步。

```bash
python -B -m mcvln.api_eval --episode episode_000001 --mock --max-calls 3 --out api_runs/mock-01
```

### 配置视觉模型

| 设置 | 用途 |
| --- | --- |
| `MCVLN_API_URL` | 完整的接口地址，以 `/chat/completions` 结尾。使用 HTTPS，回环地址也可以使用 HTTP。地址不可含用户名、密码、查询参数或片段 |
| `MCVLN_API_KEY` | Bearer 密钥。仅在访问本机回环服务时可省略。用当前进程的环境变量提供，程序不自动读取配置文件 |
| `--model` | 服务提供的视觉模型标识，例如 `your-vision-model` |
| `--max-calls` | 每条路线的最大决策次数，默认 1。遇到 `stop` 立即结束 |
| `--timeout` | 单次 HTTP 连接及读写的超时秒数，默认 90，可设为大于 0、至多 600 |

下面的 Bash 示例使用占位地址和模型名。替换为自己的配置，按提示输入密钥。请勿把密钥写进代码、命令参数或 Git。模型服务会收到该样本的图像和指令，真实调用可能产生费用。

```bash
export MCVLN_API_URL='https://example.invalid/v1/chat/completions'
read -rsp 'API key: ' MCVLN_API_KEY
echo
export MCVLN_API_KEY
python -B -m mcvln.api_eval --episode episode_000001 --model your-vision-model --max-calls 1 --out api_runs/probe-01
```

先确认 `decisions.jsonl` 有一条符合要求的动作，再在同一终端运行多步评测。这里以 32 次为例，按任务自行调整。

```bash
python -B -m mcvln.api_eval --episode episode_000001 --model your-vision-model --max-calls 32 --out api_runs/eval-01
unset MCVLN_API_KEY
```

### 输入与输出格式

每次发送一张当前 JPEG、完整导航指令和最近 12 个已执行动作。指令与历史编码在文本部分，图像通过 `image_url` 的 JPEG data URL 传递。参考路径、目标坐标、实际位姿和专家动作保留在评测端。

模型应在 `choices[0].message.content` 中返回一个 JSON 字符串。字符串内容如下，避免附加解释或 Markdown。

```json
{"action":"forward","ticks":5}
```

| action | ticks | 含义 |
| --- | --- | --- |
| `forward` | 1–25 | 向前移动指定的游戏步数 |
| `left` 或 `right` | 1–9 | 每个游戏步转向 10° |
| `stop` | 0 | 在当前位置结束 |

无效动作、HTTP 错误、超时将结束本次运行。客户端不自动重试或跟随重定向。请求超时后请先核对服务端用量。

## 3. 读结果

| 文件 | 内容 |
| --- | --- |
| `summary.json` | 决策数、游戏步数、终止原因、终点距离、累计用量、是否计分以及成功标志 |
| `decisions.jsonl` | 每次模型决策的动作、步数、耗时、用量与对应帧 |
| `trajectory.jsonl` | 初始位置和逐游戏步的实际位置、朝向与控制量 |
| `step_*.jpg`、`final.jpg` | 每次决策前的画面与最后一帧 |

真实多步任务在模型主动停止且三维终点距离不超过 0.75 格时记为成功。往返任务还须先到达折返点。达到决策上限而未停止计为失败。模拟、回放、单次试通和运行错误不计分，`success` 为 `null`。服务未报告的 token 数以 0 填充。输出含样本数据，请保留在本地。

## 4. 其他模型协议

可使用 Python 回调替换 HTTP 客户端。下面的离线示例在第一帧返回模拟停止动作。在项目根目录运行，需已准备对应样本。

```python
from mcvln.api_eval import server

def decide(observation):
    return {
        "id": observation["id"], "step": observation["step"],
        "model": observation["model"], "mock": True,
        "action": "stop", "ticks": 0, "elapsed_ms": 0, "usage": {},
    }

args = server.parse_args([
    "--episode", "episode_000001", "--model", "demo", "--mock", "--replay",
    "--out", "api_runs/adapter-01",
])
print(server.evaluate(args, decide))
```

回调接收 `id`、`step`、`model`、`instruction`、`history` 和 `jpeg`（纯 Base64）。前三项原样返回，`mock` 必须与运行模式一致。接入真实服务时移除 `--mock` 与 `--replay`，设置 `mock=False` 和决策上限，填写耗时及服务提供的 `prompt_tokens`、`completion_tokens`。

需要独立控制进程时，可运行 `python -m mcvln.api_eval.server` 并传入相同的样本、模型、预算和输出参数。每轮从标准输出读取以 `MCVLN ` 开头的一行观察 JSON，将上述回复作为单行 JSON 写入标准输入并刷新。结束标志为 `MCVLN_RESULT ` 和摘要 JSON。每条回复连同换行不得超过 16 KiB。
