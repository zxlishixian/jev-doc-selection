# reference：以前调用 Jev API 的代码

`jev_api_example_searchaudit_experiment.py` 原样复制自本地 Mac 工作区的 `jev_searchaudit/experiment.py`。它是早先一个实验的代码：用原版 Jev 在 Search Agent 失败轨迹里定位关键错误，任务和本项目不同。**只当参考，不要直接运行。**

可以参考的地方：

| 函数 | 内容 |
|---|---|
| `build_request` | 怎么组 `state` / `model` / `questions`（`type: choice`，每个选项一条 `criteria`） |
| `validate_answer` | 怎么校验返回：选项齐全、概率在 0–1 之间且加起来等于 1、`choice` 是概率最大的选项 |
| `read_key` | 只在进程内存里读 `TYPESAFE_API_KEY`，不 source shell 文件，不打印 |
| `call_api` | 通过 stdin 把密钥交给系统 `curl`，错误信息和返回里出现的密钥替换成 `[REDACTED]`；长上下文时加请求头 `TypeSafe-Danger-Zone-Long-Context: true` |
| `run` | 未发出的请求超过 `--max-requests` 就一条都不发；已完成的请求不重发；失败不自动重试 |

注意：

- 第 25 行的 `DEFAULT_ENV` 是原来那台 Mac 上的路径，服务器上要换成自己的 `.env` 路径。`.env` 不进 git。
- 模型版本固定为 `jev-1.13.0`（第 27 行）。
