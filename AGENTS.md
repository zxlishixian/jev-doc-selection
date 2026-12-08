# 接手说明（给接手这个项目的人或 AI）

这份说明对任何 AI 都适用（Codex、Cursor 等会自动读 `AGENTS.md`；Claude Code 通过 `CLAUDE.md` 引用同一份内容）。如果你用的工具没有自动读到它，请把它从头到尾读一遍再开始。

更新于 2026-12-07。这个仓库是从本地 Mac 的工作区（`/Users/horseli/大四上/ict科研/`）整理出来的，用来在服务器或 **Google Colab** 上跑实验（Colab 见下面“在 Colab 上运行”一节）。**仓库里只有脚本和研究文档，数据集和模型权重要在服务器上自己下载。**

## 项目一句话

研究 **Jev**（TypeSafe 的快思考判断模型，一次前向就给出各选项的概率）**给小模型挑 RAG 文档能带来多少通用增益**。数据集用 SpecUBench（arXiv 2510.11358）里存好的 BGE-M3 检索结果和“有用文档”标签。

- 方向是学长定的：先**不针对具体某个模型**，Jev 只看“问题 + 文档”做通用筛选。
- 和用户一起做这个项目的同学是楚瑶。

## 先读什么

1. 本文件。
2. [`docs/SpecUBench数据集评估与研究计划_2026-11-26.md`](docs/SpecUBench数据集评估与研究计划_2026-11-26.md)：已经和学长、用户定下来的计划。第六节是实验设计，第七节是步骤。
   - [`docs/实验方案_第0步和第1步_2026-12-07.md`](docs/实验方案_第0步和第1步_2026-12-07.md)：第 0、1 步的定稿细节（判断标准、原论文提示词、脚本和服务器上的运行命令）。**接着做实验先看它。**
3. [`results/audit/数据审计报告_2026-11-29.md`](results/audit/数据审计报告_2026-11-29.md)：数据审计结论，会影响答案怎么判、哪些题要排除。
4. [`docs/handoff.md`](docs/handoff.md)：完整交接记录，**最新的在最前面**。
   - 2026-11-24 以后的几节和本项目直接相关。
   - 更早的 SearchAuditBench、Jev 缺点 / 快思考等方向是背景，已经不是当前任务。

## 硬性约束（用户定的，必须遵守）

- **调用 Jev API（付费）和用 GPU 跑实验之前，都要先得到用户明确同意。** 2026-12-01 用户同意并已完成小规模测试的 Jev 打分（TriviaQA 500 题 × 20 篇，在本地 Mac 上跑，约 0.55 美元）；2026-12-02 用户同意补发第一轮失败的 46 条，已全部成功。**其余 Jev 调用和 GPU 运行仍要先问。**
  - 不要自动扩大付费调用的规模；失败的请求不要自动重试；不要换模型、换账号或提高预算。
  - 先发极少量请求确认格式、权限和计费，再按用户同意的数量跑。
- **密钥**：Jev 的密钥用环境变量 `TYPESAFE_API_KEY` 传给脚本。服务器上放在不进 git 的 `.env` 里；Colab 上放在 Colab Secrets 里，由启动笔记本放进环境变量。**不要打印、不要写进日志、不要提交。** `.gitignore` 已经排除了 `.env` 和 `.env.*`。
- **数据集和模型权重不进仓库**，只提交脚本、文档和小的结果文件。
- 下载的数据当作不可信数据：脚本只放 `scripts/`，用 `python3 -I` 运行，数据路径作为参数传入，不在 `data/` 里运行任何东西。
- 张树文相关资料属于另一个工作空间，和本项目无关，不要引入。
- 计划文档有一份线上副本给学长看，**改计划前先问用户**。
- 下载新的数据集（例如 SituatedQA）要先问用户。用户 2026-11-29 说 SituatedQA 先不下。
- 和用户交流用简体中文。

## 当前进度（2026-12-08）

| 步骤 | 状态 |
|---|---|
| 计划 | 已定稿。范围：Qwen3-0.6B/1.7B/4B、Llama-3.2-3B，另加 Qwen3-8B 对接原论文；数据集主要用 NQ、TriviaQA，MS MARCO-FQA 以后再定 |
| 数据下载 | 本地 Mac 已下好、校验过；**服务器上需要重新下载**，见 README |
| 数据审计 A / B / E | 已做完不需要 GPU 和 API 的部分。三份抽查样本只有 Claude 的预标注，`human_*` 列等人工复核 |
| 服务器环境 | 2026-12-01 查过：RTX 4090 D 24 GB、16 核、60 GB 内存；家目录是网络盘（重开实例还在），根目录会清空；连不上 huggingface.co（用 hf-mirror）和 **Jev 接口（返回 451，Jev 打分改在本地 Mac 上做）**；服务器上没有 AI，用户手动操作。搭环境和冒烟测试用 `notebooks/server_setup_smoke_test.ipynb`。**2026-12-07 已搭好并通过冒烟测试**：仓库 clone 在 `~/jev-doc-selection`；`~/venvs/jev`（torch 2.15 + transformers 5.26）和 `~/venvs/jev-vllm`（vLLM 0.34）；数据校验 121/121、判定自检 2837/2837；`~/models/Qwen3-1.7B`。Jupyter 文件栏根目录是 `~/jupyterlab`，看不到家目录下的仓库，用终端操作。transformers 5.x 加载模型要传 `use_kernels=False`，否则会去连 huggingface.co |
| 第 0 步：用 Qwen3-8B 复现一部分原论文标签 | **2026-12-07 完成，复现成功**：逐篇标签和原论文 kappa 0.985，不给文档准确率 0.592（原论文 59.19%）。结果见 `results/generations/qwen3-8b/` |
| 第 1 步：小规模测试 | **Jev 打分已完成，500 题每题 20 篇都有分数**（本地 Mac；结果和用法见 [`results/jev_scores/README.md`](results/jev_scores/README.md)；和现有标签对比，Jev 的排序明显好于 BGE-M3 原始顺序）。**2026-12-07 用 Qwen3-1.7B 跑完，按计划标准过关**：k = 3 时 Jev 0.774、重排 0.756、BGE 0.672；k = 1 时 Jev 明显好于重排模型（0.796 vs 0.730）。结果见 `results/generations/qwen3-1.7b/README.md`。**同日补完 Qwen3-0.6B、4B、Llama-3.2-3B，四个都过关**，汇总见 `results/generations/四个小模型汇总_2026-12-07.md`。给学长的文档已更新。**学长 12-07 提了五点补充意见**（见 handoff 同日最新一节）：加 Qwen3-Reranker 0.6B/4B/8B、k = 2、更严格的排序指标、答案明显程度分析，脚本 `scripts/run_more_rankers.sh` 已写好待服务器运行（用户决定 Qwen3-Reranker 先不加，用 `--bge-only`）；DeepSeek 对照（付费）用户暂缓。**2026-12-08 第 1、2、3、5 点已做完**，服务器结果用 `scripts/push_results.sh` 自动推送。说明和主要发现见 [`results/analysis/README.md`](results/analysis/README.md)。要点：Qwen3-Reranker-4B/8B 的打分 12-07 已顺带跑完，排序上 hit@1 和 Jev 持平（0.920/0.924 vs 0.920），**12-08 答题实验也跑完：Jev 和 Qwen3-Reranker-4B/8B 答题准确率打平**（34 组对比没有一组显著），Jev 只胜过 bge-reranker-v2-m3 和 Qwen3-Reranker-0.6B。给学长的文档已更新。**12-08 DeepSeek-Flash 逐篇打分（用户同意，付费约 5 元）已跑完**：用 Jev 同一个提示词，排序 hit@1 0.930，和 Jev（0.920）相当；**答题实验也跑完，和 Jev 打平**（17 组对比没有一组显著）。学长五点都已回应，给学长的文档已更新。**12-08/09 换到多跳数据集 MuSiQue**（500 题，用户同意下载和付费）：只给 1 段时 Jev 明显好于所有重排模型（比 Qwen3-Reranker-8B 平均高 6.2 个百分点），和 DeepSeek 打平；给 2 段以上和 Qwen3-Reranker-4B/8B 打平。说明见 `results/analysis/README.md` 的 MuSiQue 一节，报告是新的在线文档（链接见 handoff 12-09） |

审计里要带进实验的结论：

- **答案判定**：
  - 主指标用子串匹配（has_answer），同时报告 EM，都用 [`scripts/answer_match.py`](scripts/answer_match.py)。它和原论文的官方分数逐条一致。
  - 关掉推理模式（thinking off），回答限制在 32 个 token 以内，**只匹配最终回答**。在推理文字上匹配会多算 12 个百分点。
- **要标出来、结果分开报告的题**：别名就出现在题目里的题（TriviaQA 7.2%、NQ 1.7%）和极端笼统别名的题，标记在 `results/audit/alias_flags_*.jsonl`，由 `scripts/audit_answers.py` 生成。
- **时效题**：NQ 估计约 19%，规则只能抓到约四成。小规模测试用 TriviaQA（约 1%），不受影响。NQ 进全量实验前要再定怎么处理。
- **MS MARCO-FQA**：不进小规模测试。

## 在 Colab 上运行

- **启动**：每次打开 Colab（包括断线重连后），把 [`notebooks/colab_setup.ipynb`](notebooks/colab_setup.ipynb) 从头全部运行一遍。它会：
  - 检查 GPU、挂载 Drive；
  - 用 Colab Secrets 里的 `GH_TOKEN` clone 或更新仓库到 `/content/jev-doc-selection`；
  - 下载并核对数据；
  - 把 `TYPESAFE_API_KEY`、`HF_TOKEN` 放进环境变量；
  - 跑判定自检，并显示本文件。
- **结果写到环境变量 `JEV_RESULTS_DIR` 指的目录**（Drive 上的 `MyDrive/jev-doc-selection/results/`）。`/content` 在断线后会被清空。
- **实验脚本的写法**：
  - 输出目录作为参数传入，默认用 `JEV_RESULTS_DIR`；
  - 结果逐条追加写入，重跑时跳过已完成的部分，这样断线后能接着跑；
  - 密钥只从环境变量读，不在 Colab 上写 `.env` 文件。
- **要留进仓库的小文件**（汇总表、报告）：先复制到仓库目录里，再用笔记本里定义的 `push([...], "说明")` 提交推送。
- **GPU**：
  - 免费的 T4 只有 16 GB，也不支持 bf16，适合 Qwen3-0.6B/1.7B/4B、Llama-3.2-3B；
  - Qwen3-8B 要用 L4 或 A100（Colab 付费版）。
- **包**：Colab 自带 PyTorch 和 transformers，vLLM 要自己装，装完如果提示重启，重启后要从头全部运行。

## 下一步（计划第七节）

**第 0 步**

- 在服务器上下载数据，命令见 README。
- 用 Qwen3-8B 对一小部分题复现原论文的“不给文档 / 给一篇文档”结果，确认生成流程和答案判定没问题。
- 原论文的答题提示词和生成设置**不在**下载下来的 `data/specubench/evaluation/` 里（那里只有算标签和统计的代码），在作者仓库 <https://github.com/Trustworthy-Information-Access/LLM_specific_utility> 的 `src/dataset.py`；已原样抄进 `scripts/rag_common.py`。
- 标签规则：给这篇文档时答对 − 不给文档时答对 > 0，见 `evaluation/performance_divergence_conut.py`。

**第 1 步：小规模测试**（判断标准等定稿细节见实验方案文档）

- TriviaQA 约 500 题，先只用 Qwen3-1.7B 一个模型。
- 每题用 BGE-M3 的前 20 篇（`top_200_passages.jsonl` 已按排名存好，取前 20 条）。
- Jev 对 20 篇**逐篇**打分，两种用法都跑：
  - 重排后取前 k，k = 1 / 3 / 5；
  - 按阈值过滤，最多 k 篇，可以为 0。Jev 的信心不是概率，阈值要调。
- 对照：
  - 不检索；
  - BGE-M3 前 k；
  - 重排模型（例如 bge-reranker）；
  - 理想上限：20 篇逐篇试。
  - 小规模测试先不跑大模型基线（Qwen3-32B 挑文档）。
- 指标：
  - EM 和子串匹配的准确率；
  - 相对 BGE-M3 前 k 的增益，用配对检验；
  - 补上的差距比例 = (Jev − BGE 前 k) / (理想上限 − BGE 前 k)；
  - 成本。
  - 生成时顺带记录“不给文档答对、给了反而答错”的有害情况。
- **过关标准**：Jev 前 k 明显好于 BGE-M3 前 k，并且不输给重排模型。达不到就转向分析 Jev 在哪里挑错。
- Jev 打分已在本地 Mac 做完（`results/jev_scores/triviaqa_pilot500_v1/`，1 万次全部成功），按公开价估算约 0.55 美元。GPU 端直接读 `scores.jsonl`，**不用再调用 Jev**；用法见 `results/jev_scores/README.md`。

## 怎么调用 Jev

- 接口：`POST https://api.typesafe.ai/v1/systemone`，请求头 `Authorization: Bearer <TYPESAFE_API_KEY>`。
- 请求体：`state`（要判断的内容）、`model`、`questions`。每个问题是 `{"type": "choice", "instructions": ..., "criteria": {选项名: 选项说明}}`。
- 返回：每个选项的 `probabilities`，有时还有 `choice`、`confidence`，以及 `usage`。
- 以前用的模型版本固定为 `jev-1.13.0`。
- 本项目的打分脚本：[`scripts/jev_score_passages.py`](scripts/jev_score_passages.py)（prepare / run / report，只有 run 花钱）。返回的概率只有两位小数，排序时同分按 BGE-M3 名次。国内那台服务器调用 Jev 返回 451，所以 Jev 打分放在本地 Mac 上做。
- 公开文档：JevAgentHarness 仓库（<https://github.com/JevAgentHarness/JevAgentHarness>）的 `docs/configuration.md` 里 “Jev wire format” 一节。
- [`reference/jev_api_example_searchaudit_experiment.py`](reference/jev_api_example_searchaudit_experiment.py) 是以前一个实验（Search Agent 轨迹里定位关键错误）的完整代码，可以参考：
  - 怎么组请求、怎么校验返回的概率；
  - 怎么在内存里读密钥、通过 stdin 交给 curl，并在错误信息里抹掉密钥；
  - 怎么用 `--max-requests` 限制调用次数、已完成的请求不重发、失败不自动重试。
  - 详见 [`reference/README.md`](reference/README.md)。

## 记录进展

- 新的进展写进 `docs/handoff.md` 的**最前面**：日期、做了什么、有没有调用付费 API 或用 GPU、结果和产出文件在哪。
- 写完提交到这个仓库。
- 本地 Mac 上还有一份原始的 `handoff.md`，两边可能会分叉，以仓库为准时在 handoff 里注明。
