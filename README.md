# jev-doc-selection：用 Jev 为小模型筛选文档的实验

对应计划：[docs/SpecUBench数据集评估与研究计划_2026-11-26.md](docs/SpecUBench数据集评估与研究计划_2026-11-26.md)。

**接手的人或 AI 先读 [AGENTS.md](AGENTS.md)**：里面有硬性约束、当前进度和下一步（`CLAUDE.md` 引用的是同一份内容）。

## 服务器上快速开始

仓库里只有脚本和研究文档，**不含数据集和模型权重**。clone 之后先下载数据（约 1.8 GB，121 个文件，自动按官方校验码核对）：

```bash
python3 -I scripts/download_specubench.py data/meta/specubench_tree_2026-11-28.json data/specubench
```

国内网络加 `--mirror`（走 hf-mirror.com）。下好后可以跑判定代码的自检，应输出 2,837/2,837 一致：

```bash
python3 -I scripts/answer_match.py data/specubench/Golden_utility_passage/nq/.ipynb_checkpoints/Qwen3-32B_utility_passages_answer_results-checkpoint.jsonl
```

脚本只用 Python 标准库（3.8 以上）和系统的 `curl`。

**在 Google Colab 上**：打开 [`notebooks/colab_setup.ipynb`](notebooks/colab_setup.ipynb)，菜单 代码执行程序 → 全部运行。它会自动完成上面的下载和自检；第一次用之前要先在 Colab Secrets 里添加 `GH_TOKEN`，笔记本开头有说明。

**在 JupyterLab 里一步步做**：上传 [`notebooks/server_setup_smoke_test.ipynb`](notebooks/server_setup_smoke_test.ipynb) 和仓库压缩包 `jev-doc-selection.zip`（解压后目录名为 `jev-doc-selection/`）到家目录，逐格运行。它会建 Python 环境、下载数据和 Qwen3-1.7B，再用 [`scripts/smoke_generate.py`](scripts/smoke_generate.py) 对 5 道 TriviaQA 题试一次生成和判分。

## 目录

| 目录 | 放什么 |
|---|---|
| `data/specubench/` | 从 Hugging Face 下载的 SpecUBench 原始文件，保持原来的目录结构，**只放下载的数据，不放自己写的东西**；不进 git |
| `data/meta/` | 下载用的文件清单（Hugging Face API 返回的 tree，2026-11-28） |
| `scripts/` | 自己写的脚本 |
| `results/` | 实验结果；`results/audit/` 是数据审计的结果（可由脚本重新生成的大文件不进 git） |
| `docs/` | 研究计划、交接记录 `handoff.md`（最新在前） |
| `reference/` | 以前调用 Jev API 的代码，供参考 |
| `notebooks/` | Colab 启动笔记本 |
| `logs/` | 运行日志 |

## 数据

来源：[Trustworthy-Information-Access/SpecUBench](https://huggingface.co/datasets/Trustworthy-Information-Access/SpecUBench)，Apache-2.0。

选定的范围是单跳的三个数据集，共 121 个文件、约 1.94 GB：

- `source_datasets/` 下的 `nq`、`triviaqa`、`msmarco`（不含 `.ipynb_checkpoints` 和 `logs`）；
- `Golden_utility_passage/` 下这三个数据集的全部文件（含 checkpoint）；
- `evaluation/` 下的评测脚本和 `README.md`。

**2026-11-29 已全部下好**：121 个文件，全部通过官方校验码核对（sha256 / git blob sha1）。

其中几个暂时用不到的文件：

| 文件 | 内容 |
|---|---|
| `source_datasets/nq/dev_rank.txt (1).trec`、`source_datasets/triviaqa/dev_rank.txt` | BGE-M3 的排序分数（TREC 格式）。前 200 篇已按顺序存在 `top_200_passages.jsonl` 里，取前 k 条用不到 |
| `source_datasets/{nq,triviaqa,msmarco}/union.jsonl` | 原论文分析用 |
| `source_datasets/triviaqa/triviaqa-dev-multikilt.json` | KILT 格式副本 |

**没有下载**：`2wikiqa`、`fever`、`hotpotqa`，共约 4.5 GB，计划里以后再做。

下载命令（可重复运行；已下好且大小正确的文件会跳过，最后按官方校验码核对全部文件，也可以拿来复查）：

```bash
python3 -I scripts/download_specubench.py data/meta/specubench_tree_2026-11-28.json data/specubench --mirror
```

- `--mirror` 表示从 hf-mirror.com 下载（不走代理）；去掉就从 huggingface.co 下载。
- 原来那台 Mac 的网速单连接约 0.1–0.2 MB/s，所以大文件分 8 段并行下载。
- 那台 Mac 上 Python 自带的证书库校验失败，脚本改用系统的 `curl`，没有关闭证书校验。

## 数据格式备忘

- 题目：`source_datasets/nq/nq-dev.jsonl`（2,837 题）、`source_datasets/triviaqa/triviaqa-dev.jsonl`（5,359 题），字段 `query_id`、`query`。
- 答案：`source_datasets/*/gt_answer.jsonl`，字段 `query_id`、`gt_answer`（别名列表）。
- 检索结果：`source_datasets/*/top_200_passages.jsonl`，每题 200 篇，按 BGE-M3 排名顺序；每篇有 `docid`、`title`、`text`、`wikipedia_id`，**没有检索分数**。答案字段名不统一：NQ 叫 `answers`，TriviaQA 叫 `gt_answer`。
- 有用文档标签：`Golden_utility_passage/*/golden_utility_passages/<模型>_utility_passages.jsonl`。`utility_score` 全是 1；文件里的 `gt_answer` 全是空列表（原脚本写死），答案要从 `gt_answer.jsonl` 取。NQ 的 `Llama-3.1-8B-Instruct_utility_passages.jsonl` 是空文件，Llama 的标签在 `llama31-8b-instruct_utility_passages.jsonl`。
- **标签用的是子串匹配**：`evaluation/performance_divergence_conut.py` 用 `gt_has_weight`（has_answer），规则是“给这篇文档时答对 − 不给文档时答对 > 0”。
- 完全没有有用文档的题的比例（8B–32B 四个模型）：NQ 49–58%，TriviaQA 63–78%，MS MARCO 48–53%。

## 数据审计（2026-11-29）

计划第五节的 A（时效题）、B（答案判定）、E（MS MARCO-FQA）已做完不需要 GPU 和 API 的部分，报告见 [results/audit/数据审计报告_2026-11-29.md](results/audit/数据审计报告_2026-11-29.md)。

| 脚本 | 做什么 |
|---|---|
| `scripts/answer_match.py` | 照原论文 `em_f1.py` 重写的 has_answer 和 EM（本机没有 `regex` 包）；直接运行是和官方分数对照的自检，NQ 两份文件 2,837/2,837 一致 |
| `scripts/audit_time.py` | A：规则标时效敏感题，并分层抽 200 题 |
| `scripts/audit_answers.py` | B：别名有多笼统，EM 和子串匹配的差别，并抽 200 条回答 |
| `scripts/audit_msmarco.py` | E：核对 Qwen3-32B 抽出的答案、乱码比例、前 20 篇里能找到答案的比例，并抽 100 题 |

- 三份抽查样本（`results/audit/*_sample_for_review.tsv`）里的 `claude_prelabel` 是 Claude 的预标注，不是人工核验；`human_*` 列留给人工复核。
- 样本文件已经存在时，脚本不会重写它们，重跑不会冲掉标注。

## 约定

- 下载的文件当作不可信数据：脚本只放在 `scripts/`，用 `python3 -I` 运行，路径作为参数传入，不在 `data/` 里运行任何东西。
- **Jev API 调用和 GPU 运行都需要先得到同意**，目前都没有做。
