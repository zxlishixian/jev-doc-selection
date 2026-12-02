# Jev 逐篇打分结果

由 [`scripts/jev_score_passages.py`](../../scripts/jev_score_passages.py) 生成。Jev 只看“问题 + 一篇文档”，回答这篇文档能不能帮小模型答对，所以**分数和后面用哪个小模型无关，所有小模型共用同一份分数**。

## triviaqa_pilot500_v1（2026-12-01 跑，12-02 补发，都在本地 Mac 上）

- **范围**：
  - 题目：TriviaQA 500 题，按 `sha256(盐|query_id)` 排序取前 500，盐见 `manifest.json`；
  - 文档：每题取 BGE-M3 的前 20 篇；
  - 共 1 万次请求。
- **模型和提示词**：
  - 模型：`jev-1.13.0`；
  - 提示词版本：`passage_helps_v1`，原文在 `manifest.json`；
  - 两个选项：`useful`（文档含正确答案）/ `not_useful`；分数 `p_useful` 是 `useful` 的概率，只有两位小数。
- **结果：1 万次全部成功，500 道题每题 20 篇都有分数。**
  - 2026-12-01 第一轮成功 9,954 次，另外 46 次连接失败（44 次 curl 35，SSL 握手中断；2 次 curl 28，超时），按约定没有自动重发。
  - 2026-12-02 用户同意后，用 `run --retry-failed` 把这 46 次各补发一次，全部成功。`report` 对每条请求取最后一次返回。
- **费用**：返回里没有 cost 字段。按公开价（每百万输入 token 0.10 美元）估算，5,496,255 个输入 token 约 **0.55 美元**（其中补发约 2.5 万 token，约 0.003 美元），以 TypeSafe 账户实际扣费为准。

| 文件 | 内容 |
|---|---|
| `manifest.json` | 冻结的设置：模型、提示词、选题方法、数据文件校验码 |
| `questions.jsonl` | 500 道题，附审计标记（`time_level` 时效规则层级、`alias_in_question` 别名是否出现在题目里） |
| `passages.jsonl` | 每题前 20 篇的 `rank`、`docid`、`has_answer`（文档是否含金标准答案），不含原文 |
| `scores.jsonl` | **GPU 端要用的文件**：每篇一行，`query_id`、`rank`、`docid`、`has_answer`、`status`、`p_useful` |
| `attempts.jsonl` / `responses.jsonl` | 每次请求的发送记录和 Jev 原始返回（补发的 46 条各有两行，以后一行为准） |
| `summary.json` / `report.md` | 汇总 |
| `analysis_vs_labels.md` / `.json` | 和现有标签的对比（见下） |

`requests.jsonl`（请求原文，含文档内容）没有进 git，可以用 `prepare` 原样重建，`manifest.json` 里有它的校验码。两次运行的日志在 `logs/jev_score_triviaqa_pilot500_v1_*.log`。

## GPU 端怎么用这些分数

1. 从 `questions.jsonl` 取题，500 道都能用。
2. 按 `(query_id, rank)` 或 `docid` 和 `data/specubench/source_datasets/triviaqa/top_200_passages.jsonl` 的前 20 篇对上，取文档原文。
3. 两种用法：
   - **重排取前 k**：按 `p_useful` 从高到低排，同分按 BGE-M3 名次（`rank`）排，取前 k 篇（k = 1 / 3 / 5）；
   - **阈值过滤**：取 `p_useful ≥ t` 的文档，最多 k 篇，可以一篇都没有。`t` 要调。

## 和现有标签的对比（不用 GPU 的早期信号）

详见 [`triviaqa_pilot500_v1/analysis_vs_labels.md`](triviaqa_pilot500_v1/analysis_vs_labels.md)。500 题上：

| 标签 | hit@1：BGE-M3 → Jev | hit@3：BGE-M3 → Jev | 只有 Jev 第 1 篇对 / 只有 BGE-M3 对 |
|---|---|---|---|
| 文档含答案（has_answer） | 0.728 → **0.920** | 0.888 → 0.977 | 97 / 6 |
| 原论文 Qwen3-8B 的有用标签 | 0.652 → **0.860** | 0.815 → 0.921 | 40 / 3 |
| 原论文 Qwen3-14B 的有用标签 | 0.623 → **0.862** | 0.775 → 0.935 | 34 / 1 |
| 原论文 Qwen3-32B 的有用标签 | 0.661 → **0.800** | 0.844 → 0.904 | 23 / 7 |
| 原论文 Llama-3.1-8B 的有用标签 | 0.576 → **0.792** | 0.811 → 0.915 | 28 / 5 |

- **Jev 把有用文档排到前面的能力明显强于 BGE-M3 的原始顺序**，五种标签上都一样，符号检验 p 最大是 0.005（Qwen3-32B），其余都小于 0.0001。
- 补发前只用 460 题时结论相同，各项比例和 AUROC 的变化都不超过 0.022。
- has_answer 上 6 道“只有 BGE-M3 对”的题全在原来的 460 题里：2 道是 has_answer 漏判（Jev 选的文档其实也含答案），1 道有争议，3 道是 Jev 真的选错。
- **但这还不是计划里的过关标准。**
  - 这里比的是排序，还没测小模型的答题准确率；
  - 计划还要求 Jev 不输给重排模型（bge-reranker）。交叉编码器重排模型在“文档含答案”这件事上通常也很强，这一项要在 GPU 端补上。
- **阈值法的局限**：
  - 每题最高的 `p_useful` 能很好地判断“前 20 篇里有没有含答案的文档”（AUROC 0.91）；
  - 但判断“这题对某个模型有没有有用文档”时，AUROC 只有 0.43–0.47，和随机差不多。
  - 原因：有用标签还取决于模型不看文档时会不会答，而 Jev 不知道是哪个模型。
  - 所以阈值法能滤掉不含答案的文档，但**判断不了“模型本来就会、不需要文档”的题**。分析时要单独看这一点。
