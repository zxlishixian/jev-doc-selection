# 汇总分析（2026-12-08，按学长 12-07 的意见补做）

学长的第 1、2、3、5 点都不花钱，这里是对应的结果。第 4 点（用 DeepSeek 当排序器）12-08 用户同意后跑了排序打分（付费约 4.9 元）和答题实验。

| 文件 | 内容 | 怎么来的 |
|---|---|---|
| `summary_4_small_models.md` / `.json` | 四个小模型在给 1、2、3、5 篇时 8 种方法的准确率；Jev 比各方法多答对的百分点和 McNemar p；有害率 | 服务器上 `scripts/run_more_rankers.sh` 第 3 步（12-08 第三次运行，含 Qwen3-Reranker 和 DeepSeek-Flash） |
| `rankers_pilot500/` | 排序对照：BGE-M3、bge-reranker-v2-m3、Qwen3-Reranker-0.6B/4B/8B、DeepSeek-Flash、Jev 共 7 种方法 | 12-08 在 Mac 上重跑（加了 DeepSeek，命令见下） |

Qwen3-8B 只有逐篇生成，只能比给 1 篇，见 `results/generations/qwen3-8b/eval.md`。

排序分析不用 GPU，也可以在 Mac 上重跑（SpecUBench 数据放在仓库外）：

```bash
bash -c 'RR="--reranker-scores results/rerank/bge-reranker-v2-m3/scores.jsonl"; for s in 0.6b 4b 8b; do RR="$RR --ranker q3r-$s=results/rerank/qwen3-reranker-$s/scores.jsonl"; done; RR="$RR --ranker deepseek=results/rerank/deepseek-flash/scores.jsonl"; python3 -I scripts/analyze_rankers.py --data ../jev_doc_selection/data/specubench $RR --out results/analysis/rankers_pilot500'
```

## 主要发现

1. **Jev 和 Qwen3-Reranker-4B/8B 打平，答题和排序都是**（DeepSeek-Flash 也一样，见第 7 点）。
   - 答题：4 个小模型 × 给 1/2/3/5 篇共 16 组，Jev 平均只比 4B、8B 高 0.7 和 0.2 个百分点。加上 Qwen3-8B 给 1 篇，34 组配对 McNemar 检验没有一组显著，最小 p = 0.075。
   - 排序（has_answer）：hit@1 是 0.920 / 0.924，Jev 是 0.920；四套原论文有用标签上也都不显著。
2. **Jev 胜过的只是小重排模型。** 16 组里 Jev 全部高于 bge-reranker-v2-m3（0.57B，平均 +3.6）和 Qwen3-Reranker-0.6B（平均 +4.6）。新加的 k = 2 上，Jev 比 bge-reranker-v2-m3 多答对 3.0–5.8 个百分点，四个模型都显著。
3. **Jev 阈值过滤**比 Qwen3-Reranker-4B/8B 的前 k 篇平均高 1.6 和 1.1 个百分点，但重排模型没做对应的阈值过滤，这样比不公平，也没算显著性。
4. **成本**：给 1 万篇打分，
   - 一张 RTX 4090 D 上：bge-reranker 12 秒（不含加载），Qwen3-Reranker 0.6B/4B/8B 分别 49 秒、3.5 分钟、6.2 分钟（含加载），显存峰值 5.6/12.8/21.1 GB；
   - Jev：约 0.55 美元（按公开价估算），2 个并发约 85 分钟。
   - 效果打平时，在 TriviaQA 这类题上 Jev 在效果和成本上都没有胜过开源的 4B 重排模型。
5. **看 hit@3、hit@5 时各重排方法都在 0.95–0.99，拉不开**；差距主要在 hit@1。
6. **答案明显程度**：
   - Jev 排第 1 的文档有 87% 含答案原词，答案平均出现 1.8 次，25% 在标题里。Qwen3-Reranker-4B/8B 几乎相同，BGE-M3 是 69%、1.3 次、18%。
   - 有用但不含答案原词的文档（四套标签合计 838 篇），Jev 平均排第 12.9 名，和没用的文档一样靠后。所有重排模型都这样（12.1–12.8），只有 BGE-M3 不压它们（11.4 vs 11.4）。
   - 所以偏爱答案写得明显的文档，是“判断文档里有没有答案”这类方法的共性，不是 Jev 独有的。
7. **DeepSeek-Flash（学长第 4 点）和 Jev 打平，排序和答题都是。** 用和 Jev 完全相同的提示词逐篇打分（`deepseek-flash`，关推理，分数取第一个 token 的 P(useful)，见 `results/deepseek_scores/triviaqa_pilot500_flash_v2/`）：
   - has_answer 的 hit@1 是 0.930，Jev 0.920（排第 1 只 Jev 对 / 只 DeepSeek 对 = 8 / 13，p = 0.38）。四套原论文有用标签上 DeepSeek 的 hit@1 都略高于 Jev，在 Qwen3-14B 标签上显著（0 / 7，p = 0.016）。
   - 它更偏爱答案写得明显的文档：排第 1 的文档答案在标题里的占 33%（Jev 25%），答案平均出现 1.9 次（Jev 1.8）；有用但不含答案原词的文档也一样排到后面（12.6）。
   - 答题：16 组里 Jev 高 5 组、低 11 组，平均 −0.2 个百分点，没有一组显著（最小 p = 0.15）；Qwen3-8B 只给 1 篇时 DeepSeek 85.8%、Jev 86.0%（p = 1.0）。有害率（给 1 篇）6.8–14.0%，和 Jev 相同。
   - 成本：1 万次全部成功，账户余额从 19.04 元降到 14.11 元（约 4.9 元，含试跑；跑完后扣费还在陆续结算，以账单为准），按官网美元价估算约 0.74 美元（高峰时段），和 Jev 的约 0.55 美元相当；单次中位耗时 1.4 秒（Jev 0.8 秒）。

重排模型的用时和显存见 `results/rerank/*/run_info.json`。注意 bge-reranker 的用时由旧版脚本记录，不含加载模型的时间。

# MuSiQue 多跳小规模测试（2026-12-09）

TriviaQA 上各方法打平后，换到多跳数据集 MuSiQue-Ans（500 题，每题自带 20 段，2–4 段是推理需要的；2 跳 259、3 跳 151、4 跳 90）。Jev 和 DeepSeek 用多跳提示词 `passage_helps_multihop_v1`（给出最终答案或某一步需要的事实都算有用）在 Mac 上打分；其余在服务器上用 `scripts/run_musique.sh` 跑。

| 文件 | 内容 |
|---|---|
| `musique_rankers_pilot500/` | 排序对照：需要的段落是否全部排进前 k（all@k）、recall@k、最终答案段 / 中间跳段 / 干扰段的平均名次、按跳数、Jev 对各方法的配对检验 |
| `musique_summary_4_small_models.md` / `.json` | 四个小模型给 1/2/3/5 篇时各方法的答题准确率和 Jev 对各方法的 McNemar 检验。**注意：表里标“BGE-M3”的那列在 MuSiQue 上是数据集自带的段落顺序（约等于随机），真正的 BGE-M3 是“BGE-M3（稠密）”** |

## 主要发现

1. **只给 1 段时，Jev 明显好于所有重排模型，和 DeepSeek 打平。** 4 个模型上 Jev 比 Qwen3-Reranker-4B 高 3.2–6.6 个百分点、比 8B 高 5.0–7.0，16 组全部显著（最大 p = 0.017）；比 DeepSeek −2.6 到 +1.0，都不显著。
2. **原因：Jev 更会挑出给最终答案的那一段。** 排第 1 的段落是最终答案段的比例：Jev 38.0%、DeepSeek 36.0%，Qwen3-Reranker-4B / 8B 26.6% / 23.6%，bge-reranker 14.2%，BGE-M3 16.2%。重排模型更爱把第一跳的段落（和题目里的实体直接相关，但不含答案）排第 1：8B 是 67.4%，Jev 44.8%。只给 1 段时，小模型需要的是最终答案段。
3. **给 2 段以上，Jev 和 Qwen3-Reranker-4B/8B 打平**（k = 2/3/5 共 24 组对比没有一组显著），DeepSeek 略好（k = 2 时 Qwen3-4B 上 DeepSeek 显著高 4.0，k = 3 时高 3.4，p = 0.050）。排序上也一样：需要的段落全部排进前 3 的比例 Jev 39.4%、Qwen3-Reranker-4B 39.2%、8B 45.0%、DeepSeek 44.8%；Jev 对 8B 和 DeepSeek 在前 3、5 段上显著略差。
4. **Jev 明显胜过检索器和小重排模型**：BGE-M3（稠密）、bge-reranker-v2-m3、Qwen3-Reranker-0.6B，各个 k 上基本都显著。
5. **给 Qwen3-Reranker 换多跳指令反而变差**：排第 1 的是最终答案段的比例 4B 从 26.6% 降到 20.4%、8B 从 23.6% 降到 18.6%，只给 1–2 段时答题准确率也低 1–5 个百分点；给 5 段时略好。重排模型对指令不敏感，按条件判断仍是 LLM 判断器的长处。
6. **题很难，提升空间大**：不给文档几乎答不对（0.2–3.4%），20 段逐段试的理想上限 35–49%，最好的方法给 2–5 段时 20–35%。“给了文档反而答错”的比例没有意义（不给文档能答对的题只有 1–17 道）。
7. **成本**：一张 RTX 4090 D 上给 1 万段打分，BGE-M3 40 秒、bge-reranker 31 秒、Qwen3-Reranker 0.6B/4B/8B 约 1 分钟、3.3 分钟、6.4 分钟（显存峰值 13.6/10.0/19.0 GB）；Jev 约 0.59 美元，DeepSeek-Flash 约 0.34 美元（非高峰）。
