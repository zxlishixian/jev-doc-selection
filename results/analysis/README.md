# 汇总分析（2026-12-08，按学长 12-07 的意见补做）

学长的第 1、2、3、5 点都不花钱，这里是对应的结果。第 4 点（用 DeepSeek 当排序器）要调付费 API，还没做。

| 文件 | 内容 | 怎么来的 |
|---|---|---|
| `summary_4_small_models.md` / `.json` | 四个小模型在给 1、2、3、5 篇时 7 种方法的准确率；Jev 比各方法多答对的百分点和 McNemar p；有害率 | 服务器上 `scripts/run_more_rankers.sh` 第 3 步（12-08 第二次运行，含 Qwen3-Reranker） |
| `rankers_pilot500/` | 排序对照：BGE-M3、bge-reranker-v2-m3、Qwen3-Reranker-0.6B/4B/8B、Jev 共 6 种方法 | 同上 |

Qwen3-8B 只有逐篇生成，只能比给 1 篇，见 `results/generations/qwen3-8b/eval.md`。

排序分析不用 GPU，也可以在 Mac 上重跑（SpecUBench 数据放在仓库外）：

```bash
bash -c 'RR="--reranker-scores results/rerank/bge-reranker-v2-m3/scores.jsonl"; for s in 0.6b 4b 8b; do RR="$RR --ranker q3r-$s=results/rerank/qwen3-reranker-$s/scores.jsonl"; done; python3 -I scripts/analyze_rankers.py --data ../jev_doc_selection/data/specubench $RR --out results/analysis/rankers_pilot500'
```

## 主要发现

1. **Jev 和 Qwen3-Reranker-4B/8B 打平，答题和排序都是。**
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

重排模型的用时和显存见 `results/rerank/*/run_info.json`。注意 bge-reranker 的用时由旧版脚本记录，不含加载模型的时间。
