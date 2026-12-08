#!/usr/bin/env bash
# 2026-12-07 学长意见后的补充实验（只用 GPU，不调用任何付费 API）。在服务器上从仓库根目录运行：
#   cd ~/jev-doc-selection && nohup bash scripts/run_more_rankers.sh > logs/more_rankers.log 2>&1 &
# 加 --bge-only：不用 Qwen3-Reranker，只用已有的 bge-reranker-v2-m3（跳过第 1 步，第 2 步只补 k = 2 的组合）
# 1. Qwen3-Reranker 0.6B / 4B / 8B 给 500 × 20 篇打分（已打过的跳过）
# 2. 四个小模型用所有排序方法 + k = 2 生成（已生成的自动跳过）
# 3. 评估五个模型（Qwen3-8B 只有逐篇生成，只能比 k = 1）、汇总、排序分析
# 4. 用 scripts/push_results.sh 把小结果文件推送到 GitHub；推送失败就打包到 ~/jupyterlab/results_more_rankers.tgz
set -euo pipefail
PY=~/venvs/jev/bin/python
PYV=~/venvs/jev-vllm/bin/python
QWEN3=1
if [ "${1:-}" = "--bge-only" ]; then QWEN3=0; fi
RR="--reranker-scores results/rerank/bge-reranker-v2-m3/scores.jsonl"
if [ $QWEN3 = 1 ]; then
  for s in 0.6b 4b 8b; do
    RR="$RR --ranker q3r-$s=results/rerank/qwen3-reranker-$s/scores.jsonl"
  done
fi
# DeepSeek 逐篇打分在 Mac 上做（scripts/deepseek_score_passages.py），分数随仓库推过来；有就加进来
DS=results/rerank/deepseek-flash/scores.jsonl
if [ -s "$DS" ]; then RR="$RR --ranker deepseek=$DS"; fi

echo "== $(date '+%F %T') 1. rerank (Qwen3-Reranker: $QWEN3)"
for s in 0.6B 4B 8B; do
  if [ $QWEN3 = 0 ]; then break; fi
  out=results/rerank/qwen3-reranker-$(echo $s | tr 'A-Z' 'a-z')
  if [ -s "$out/scores.jsonl" ]; then echo "skip $out"; continue; fi
  $PY scripts/rerank_passages.py --kind qwen3 --model ~/models/Qwen3-Reranker-$s --out "$out" --batch 16
done

echo "== $(date '+%F %T') 2. generate"
for pair in Qwen3-0.6B:Qwen3-0.6B Qwen3-1.7B:qwen3-1.7b Qwen3-4B:Qwen3-4B Llama-3.2-3B-Instruct:Llama-3.2-3B-Instruct; do
  m=${pair%%:*}; d=${pair##*:}
  $PYV scripts/generate_answers.py --model ~/models/$m --jobs singles,sets $RR --out results/generations/$d
done

echo "== $(date '+%F %T') 3. evaluate"
for d in Qwen3-0.6B qwen3-1.7b Qwen3-4B Llama-3.2-3B-Instruct; do
  $PY -I scripts/evaluate_rag.py --gen results/generations/$d $RR > /dev/null
done
$PY -I scripts/evaluate_rag.py --gen results/generations/qwen3-8b $RR --labels-model Qwen3-8B > /dev/null
mkdir -p results/analysis
$PY -I scripts/summarize_models.py results/generations/Qwen3-0.6B results/generations/qwen3-1.7b \
  results/generations/Qwen3-4B results/generations/Llama-3.2-3B-Instruct \
  --json results/analysis/summary_4_small_models.json > results/analysis/summary_4_small_models.md
$PY -I scripts/analyze_rankers.py $RR --out results/analysis/rankers_pilot500 > /dev/null

echo "== $(date '+%F %T') 4. push to GitHub"
bash scripts/push_results.sh "More rankers / k=2 results" \
  || { tar czf ~/jupyterlab/results_more_rankers.tgz results/rerank results/analysis results/generations/*/eval.* logs/more_rankers.log;
       echo "push failed; packed ~/jupyterlab/results_more_rankers.tgz instead (download it in JupyterLab)"; }
echo "== $(date '+%F %T') ALL DONE"
