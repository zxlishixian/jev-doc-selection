#!/usr/bin/env bash
# 2026-12-08 MuSiQue 多跳小规模测试的服务器部分（只用 GPU，不调用任何付费 API）。在服务器上从仓库根目录运行：
#   cd ~/jev-doc-selection && git pull && nohup bash scripts/run_musique.sh > logs/musique.log 2>&1 &
# Jev 和 DeepSeek 的分数已在 Mac 上打好，随仓库推过来（results/jev_scores/musique_pilot500_mh_v1、
# results/rerank/deepseek-flash-musique）。各步已做过的自动跳过，断了可以直接重跑。
# 0. 经 hf-mirror 下载 MuSiQue-Ans dev（30 MB），核对 sha256，转成 SpecUBench 格式；没有 BGE-M3 就下载（约 2.3 GB）
# 1. BGE-M3（稠密检索分数）、bge-reranker-v2-m3、Qwen3-Reranker 0.6B/4B/8B（原指令），4B/8B 再用多跳指令各打一次
# 2. 四个小模型生成：逐篇 + 各排序方法的前 k 篇
# 3. 评估、汇总、排序分析
# 4. 用 scripts/push_results.sh 推送小结果文件；推送失败就打包到 ~/jupyterlab/results_musique.tgz
set -euo pipefail
PY=~/venvs/jev/bin/python
PYV=~/venvs/jev-vllm/bin/python
DATA=data/musique
SCORES=results/jev_scores/musique_pilot500_mh_v1
SRC_SHA=15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "== $(date '+%F %T') 0. data"
mkdir -p $DATA
F=$DATA/musique_ans_v1.0_dev.jsonl
if [ ! -s "$F" ]; then
  curl -sSL --retry 3 -o "$F.part" "https://hf-mirror.com/datasets/dgslibisey/MuSiQue/resolve/main/musique_ans_v1.0_dev.jsonl"
  mv "$F.part" "$F"
fi
echo "$SRC_SHA  $F" | sha256sum -c -
[ -s $DATA/source_datasets/musique/top_200_passages.jsonl ] || \
  $PY -I scripts/musique_to_specubench.py --src "$F" --data $DATA
[ -d ~/models/bge-m3 ] || $PY scripts/download_model.py BAAI/bge-m3 ~/models/bge-m3

echo "== $(date '+%F %T') 1. rerank"
R=results/rerank
run_rr() {  # out kind model [instruction]
  local out=$1 kind=$2 model=$3 ins=${4:-}
  if [ -s "$out/scores.jsonl" ]; then echo "skip $out"; return; fi
  $PY scripts/rerank_passages.py --data $DATA --scores $SCORES --kind $kind --model "$model" --out "$out" \
    --batch 16 ${ins:+--instruction "$ins"}
}
run_rr $R/bge-m3-musique bi-encoder ~/models/bge-m3
run_rr $R/bge-reranker-v2-m3-musique cross-encoder ~/models/bge-reranker-v2-m3
for s in 0.6B 4B 8B; do
  l=$(echo $s | tr 'A-Z' 'a-z')
  run_rr $R/qwen3-reranker-$l-musique qwen3 ~/models/Qwen3-Reranker-$s
done
for s in 4B 8B; do
  l=$(echo $s | tr 'A-Z' 'a-z')
  run_rr $R/qwen3-reranker-$l-mh-musique qwen3 ~/models/Qwen3-Reranker-$s multihop
done
RR="--reranker-scores $R/bge-reranker-v2-m3-musique/scores.jsonl --ranker bgem3=$R/bge-m3-musique/scores.jsonl"
for l in 0.6b 4b 8b; do RR="$RR --ranker q3r-$l=$R/qwen3-reranker-$l-musique/scores.jsonl"; done
for l in 4b 8b; do RR="$RR --ranker q3r-$l-mh=$R/qwen3-reranker-$l-mh-musique/scores.jsonl"; done
RR="$RR --ranker deepseek=$R/deepseek-flash-musique/scores.jsonl"

echo "== $(date '+%F %T') 2. generate"
G=results/generations
for pair in Qwen3-0.6B:musique-qwen3-0.6b Qwen3-1.7B:musique-qwen3-1.7b Qwen3-4B:musique-qwen3-4b \
            Llama-3.2-3B-Instruct:musique-llama-3.2-3b; do
  m=${pair%%:*}; d=${pair##*:}
  $PYV scripts/generate_answers.py --model ~/models/$m --data $DATA --scores $SCORES --jobs singles,sets $RR --out $G/$d
done

echo "== $(date '+%F %T') 3. evaluate"
for d in musique-qwen3-0.6b musique-qwen3-1.7b musique-qwen3-4b musique-llama-3.2-3b; do
  $PY -I scripts/evaluate_rag.py --gen $G/$d --data $DATA --scores $SCORES $RR > /dev/null
done
mkdir -p results/analysis
$PY -I scripts/summarize_models.py $G/musique-qwen3-0.6b $G/musique-qwen3-1.7b $G/musique-qwen3-4b $G/musique-llama-3.2-3b \
  --json results/analysis/musique_summary_4_small_models.json > results/analysis/musique_summary_4_small_models.md
AR=""
for spec in jev=$SCORES/scores.jsonl deepseek=$R/deepseek-flash-musique/scores.jsonl bgem3=$R/bge-m3-musique/scores.jsonl \
            rerank=$R/bge-reranker-v2-m3-musique/scores.jsonl q3r-0.6b=$R/qwen3-reranker-0.6b-musique/scores.jsonl \
            q3r-4b=$R/qwen3-reranker-4b-musique/scores.jsonl q3r-8b=$R/qwen3-reranker-8b-musique/scores.jsonl \
            q3r-4b-mh=$R/qwen3-reranker-4b-mh-musique/scores.jsonl q3r-8b-mh=$R/qwen3-reranker-8b-mh-musique/scores.jsonl; do
  AR="$AR --ranker $spec"
done
$PY -I scripts/analyze_musique_rankers.py --data $DATA --questions $SCORES/questions.jsonl $AR \
  --out results/analysis/musique_rankers_pilot500 > /dev/null

echo "== $(date '+%F %T') 4. push to GitHub"
bash scripts/push_results.sh "MuSiQue rankers and generations" \
  || { tar czf ~/jupyterlab/results_musique.tgz results/rerank results/analysis results/generations/musique-*/eval.* logs/musique.log;
       echo "push failed; packed ~/jupyterlab/results_musique.tgz instead (download it in JupyterLab)"; }
echo "== $(date '+%F %T') ALL DONE"
