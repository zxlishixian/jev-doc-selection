#!/usr/bin/env bash
# 把服务器上跑出的小结果文件提交并推送到 GitHub，省得手动下载。在仓库根目录运行：
#   bash scripts/push_results.sh "说明"
# 只提交汇总类小文件（各模型的 eval.json / eval.md / run_info.jsonl、重排分数和 run_info、results/analysis、日志）。
# 每次生成的原始回答 generations.jsonl 较大，不提交（.gitignore 已排除）。
# 第一次用之前要配好推送凭据，见 docs/handoff.md 2026-12-07 最新一节。
set -uo pipefail
msg="${1:-Server results}"
cd "$(dirname "$0")/.."
files=()
for f in results/generations/*/eval.json results/generations/*/eval.md results/generations/*/run_info.jsonl \
         results/rerank/*/scores.jsonl results/rerank/*/run_info.json results/analysis logs/more_rankers.log logs/musique.log; do
  [ -e "$f" ] && files+=("$f")
done
if [ ${#files[@]} -eq 0 ]; then echo "nothing to push"; exit 0; fi
git add -- "${files[@]}"
if git diff --cached --quiet; then echo "no changes to commit"; exit 0; fi
git commit -q -m "$msg (from the GPU server)" || { echo "commit failed"; exit 1; }
git pull -q --rebase --autostash || { echo "pull --rebase failed: resolve, then git push"; exit 1; }
git push -q && echo "pushed: $(git log --oneline -1)" || { echo "push failed (credentials?)"; exit 1; }
