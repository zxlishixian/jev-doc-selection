# 第 0 步结果：Qwen3-8B（2026-12-07，服务器 RTX 4090 D，vLLM 0.34）

`eval.md` 由 `scripts/evaluate_rag.py --labels-model Qwen3-8B` 在服务器上生成，用户把输出贴回 Mac 存在这里；`generations.jsonl` 留在服务器 `~/jev-doc-selection/results/generations/qwen3-8b/`。

- **复现成功**：逐篇有用标签和原论文一致率 0.997，kappa 0.985（ok_full 判法）；不给文档的准确率 0.592，原论文全部 dev 集 59.19%；原论文有有用文档的题，我们不给文档时 0 题答对，和定义一致。
- 生成 10,500 条；先试 5 题时有 3/105 条一直写到 4096 token 的上限（模型在原地绕圈），没有改设置。
- **注意**：贴回的 `eval.md` 里“Jev 阈值”表 k = 3、5 两列是旧版脚本只用了部分题算的，无效（第 0 步没有生成多篇组合）。脚本已改为这种情况下留空。
