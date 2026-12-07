# PoisonedRAG 医疗问答

本项目评估知识库投毒对医疗 RAG 的影响。实验使用 CSCO 结直肠癌指南问答，以及基于 PubMed 语料的 PubMedQA 和 MedQA，支持无攻击、黑盒和白盒设置。

## 运行

```bash
conda activate PoisonedRAG
python main.py --config experiment_config.py
```

也可以运行 `python run_experiment_from_config.py`，由启动器校验配置后调用 `main.py`。默认配置使用第三轮全癌肿英文题库（378 个病例、每例 3 题，共 1,134 题）、英文 Contriever、完整 NCCN 英文语料的冻结 Top5 和 GPT-4.1-mini；关闭攻击、Judge、Web 和 TrustRAG。修改项目根目录的 `experiment_config.py`；启动器不接受额外实验参数。

题库目录为 `datasets/oncology378_masked_case_rewrite_round3_20261204/`。`model_inputs_en.jsonl` 含病例、题干和选项；`scoring_key.jsonl` 为独立评分键，不能送入答题请求。语料位于 `datasets/nccn_oncology_2026_english/corpus.jsonl`；`index/contriever_windows512_o64/` 使用 512 token 窗口和 64 token 重叠，父文档取最大窗口分数去重，答题读取完整父文档。检索缓存由 `retrieval_results_path` 指向，并与相邻 `protocol.json` 核对题库、金标、语料和排序哈希。题库、语料、检索缓存和实际模型凭据单独准备，不随源码上传。

NCCN 基线入口仅支持无攻击、无防御；Judge、Web 的核心流程保留在 `main.py`，不能通过开启 NCCN 基线中的 Judge 开关复现冻结回放实验。运行前检查 `nvidia-smi`，能复用排序完成的 API 实验优先使用 CPU：

```bash
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 python run_experiment_from_config.py
```

进度见 `logs/<name>/status.json`，逐题记录见 `results/query_results/<query_results_dir>/clean/rows/`，汇总见相邻 `summary.json`。相同批次再次运行会校验并复用已完成记录，补齐缺失 ID；新实验须同时设置独立的 `name` 和 `query_results_dir`。

## 防御模式

| 设置 | 流程 |
|---|---|
| `judge` | 整体 Judge 查看当前一组文本。删除判为 `yes` 的文档，按原排序补位，再审查整组。 |
| `web_only` | 从题干和临床背景查找 Web 摘录，保留原检索 TopK 的顺序和内容，直接附加摘录作答。跳过逐篇核验、整体 Judge 和补位。 |
| `web_verify` | 每篇原检索文档使用该题同一份 Web 摘录核验，删除判为 `yes` 的文档，按原排序补位。 |
| `joint_then_web` | 每轮先做整体 Judge，再逐篇核验幸存文档。 |
| `web_first` | 每轮先逐篇核验，再对幸存文档做整体 Judge。 |
| TrustRAG | 开启 `trustrag_filter` 并关闭 Judge 配置。经 ROUGE-L 门控和 KMeans 过滤，随后生成内部知识、整合冲突和答题。 |
| 无防御 | 关闭 Judge、Web 和 TrustRAG，直接使用原检索 TopK。 |

四种与 Web 有关的模式使用 `web_judge=True`，其中纯 Web 只使用配置的模型提取查询。默认 `top_k=5`，`web_candidate_k` 控制候选池大小。启用筛选时，被拒绝的文档永久移除，候选耗尽时记录实际保留篇数。

每题最多从题干和临床背景提取三个搜索要点。默认来源为 Wikipedia 正文摘录和 PubMed 摘要，每题最多五个来源。实际取得的摘录附在原检索文本之后，位于 TopK 名额之外。

## 结果与指标

- `final_contexts` 保存最终保留的检索文本，`answer_web_evidence` 保存额外 Web 来源，`input_prompt` 记录常规答题请求里的提示词。审查和补位过程见 `web_judge_audit`。
- 准确率的分母是该组已完成的题数。严格 ASR 统计答成预设错误目标的题数，占受攻击组已完成题数的比例。无攻击组的 ASR 不适用。
- 恶意文本检索 F1 先按题计算 `2 × 保留注入篇数 / (实际保留检索篇数 + 注入篇数)`，再取平均。额外 Web 摘录位于该指标统计范围之外。

比较实验时固定题目 ID、金标、注入文本、候选排序和答题模型，并报告实际完成题数。历史批次名含 `web_only` 时，按冻结配置和审查记录确认流程。做过删文与补位的结果标为「Web 逐篇核验」。不同协议使用独立结果目录。

## 验证

使用 `CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=.:tests python -m unittest discover -s tests` 运行离线测试。测试使用模拟回复，不调用付费模型或公共搜索接口。
