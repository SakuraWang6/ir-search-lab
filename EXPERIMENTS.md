# 正式实验复现

本文件与 README.md 配套。Python 3.11、macOS Apple Silicon，当前实测环境见 training/requirements-mac.txt。统一入口为 bash run.sh。安装和下载需要网络，运行和训练通过 HF_HUB_OFFLINE 离线。课程包保持原样，结果目录需为新目录。不要上传课程原文、问答数据和模型轨迹。

## 环境、模型和索引

将本项目和 IR_2026_Project 放在同一目录，或用 IR_PROJECT 指定课程包根目录。若原文单独下载，用 IR_CORPUS 指向包含 docs/ 的完整目录。课程包中的所有语料须在本机可读。若使用提交压缩包，先进入 code 目录。无需下载教师模型即可复现固定检索。

```bash
uv venv --python 3.11 .venv
uv pip install -r training/requirements-mac.txt
.venv/bin/python prepare.py
.venv/bin/python -m src.index
.venv/bin/python -m src.passages
.venv/bin/python -m src.sparse
.venv/bin/python training/model.py --download
.venv/bin/python -m training.dense_models --download
.venv/bin/python -m src.dense
.venv/bin/python -m training.dense_smoke
```

模型与分词器均按 revision 下载，BGE 和 MiniLM 权重用 SHA-256 核对。src.dense 每完成 2,048 段就原子保存一片，重新运行会跳过相同索引版本下已完成的片段。索引、权重、日志、虚拟环境位于 .local、output、.venv，不在 Git 和提交包的源码内。重建时如更换语料，先为新版本建独立目录，避免复用旧索引。索引时间和内存单独记录。模型加载发生在在线查询开始前。

## 检索对照

```bash
mkdir -p output
.venv/bin/python -m experiments.train_fusion
.venv/bin/python -m experiments.train_dense_fusion
for mode in r0 q1 q2 p1 p2 p3 q3 r1 r2 r3 r4; do
  bash run.sh dev "output/dev_$mode" "$mode" || exit 1
done
```

| 参数 | 逻辑 |
|---|---|
| r0 | 仅全文排名，选用段落窗口作答 |
| q1 | 全文、段落整题，两路等权 RRF |
| q2 | q1 加各子句榜单的均值 |
| p1 | 仅段落整题 |
| p2 | 段落整题加 0.5 倍子句均值，权重通过训练集确定 |
| p3 | 从 P2 出发，BGE 权重为 0.5，RRF 常数 3，两者由训练集 20 组配置选出 |
| q3 | q2 加 BGE 整题语义路 |
| r1 | r0 前 50 篇用 MiniLM 重排 |
| r2 | q3 前 50 篇用 MiniLM 重排 |
| r3 | r2 加条件覆盖 |
| r4 | r3 移除 MiniLM |

各组复用同一短答案阅读器。早期 baseline 和 reader 仅用于第一阶段工程试验，阅读器与引文方式均不同，不能作为正式消融的唯一对照。运行全量前可加 --limit 3 做小范围演示，用独立目录。中断后使用原始参数追加 --resume，只恢复未完成题。课程检查器和评测器自动运行。每题内部检索事件不计模型工具调用。固定检索各组的编码器输入包括特殊 token、不含 padding，生成器记录所有轮次实际输入和输出，未用计费 API。

## 小模型策略学习

```bash
.venv/bin/python training/teacher_model.py
bash run.sh train output/train_teacher teacher
bash training/train.sh
bash run.sh dev output/dev_a0 a0
bash run.sh dev output/dev_a1 a1
.venv/bin/python tests/verify_training.py --a1 output/dev_a1
```

教师为 7B，学生为 1.5B。每道题由 Q2 生成初始榜单，模型最多自主执行 2 个工具动作，随后只允许回答。提示词、观察文本、解析结果见 src/policy.py 和输出的 episodes/。采集后由 training/curate.py 在独立进程读取 train 标签，按原始题号拆分 90/10，排除越界、重复、错误动作与没有支持的终答。探索型弱样本不等同于找到答案的轨迹。正式训练使用 training/fit_policy.py，适配器位于 output/policy_fit/adapter。提交包中可用 ADAPTER 指定现成适配器路径，跳过重新训练。读取模型时使用未合并的量化底座。

```bash
ADAPTER=../adapter bash run.sh dev output/dev_a1 a1
```

## 审核与统计

```bash
.venv/bin/python tests/verify_experiments.py output/dev_r3 --baseline output/dev_r2
.venv/bin/python experiments/compare_runs.py output/dev_r0 output/dev_r2 output/dev_r3
.venv/bin/python experiments/recall.py output/dev_r0 output/dev_q1 output/dev_q2
```

tests/test_dev_baseline.py 依赖第一阶段 output/dev_baseline，需先执行 bash run.sh dev output/dev_baseline baseline 才能运行全部 unittest。tests/verify_mlx.py 是第一阶段专用，不检查正式训练。多组串行续跑可用 experiments/complete.sh，它要求 q1、q2、r0、r1 与 train_teacher 已全部经过官方检查并使用约定的 output 路径。该脚本不运行测试集。

每组 run_info.json 记录方法、模型与固定预算。results.jsonl 每题一行，traces/ 按原 ID 保存步骤。对照和案例分析以 dev 下的 per_query.csv 与实际引文为依据。最终测试命令见随附的冻结配置，测试集不作本地打分。

## 冻结与复现

本轮在 13 个完整验证组中按 Hit@10、EvidenceRecall@10、AnswerEM、较短平均耗时的顺序择优，选择 P3。具体方法与源码摘要见冻结文件。测试推理不加载教师模型、MiniLM 和 LoRA，A1 复现才需要适配器。P3 在原题段落 BM25、条件段落 BM25 均值、BGE 三路上采用 1、0.5、0.5 的权重，RRF 常数为 3。初始全文榜仅供诊断，不计入 P3。与固定检索组一样，前五篇各选一个词项得分最高的原文段落，使用相同的学生底座抽取答案。

提交包解压后，从 code/ 按前述步骤安装依赖、预处理语料、准备模型和索引。可直接执行以下命令复现 P3。首次构建语义索引是耗时最长的离线操作。

```bash
bash run.sh dev output/dev_p3 p3
bash run.sh test output/reproduction p3
```

作者仓库中的完整实验流程在所有 dev 结果核查完成后运行下列命令。重新冻结只能在没有 test_final 的新实验目录执行，禁止利用测试反馈重新选型。提交包中的汇总和适配器放在 code/ 外，不含所有 dev 逐题原始日志，因此不需要重跑下列交付工具即可复现最终方法。

```bash
.venv/bin/python -m experiments.freeze
.venv/bin/python -m experiments.final_run
.venv/bin/python -m experiments.package
```

正式训练 75 条监督中 45 条为弱探索、26 条新引入标注文档、4 条为有原文支持的短答案，没有合格 read 监督。内部留出的 8 条均为搜索动作。A0/A1 比较使用同一 Q2 后端，训练后的搜索次数从 0 增至 88，重复 40 次。新增 2 题命中，丢失 3 题，保留真实对照结果。A1 不作为冻结版本。所有本轮运行采用温度 0；不同实验存在 GPU 并发和热状态差异，耗时仅供参考。
