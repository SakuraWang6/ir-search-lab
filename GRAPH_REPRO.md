# 图检索与查询改写复现

这是在 P3 冻结后开展的第二轮开发实验。保留原先的冻结源码、打包文件和测试集运行目录。新方案只用 train 和 dev，所有百分比均按 50 道 dev 题计算。多个配置共用同一验证集，不能据此推算未见题得分。本轮包用于内部复现，不包含测试提交、实验报告、课程数据或基础模型。

## 从现成权重复算

使用 macOS Apple Silicon、Python 3.11。将 IR_2026_Project 放在本目录旁边，确保语料完整。先按照 EXPERIMENTS.md 的环境、模型和索引部分完成 prepare、全文索引、窗口、分段索引、BGE 模型下载及文档编码。本轮纯检索无需生成模型。请只加载自行训练或来自可信来源的 joblib 文件。

```bash
uv pip install -r experiments/requirements-rank.txt
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3
.venv/bin/python -m experiments.links
.venv/bin/python -m experiments.validate_graph fusion_pair_30 output/repro_fusion
```

运行目录须为新目录。命令逐题重新计算分句、BGE 检索、实体传播、两组排序器、融合和原文引用。它只在所有结果写完后启动课程校验、评分与独立检查。默认没有答案生成，状态为 no_answer。若已按原说明准备本地 Qwen2.5-1.5B，可另开目录并在命令最后加 --reader。无论是否生成答案，检索排序不变。bridge_gold 是单模型对照，walk 是全库一轮双向传播。

## 从训练数据重建

使用新目录或独立副本，以免覆盖已有训练结果。以下命令从已建好的全文、段落和 BGE 索引开始。前两条生成的查询特征缓存只用于离线训练、评估。正式运行逐题从问题生成特征。

```bash
.venv/bin/python -m experiments.clues
.venv/bin/python -m experiments.entity_rank
.venv/bin/python -m experiments.links
.venv/bin/python -m experiments.bridge
.venv/bin/python -m experiments.balanced
.venv/bin/python -m experiments.fusion_graph
.venv/bin/python -m experiments.validate_graph bridge_gold output/dev_bridge_gold
.venv/bin/python -m experiments.validate_graph fusion_pair_30 output/dev_fusion_pair_30
```

稀疏图把每篇文档中出现的稀有词与其他文档标题、首段中的专名关联。第二张图基于低文档频率词的 TF-IDF 余弦相似度。每题组合全文问题、分句和多路邻居支持。先从各路高分文档取并集，再用训练集拟合树模型。bridge_gold 以是否为答案文档监督，名称中的 gold 指训练目标。balanced 对单题多个正例降权，并另用较低权重保留支持文档。两张排名表各取 100 篇，以 1/(30+排名) 累加，最后只保留 10 篇。分数并列按主路原顺序打破。

所有分类器按问题划分五折，同一道题的候选不会跨折。图特征的基础参数在完整 train 上选过，折外统计是开发诊断。bridge 的训练折外首选 e 在 dev 命中 32 题，gold 命中 36 题。融合参数在 dev 上比较后选取，不能把选择后的 37 题当作独立测试结果。

## 新微调与附加实验

两次训练和三组同提示推理的完整命令在 experiments/one_search.py 文件开头。它们依赖原先 train_teacher、dev_a0、dev_a1、dev_p3 的完整输出，可按 EXPERIMENTS.md 从课程包重建。先用训练集实际检索收益挑选单次搜索，再比较带 STOP 和只保留有效搜索的监督。两个留出集的样本构成不同，不能直接比较它们的损失。output/positive_search_comparison.json 是排序回放，未生成答案。experiments.consensus_policy 另测强排序上的迁移效果。

可运行 experiments.p3_diagnosis、experiments.graph_diagnosis 定位原始漏题及图排序增益。后者可加 --traces-only 免去特征重算。experiments.context_rank、experiments.stack_support、experiments.semantic_links 为替代排序对照，不是默认依赖。

附加 7B 实验需要本地教师模型和完整 dev_bridge_gold 逐题轨迹。在空实验目录运行 experiments.judge_list，再运行 experiments.fusion_graph --judge。前者只接收问题和候选文档，不接收标签，后者在预测完成后读取 dev 标签。原始选择和耗时在 output/list_judgments.jsonl。该文件用于离线比较，不能作为新问题的在线输入。

## 语义近邻版本

推荐的完整验证流程为下列命令。包内提供已训练的 bridge.joblib、semantic_links.joblib，首次复算只需重建两张轻量关系图。semantic_links.build 从现成 BGE 分片计算文档均值和首段表示，每路各取 48 个近邻。它不读取任何问题和标签。首次使用须先按前文完成文档编码。

```bash
.venv/bin/python -m experiments.links
.venv/bin/python -c 'from experiments.semantic_links import build; build()'
.venv/bin/python -m experiments.validate_graph semantic_pair_10 output/repro_semantic --reader
```

若从头训练，在前述 bridge 训练之后执行下列两条。semantic_pair_10 以等权 RRF 融合 bridge 主路与语义近邻增强的排序器，常数为 10；后者取按问题平衡的预测和弱证据预测的几何平均。此处的 10 是融合常数，和最终返回 10 篇文档分别设置。

```bash
.venv/bin/python -m experiments.semantic_links
.venv/bin/python -m experiments.semantic_fusion
```

如需重放 7B 投票，再运行 .venv/bin/python -m experiments.semantic_fusion --judge。带 vote 后缀的方案保留前 10−配额 个结果，在固定的主路前 25 篇中取 7B 建议，重复时用原排序补齐。在线入口形如 semantic_pair_10_vote3。原始投票只用于离线对照。开发包中的 output/optimization_summary.json 区分实际运行结果与离线重排。请使用新目录重跑，保留已有实验输出。

## 7B 复核版

本轮最高命中配置为 semantic_joint_30_vote3。主路前 25 篇先由本地 Qwen2.5-7B 根据标题、站点和候选片段推荐 5 篇。另一张榜用三个语义图分类器分数的几何平均与主路做常数 30 的 RRF。保留融合前 7 篇，先加入 7B 推荐的前三篇，再按原排序补齐重复的空位。最后取前 5 篇的相关原文交给 1.5B 阅读器，答案必须出现在引用里。完整在线入口如下，需按 EXPERIMENTS.md 备好两个本地生成模型。

```bash
.venv/bin/python -m experiments.validate_graph semantic_joint_30_vote3 output/repro_voted --reader
```

本轮 dev_semantic_voted 采用分阶段实测。先由 experiments.judge_list 逐题运行 7B，再由 experiments.verify_votes 重算图排序，核对每题主路前 25 篇与之前的 7B 输入完全一致，重新解析模型原输出，然后重新抽取证据和生成答案。每题耗时与 token 均计入单独测量的 7B 开销，不代表单进程墙钟时间。指定新目录运行上面的在线命令无需任何 dev 轨迹、问题缓存或预存投票。不能将分阶段投票记录用于新题。不同运行的硬件负载、并发和温度有差异。

output/cross_check.json 另对照了先后两种接入 MiniLM 的方案。额外重排并未提高最佳命中，因此默认不启用。运行复现包中的测试需要原始课程脚本及按 README.md 生成的 output/dev_baseline。完整开发过程及 Git 提交仍保存在原仓库。
