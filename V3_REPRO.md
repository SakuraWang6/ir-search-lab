# V3 验证集对照复现

本轮以验证集 50 题的 GoldHit@10 为最终指标，超过 95% 至少需要命中 48 题。默认结果见 output/v3/dev_locked/metrics.json。output/v3/audit.json 列出相对旧版的逐题增减和诊断分路。旧版十道漏题的事后分析在 experiments/missed_ten.md，不能用于训练、检索或提示。仅限课程内部使用。

## 评估边界

保留 V2 图检索和 7B 投票配额。100 道 train 按问题分 5 折，图模型每折用 80 题训练，给其余 20 题排序。得到每题不含自身训练标签的候选，再做多跳搜索和 Qwen3 打分。训练标签只在拟合、选型和度量时读取。固定候选间比较 Hit@7 与 Hit@10 的命中数之和，同分依次看 Hit@10 和证据召回率。前七的位置反映历史 7B 步骤最多补入三篇的设计，属于代理指标。完整的 7B 排序只在最终验证时计入。

训练集只在预先列出的新融合方案中选出一个挑战者。原图与单独信号是诊断对照。四参数校准器对图排名、Qwen3 分差和两轮排名施加非负约束、正则化并按问题等权，使用已有的图模型折外特征做第二级分折，不能解释为整个流程的嵌套无偏估计。旧版曾使用这批验证题选择配置，本轮亦分析了旧版错误，故即使先锁定新参数再评测，结果仍是开发验证成绩。

## 检索与计费

1. 用图排名前十篇的标题和相关窗口提取稀有实体，在全部段落中搜索并排除对应来源本身。下一轮改用检出的新文档，排除用过的词。另从前 20 篇出发，沿语料内完整标题、人物名、别名和文献标识匹配独立检索。
2. Qwen3-Reranker-0.6B 对图前 100 和每轮至多 6 篇新增文档分别打分。输入含站点、标题和问题相关片段，文档侧截到 112 个 token。排名用 yes 与 no 的 logit 差，不生成自由文本。实际前缀仅计算一次，日志按每对完整输入记录逻辑 token 数。两轮独立榜和引文榜允许额外为未进入 Qwen3 池的文档投票，完整路径保存在轨迹中。
3. 根据训练集冻结的融合方法生成新排名，再沿用 V2 的 7B 推荐。先核对同一问题、主路前 25 篇的顺序、原始推荐输出及其解析结果。复用的是上轮已实测的本地模型推理记录，包含该阶段的时间和 token。重新抽取证据并运行 1.5B 阅读器。分阶段耗时合计不代表单次进程墙钟时间。
4. 全部 50 题写完后才运行官方检查和评测。audit 会独立复算命中、证据召回和逐题得失，其他分路仅用于诊断。没有访问测试题、重跑测试或替换原提交包。

## 运行

在 macOS Apple Silicon、Python 3.11 上按 GRAPH_REPRO.md 准备课程目录、环境、全文和段落索引、BGE 分片、词汇图和语义图、Qwen2.5-1.5B 阅读器。训练集缓存仅重训需要。本包不含语料、标签和预训练模型。只加载可信的本地 joblib。安装依赖后联网下载一次已固定版本的公开重排模型，推理离线执行。

```bash
.venv/bin/python -m training.reranker --download
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3
```

使用开发包给出的冻结参数复算，请在副本中把已有 output/v3/dev_locked 改名保存，然后运行下列命令。冻结文件签名检查包括训练和语料清单、榜单、原 7B 输出以及代码。中断后只在相同配置使用 --resume。

```bash
.venv/bin/python -m experiments.v3_validate
.venv/bin/python -m experiments.v3_audit
```

重建折外榜单请在另一个已跑完 V2 的工作目录中操作，保持 output/v3 为空，先确认 .local 下的 clues 和 entity 训练缓存存在。若未准备，见 GRAPH_REPRO.md。V2 模型、原始 7B 投票、上轮基线结果均在开发包中提供。以下过程不需要打开错题文档。

```bash
.venv/bin/python -m experiments.v3_oof
.venv/bin/python -m experiments.hop_search
.venv/bin/python -m experiments.citation_hop
.venv/bin/python -m experiments.v3_rerank
.venv/bin/python -m experiments.v3_select
.venv/bin/python -m experiments.v3_validate
.venv/bin/python -m experiments.v3_audit
```

公开重排模型及评分方式见 [MLX 模型卡](https://huggingface.co/mlx-community/Qwen3-Reranker-0.6B-4bit)。下载脚本锁定版本 5f324548f1d20c2b5a450f126fc6ef2fb1126524，按模型文件 SHA-256 和 Git blob 标识验证。
