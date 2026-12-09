# IR Search Lab · 现代信息检索 2026

本仓库实现课程协议 ir2026.retrieval.v2 的全文检索基线、可选本地抽取式问答和独立的 QLoRA 可行性验证。实验结果见 [第一阶段实测](RESULTS.md)。课程数据、运行副本、模型与输出均保留在本机，不纳入版本控制。下面的命令在仓库根目录执行。

## 1. 纯检索（Python 3.11，标准库）

默认使用同级的 IR_2026_Project。也可以设置 IR_PROJECT 指向老师解压包的根目录。若正文位于另外的已下载目录，IR_CORPUS 应指向包含 docs/ 的目录。先保证云端占位文件已完整下载。

```bash
python3 prepare.py
python3 -m src.index
bash run.sh dev output/dev_baseline baseline
python3 -m unittest discover -s tests -v
```

prepare.py 将课程运行器与评测脚本原样复制至 .local/course 并执行 verify_data.py --full。索引仅从语料构建，以 SQLite 保存完整词表倒排及文档长度，不读问题和标签。run.sh 在首次执行时自动准备缺少的副本与索引。正式提交要提供一个全新输出目录，已有目录不会覆盖。复跑可用 `bash run.sh dev output/dev_repeat baseline`，独立验收脚本固定读取首次的 dev_baseline 和 dev_reader。若数据或分词方式变化，重新准备和建索引。

全文按 [a-z0-9]+ 小写分词，查询词去重。BM25 k1=1.2、b=0.75，IDF=ln(1+(N−df+0.5)/(df+0.5))。同分按文档清单顺序排列，前 100 写入检索日志，前 10 进入证据选择。每篇按 720 字符窗口、360 字符步长取查询词 IDF 去重之和最高的窗口，再选全局前 5 段。记录原文偏移。纯检索模式始终返回 no_answer，用来隔离排序质量。

## 2. 本地小模型（Apple Silicon）

```bash
uv venv --python 3.11 .venv
uv pip install -r training/requirements-mac.txt
.venv/bin/python training/model.py --download
.venv/bin/python training/model.py
HF_HUB_OFFLINE=1 PYTHON=.venv/bin/python bash run.sh dev output/dev_reader reader
```

下载仅需首次执行。固定 [Qwen2.5-1.5B-Instruct 4-bit](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit) 的 revision 和九个文件哈希，见 training/model.py 和 model_hashes.json。reader 使用未微调的模型，只从编号窗口中抽取回答。贪心解码最多 64 token，拒绝无效编号、空答案、超过 140 字符及非连续原文。抽取成功只表示字面存在，仍须核对实体、年份、单位与语义。

运行器按题启动独立进程，单题超时 600 秒。异常和超时保留记录及已有日志。固定流程记录 retrieval 事件，工具调用数为 0。reader 另记输入和输出 token。结果目录包含 run_info.json、results.jsonl、traces/ 和官方评测生成的 metrics.json、per_query.csv。运行后自动执行 --submission 检查。test 模式只校验，须等版本冻结后使用。禁止将测试反馈用于调参。

## 3. 训练可行性验证

```bash
bash training/smoke.sh
HF_HUB_OFFLINE=1 .venv/bin/python -m training.long_context
python3 tests/verify_mlx.py
```

试训要求 output/qlora_smoke 尚不存在。重复试验先将旧目录重命名归档。只读取 train 问题和本地索引。按字符串 ID 排序，以种子 2026 随机排列，取前 90 题中的 20 题训练，最后 10 题中的 5 题内部验证。目标是按规则生成读取排名第一篇的动作。没有用答案标签、课程 dev 或 test 训练。样本含题目及候选 ID，禁止将这些本地文件发布到公共仓库。

4-bit 冻结底座，末 8 层 LoRA，rank 8、scale 2、Adam 1e-5、batch 1，无梯度累积。为验证 20 次实际更新，试跑使用短序列。针对 mlx-lm 0.32.2 的损失上界，训练和验证共用修正后的掩码。逐条解码目标区域，核对监督 token 计数，适配器在第二个 Python 进程重载。单独的 2048 token 检查只验证容量，使用真实检索文本填充输入，独立更新一次，不改动已保存的适配器。

本地输出包含 examples.json、masks.json、history.json、reload.json、long_context.json 和 adapter/。tests/verify_mlx.py 需先跑完两种 dev 版本和试训。工程试训的适配器不能用作正式教师轨迹后训练成果。

## 4. 来源与分工

课程包提供原始数据、协议、运行器、工具记录、检查和评测。检索算法、段落选择、模型接入、训练验证和测试由本项目实现。微调使用 [MLX-LM](https://github.com/ml-explore/mlx-lm)。课程语料仅限课程内使用，遵循原包 DATA_USE.md。开发中由规划、测试、评审三个独立代理分别给出实施顺序、独立验收和语义审查，主代理实施、复核与提交。
