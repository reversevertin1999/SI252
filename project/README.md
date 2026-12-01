# SI252 课程项目 · 截止时间下的异构语言模型路由

五个小模型能否在相同时间与通信预算内胜过单个 32B 模型？项目先在同一道题上实际运行六个模型，保存回答、置信度、墙钟耗时和字节数，再用这些成对轨迹训练有限时域拟合 Q 迭代（FQI）。所有命令均从含本 README 的目录运行。[书面报告 PDF](report/SI252_Project_Report.pdf) · [展示幻灯片 PDF](slides/SI252_Project_Slides.pdf) · [演讲备注](slides/speaker_notes.md)

| 数据集 | 冻结评估 | 共同预算下的实测结果 |
| --- | --- | --- |
| MMLU-Pro | 1,000 题，600 训练 / 200 验证 / 200 测试 | 平均预算 13,120 字节/题。在 282.73 ms 与 401.46 ms，FQI 分别以 83 对 64 领先、以 83 对 104 落后于 32B。这两点 FQI 均只问 Phi。 |
| GSM8K | 500 题，主划分 300 / 100 / 100，另作五折折外评估 | 22.07 s、2,624 字节/题时，FQI 按时答对 423/500，单 Phi 为 409，32B 为 195。延长至 45.40 s 并取 7,168 字节预算后，FQI 为 421，32B 为 457。 |

“按时答对”要求同题返回时间不超过截止点且最终答案正确。每次已发出的请求与响应均计费。串行累加实测用时，理想并行投票按最慢专家用时加 5 ms 计，回放假设各专家已预热待命。GSM8K 的主测试与五折表复用题目，两者分别报告。完整基线、逐题配对和区间见[结果汇总](results/phase3/report.md)与[理论及消融](results/phase4/report.md)。

## 用归档轨迹在 CPU 上复现

仓库内的 `data/`、`traces/` 和采集元数据已包含复现输入。准备 Linux x86-64、Bash、uv 和 GNU `sha256sum`。绘图对照使用 Fontconfig 的 `fc-match`、Lato 与 Liberation Sans Narrow 字体，以及 Poppler 的 `pdfinfo`、`pdftoppm`（Debian 包为 `fontconfig`、`fonts-lato`、`fonts-liberation-sans-narrow`、`poppler-utils`）。从空环境运行一条命令即可创建项目内的 Python 3.12 环境、安装锁定的 CPU 依赖并完成复现。

```bash
bash scripts/replay.sh
```

脚本先核验冻结指纹，已有可用的 `.venv` 会直接复用。首次安装通过 uv 获取缺少的 Python 或软件包，可用 `UV_DEFAULT_INDEX` 指向可访问的 PyPI 镜像。依赖就绪后，全部训练与回放只读已采集轨迹，可离线执行。单独核验归档内容可运行 `sha256sum -c --quiet frozen_inputs.sha256`。[封版指纹清单](frozen_inputs.sha256) · [环境入口](scripts/replay.sh) · [锁定依赖](requirements.lock)

每次运行新建 `.cache/phase5/reproduction-*/`，打印路径，把源码和原始输入复制到其中，再重算历史试跑、MMLU-Pro 主表、GSM8K 先导与正式计时、GSM8K 主测试与五折、概率池化与截止时间消融、单调阈值代理、理论数值和全部四幅图的宽窄两版。新结果在该目录的 `results/` 和 `figures/`，逐文件核对见 `verification.json`。封版核对比较正式 CSV、JSON 和生成的 Markdown 的 SHA-256，PNG 的像素、尺寸与 DPI，以及 PDF 的单页渲染。历史双模型试跑比较原评估器保存的全部实验指标和逐题决策。平台、数值库或字体造成的差异会列在核对文件中。[CPU 运行顺序](scripts/reproduce.py) · [核对实现](scripts/reproduce_verify.py)

## 构建报告、幻灯片和提交包

```bash
make pdf
make submission
```

构建需要 GNU Make、latexmk 与 TeX Live。报告使用 pdfLaTeX、`newtxtext/newtxmath` 等宏包，幻灯片使用 XeLaTeX、Beamer、xeCJK、tcolorbox、tabularray 和 Noto Serif/Sans/Mono CJK SC 字体（Debian/Ubuntu 可安装 `fonts-noto-cjk`）。可用 `kpsewhich newtxmath.sty` 和 `fc-match 'Noto Serif CJK SC'` 检查。主题已放在项目内。[报告源文件](report/main.tex) · [幻灯片源文件](slides/main.tex) · [构建定义](Makefile)

`make pdf` 生成 `report/SI252_Project_Report.pdf` 和 `slides/SI252_Project_Slides.pdf`。`make submission` 同时构建两份 PDF，并在项目根目录生成 `SI252_Project_Submission.zip`。解压后进入顶层 `SI252_Project/`，运行 `sha256sum -c --quiet SHA256SUMS` 核对包内文件。

## 数据和结果索引

| 材料 | 输入与读法 | 结果 |
| --- | --- | --- |
| MMLU-Pro | [固定题目](data/mmlu1000.jsonl)、[六模型轨迹](traces/mmlu1000)。按选项首 token 的全词表质量归一化，同时保留合法选项总质量。 | [期限/预算主表](results/mmlu1000/deadline_budget.csv) · [按查询数比较池化](results/phase3_mmlu/report.md) |
| GSM8K | [含主划分与折号的题目](data/gsm500.jsonl)、[六模型数值轨迹](traces/gsm500)。逐行保存文本、token ID、逐 token logprob、最终数字段及对应分数。 | [主测试与折外表入口](results/gsm500/report.md) · [逐题 FQI](results/gsm500/fqi_decisions.csv) · [计时与资源](results/gsm500/timing.csv) |
| 理论与图 | [两条定理与证明](docs/theory.tex)、[精确 DP 核对](results/dp_check.json)、[训练估计](results/phase4/theory.json)。 | [四张论文图](figures/) · [单栏图](figures/single_column/) · [阈值一致性](results/phase4/threshold_report.md) · [失败点消融](results/phase4/deadline_report.md) |
| 历史先导 | 独立的 50 道 MMLU-Pro 题用于提示格式复测。GSM8K 的 20 道先导题与正式题、预热题互斥，其真实延迟及按正式六字段协议重算的响应字节用于冻结网格。 | [双模型试跑](results/pilot_report.md) · [同题格式复测](results/recheck/paired_summary.json) · [GSM8K 先导说明](results/gsm20/timing.md) · [冻结字节清单](data/gsm20_routing_costs.json) |

路由器只读取当前题目和已经返回的专家观测。校准、聚合及 FQI 在训练题上拟合，各截止点及平均预算下的通信惩罚和基线设置由验证题选择。GSM8K 归档正式回答采用 `gsm-numeric-v3-strict-greedy`，每个生成 token 都核对了当步 argmax。先导 Llama 使用其模型默认采样配置，相关口径见[采集记录](results/gsm500/collection_note.md)。

## 重新采集模型输出（可选）

原采集平台使用两张 RTX 5090，小模型逐个单卡运行，32B 分到双卡。每次正式采集前以独立 10 题预热。每个进程由 systemd 用户服务与 cgroup v2 施加 50,000,000,000 字节主存上限，禁用 swap。自行采集需要 CUDA 12.8 兼容环境、Bash、curl 和 jq。[采集启动器](scripts/collect_stage.sh) · [各模型固定版本与运行协议](results/phase2/report.md)

| 本地别名 | 权重来源 | 固定提交 | 精度 |
| --- | --- | --- | --- |
| qwen | Qwen/Qwen2.5-1.5B-Instruct | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | BF16 |
| llama | unsloth/Llama-3.2-1B-Instruct | `5a8abab4a5d6f164389b1079fb721cfab8d7126c` | BF16 |
| gemma | google/gemma-2-2b-it（ModelScope） | `ace89e7b3cfe8ec2e473b604696804670fd29e6b` | BF16 |
| phi | microsoft/Phi-3.5-mini-instruct | `2fe192450127e6a83f7441aef6e3ca586c338b77` | BF16 |
| mistral | mistralai/Mistral-7B-Instruct-v0.3 | `c170c708c41dac9275d15a8fff4eca08d52bab71` | BF16 |
| large | unsloth/Qwen2.5-32B-Instruct-bnb-4bit | `aa79e3472818bdec779075d80928602591d9f2a0` | NF4，BF16 计算 |

采集版环境使用同一个 `.venv`。以下命令在 Bash 中安装完整锁定依赖，并示例下载 Qwen。其余模型依表替换仓库、提交和目标目录，Gemma 用 `--registry modelscope`。下载器按固定版本检查内容哈希并写入各模型的 `source.json`。

```bash
uv pip install --python .venv/bin/python --no-deps \
  --index-url https://download.pytorch.org/whl/cu128 'torch==2.7.1+cu128'
uv pip install --python .venv/bin/python --no-deps -r <(sed '/^torch==/d' requirements.lock)
uv pip check --python .venv/bin/python
uv run --no-sync python scripts/fetch_model.py Qwen/Qwen2.5-1.5B-Instruct \
  989aa7980e4cf806f80c7fef2b1adb7bc71aa306 .models/qwen --modelscope
```

在独立采集目录准备好六组权重与数据，设置已分配的两张卡。下例使用 GPU 0 和 1；采集脚本会识别已有的完整轨迹。

```bash
export PRIMARY_GPU="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
export SECONDARY_GPU="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)"
bash scripts/run_phase2.sh
bash scripts/run_gsm500.sh
```

题库重建入口为 `src/prepare_data.py`（50 题，另加 `--full` 生成正式 1,000 题）和 `src/prepare_gsm_benchmark.py --formal`。题库来源、抽样和训练/验证/测试划分见[MMLU-Pro 准备脚本](src/prepare_data.py)与[GSM8K 准备脚本](src/prepare_gsm_benchmark.py)。
