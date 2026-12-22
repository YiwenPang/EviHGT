# EviHGT

[English](README.md) · [逐折留出结果](#held-out-results) · [论文图件](docs/manuscript_figures.zh-CN.md) · [安装环境](#安装环境) · [运行完整主模型](#运行完整主模型) · [运行论文实验](#运行论文实验) · [查看结果](#查看结果) · [开发集结果](#development-results) · [冷启动结果](#cold-disease-results)

EviHGT 是用于药物重定位的证据感知异构图 Transformer。针对一个疾病，模型分别对治疗支持（Support）和已记录禁忌证（Contra）进行药物排序。Support 纳入直接来源包含 DrugCentral 或最高临床试验阶段至少为 II 期的适应证，含在研用途。图消息和路径步通过同一事实标识读取属性与来源，所选路径可追溯到相应记录。

<a id="held-out-results"></a>

## 逐折留出结果

R0 五折的每个评估药病对均未进入当折训练和内层开发面板。不同折可以共享样本，封存的最终集未启用。按疾病先在可评估折内平均，再对 1,905 个 Support 疾病或 215 个 Contra 疾病等权平均。表 1 的 Δ 是 EviHGT 减比较方法的平均精度（AP）差，单位为百分点。95% 区间按疾病配对重抽样 10,000 次，固定训练结果和候选。

| 方法 | Support AP | Δ Support [95% CI] | Contra AP | Δ Contra [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| EviHGT | 0.8395 | — | 0.8796 | — |
| HGT-D1 | 0.8074 | +3.21 [2.49, 3.94] | 0.8633 | +1.62 [−0.68, 3.99] |
| PairMLP-D1 | 0.7830 | +5.65 [4.87, 6.44] | 0.8511 | +2.85 [0.15, 5.49] |
| HGTDR（分任务） | **0.8734** | −3.39 [−4.20, −2.61] | **0.9185** | −3.90 [−6.07, −1.72] |
| Popularity | 0.7526 | +8.69 [7.83, 9.52] | 0.8962 | −1.66 [−4.36, 1.09] |

EviHGT 的 Support AP 比 HGT-D1 和 PairMLP-D1 分别高 **3.21 和 5.65 个百分点**。三个模型使用相同的端点特征（SideInfo 和冻结的 D1 向量）、采样计划、成对损失和更新次数。Contra 相对 HGT-D1 的差值区间包含零。各方法都用预定训练终点。分任务训练的 HGTDR 采用不同的目标和更新预算，在两项任务上 AP 均最高。

<img src="docs/figures/paper/Figure3-zh.svg" alt="图 3　不同候选范围下的逐折留出 AP 差值与配对区间" width="100%">

[完整协议与消融结果](experiments/paper/README.zh-CN.md) · [各组指标](experiments/paper/rankings.csv) · [配对区间](experiments/paper/paired_AP.csv) · [数据与方法出处](experiments/paper/README.zh-CN.md#sources)

以下命令均在仓库根目录执行。默认的 `main.py` 从原始数据库开始，在 R0F1 单折训练 FULL 三个周期，评估两项开发集输出，并生成排名、路径解释和 HTML 报告。

<a id="installation"></a>

## 安装环境

安装 Git 和 Python 3.11 或更高版本，克隆仓库并创建虚拟环境：

```sh
git clone https://github.com/YiwenPang/EviHGT.git
cd EviHGT
python -m venv .venv
```

在 Windows PowerShell 7 中激活环境：

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux 使用：

```sh
. .venv/bin/activate
```

如果使用 NVIDIA GPU，且驱动支持 CUDA 12.8，可安装以下 CUDA 版 PyTorch 和工作流依赖：

```sh
python -m pip install --upgrade pip
python -m pip install "torch>=2.7,<2.14" --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-preprocess.txt
python check_environment.py --device cuda
```

其他平台或驱动请通过 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)选择对应版本。默认训练使用 CUDA 和 BF16，环境检查应显示 `READY`。已记录的运行环境版本见 [requirements-observed.txt](requirements-observed.txt)。

`requirements-preprocess.txt` 包含训练依赖、XML 解析、RDKit 和冻结编码器推理库。已有完整便携语料时，安装 `requirements.txt` 即可。仅使用 CPU 时，将 PyTorch 安装命令替换为：

```sh
python -m pip install "torch==2.13.0" --index-url https://download.pytorch.org/whl/cpu
```

该环境使用 `python check_environment.py --device cpu` 检查。

<a id="download-and-place-the-four-source-files"></a>

## 下载并放置四个原始文件

| 文件 | 下载与处理方法 |
| --- | --- |
| `nodes.parquet` | 从 [OptimusKG 2.0](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/IYNGEV&version=2.0) 下载 aggregate 节点文件。 |
| `edges.parquet` | 从同一版本下载 aggregate 边文件。选择这两个聚合文件，不要用 `nodes/`、`edges/` 下按类型拆分的文件替代。 |
| `drugbank_all_full_database.xml` | 使用本人获授权的 [DrugBank 账户](https://go.drugbank.com/releases/latest)获取 **All drugs / full database XML**，解压后将完整 XML 重命名为此文件名。解析器要求 XML 根节点属性为 `version="5.1"`。 |
| `drugbank.xsd` | 将同一 DrugBank 版本链接的 **Schema Definition** 保存为此文件名。 |

放置路径如下：

```text
data/
├── drugbank_all_full_database.xml
├── drugbank.xsd
└── cache/optimuskg/doi_10_7910_DVN_IYNGEV/2.0/recovery/aggregate/
    ├── nodes.parquet
    └── edges.parquet
```

本研究使用的 DrugBank XML 头部记录为 `version="5.1"`、`exported-on="2026-04-23"`；该头部不能确定补丁版本。请保留自己导出文件的版本信息和校验值。2026 年 11 月 26 日核查时，DrugBank 官方页面提示学术下载暂停；可使用已有的获授权完整导出，或通过提供方获取访问权限。仓库不提供 DrugBank 数据文件。[下载细节与 OptimusKG 直链](docs/data.md#download-and-place-the-source-databases)

检查文件名、OptimusKG 哈希和 DrugBank XML/XSD 头部：

```sh
python check_data.py
```

该命令只读原始文件。原始数据和派生数据保存在已被 Git 忽略的 `data/` 下。准备阶段会将缺失的固定版本 [Open Targets](https://doi.org/10.1093/nar/gkae1128) 25.06、ChemBERTa 和 BioBERT 文件下载至 `data/cache/`；数据库解析和编码器推理均在本机执行。

<a id="try-the-public-checks"></a>
<a id="optional-cpu-smoke-test"></a>

## 可选的 CPU 快速自检

```sh
python main.py --smoke
```

该命令使用微型合成语料，在 CPU 上完成 FULL 模型三次优化器更新，随后在 `outputs/smoke/` 下生成开发集指标、排名、路径解释和 HTML 报告。它无需四个真实数据库文件，也无需网络，可以在下载数据前运行。输出标记为 `SYNTHETIC_TEST_ONLY`，用于检查软件流程；它不代表原始数据库重建或生物医学实验结果。

<a id="tests"></a>

## 测试

匹配对照和测试使用 PyG 2.8.0.post1，其导入过程调用了 PyTorch 2.16.0 测试环境中缺失的 `torch.jit.script`。CPU 测试固定使用 PyTorch 2.13.0，研究工作站使用 2.13.0+cu132。若使用其他 CUDA 构建，请先安装适配驱动的 PyTorch，再安装测试或对照实验依赖。

前面的 smoke 命令用于检查主工作流。运行完整软件测试集时，安装测试依赖并执行：

```sh
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

资源缓存测试会创建硬链接。请将临时目录放在支持硬链接的文件系统上，例如 Windows 的 NTFS。仓库位于 exFAT 时，可使用 NTFS 上的系统默认临时目录。

[CI 工作流](.github/workflows/tests.yml) · [Python API](docs/python_api.md) · [模型卡](docs/model_card.md) · [参与开发](CONTRIBUTING.md) · [引用](CITATION.md)

<a id="run-the-full-model"></a>

## 运行完整主模型

```sh
python main.py
```

首次运行时，`main.py` 根据四个原始文件生成 `data/processed/corpus/manifest.json`，完成语料校验后继续训练三个周期。默认在每个周期结束后分别评估 support 和 contra，最后输出排名、解释和报告。之后再次运行，会校验已有语料并开始一次新的训练。

默认使用以下配置：

| 配置文件 | 控制内容 |
| --- | --- |
| [configs/raw.yaml](configs/raw.yaml) | 原始文件路径、准备阶段目录、缓存、特征推理设备和批量大小。 |
| [configs/default.yaml](configs/default.yaml) | 语料路径、输出目录、CUDA/BF16 训练及优化器设置。 |
| [configs/report.yaml](configs/report.yaml) | 输出数量：`explanation_queries: 10`、`paths_per_query: 5`、`ranking_top_k: 10`。 |

通过 `--raw-config`、`--config` 或 `--report-config` 指定其他 YAML。报告配置控制保存的输出数量和解释计算量，不改变训练样本、优化器更新或开发集候选面板。

默认命令在 R0F1 这一个折上训练 FULL：`R0` 表示第 0 次重复，`F1` 表示第 1 折，三个训练周期均属于该折。原始数据流程重建这一折的成员划分和固定采样计划。

需要 CPU 训练时，添加 `--config configs/cpu.yaml`。如果数据准备也使用 CPU，请将 `configs/raw.yaml` 复制为 `configs/raw.local.yaml`，在副本中设置 `feature_device: cpu`，运行时加上 `--raw-config configs/raw.local.yaml`。Git 会忽略 `*.local.yaml` 文件，可以把本机路径写在副本里。在 PyCharm 中选择同一解释器，将工作目录设为仓库根目录后运行 `main.py`。

<a id="environment-and-measured-resources"></a>

### 环境与实测资源占用

参考工作站及其已记录的软件环境如下：

| 项目 | 配置 |
| --- | --- |
| 操作系统 | Windows 11 专业工作站版，64 位 |
| CPU | Intel Core Ultra 9 285K，24 核 / 24 线程 |
| 已安装内存 | 64GiB |
| GPU | NVIDIA GeForce RTX 5080，16GB |
| Python / PyTorch | Python 3.14.6 / PyTorch 2.13.0+cu132 |
| CUDA 构建 / 训练精度 | CUDA 13.2 / BF16 |

软件版本来自工作站环境快照；原训练运行未单独保存包版本快照。上方安装示例使用 CUDA 12.8 构建，安装时应选择驱动支持的版本。[已记录的依赖版本](requirements-observed.txt)

| 测量项目 | 实测值与范围 |
| --- | --- |
| 历史 FULL 单折运行：R0F1 | 墙钟时间 **10 小时 35 分 12 秒**：三个训练周期、20,541 次优化器更新、两次开发评估和固定诊断；从已有语料开始。 |
| 其中的训练更新 | 8 小时 24 分 33 秒，含查询组装、前向、反向传播及优化器更新。 |
| 原始数据准备 | 另一次完整准备运行用时 11 分 52 秒，当时辅助下载资源已缓存。 |
| 进程内存 | **7.21GiB**，训练更新结束后记录的 RSS 最大值。 |
| 显存 | **3.02GiB**，训练更新结束后记录的 PyTorch CUDA 保留显存最大值。 |
| 数据及缓存存量 | **6.437GiB**，含四个原始文件、辅助缓存、保留的中间文件和带冻结特征的最终语料。 |
| Python 环境 | 实测 `.venv` 占 3.369GiB，与上述数据合计 **9.806GiB**。 |
| 历史 R0F1 训练输出 | 1.379GiB，含 23 份检查点；最终检查点为 58.92MiB。 |

当前 `main.py` 在三个周期结束后分别评估，并额外导出排名、路径解释和 HTML 报告，其完整墙钟时间尚未实测。内存与显存数值是日志采样中的最大值，原记录未覆盖全流程或瞬时峰值。磁盘数值为保留文件的逻辑大小，不含系统 Python、驱动和下载暂存；运行时还需为临时文件及新增输出预留空间。当前工作流维护一个滚动更新的 `checkpoints/latest.pt`，本次完整流程的输出总量尚未实测。

<img src="docs/assets/resource_profile_zh.svg" alt="历史 R0F1 单折运行的实测时间构成与磁盘文件存量" width="100%">

[资源测量明细、范围与来源校验值](docs/resource_reference.json)

<a id="single-fold-and-multi-fold-runtime"></a>

### 单折与多折实验耗时

**10 小时 35 分 12 秒**对应历史上的一次 R0F1 单折 FULL 运行。多折实验需要在每个折上分别训练模型，因此整组实验的耗时会随运行数量累积。

| 历史 FULL 运行范围 | 已记录耗时 | 运行日期（UTC+8） |
| --- | --- | --- |
| 单折：R0F1，三个训练周期 | **10 小时 35 分 12 秒** | 原单折工作进程计时。 |
| 一轮重复：R2 的全部五折 | **91.56 小时**，约 **3 天 19 小时 34 分** | 2026 年 11 月 4–8 日。 |
| 后续补跑的 12 折队列 | **205.31 小时**，约 **8 天 13 小时 19 分** | 2026 年 10 月 30 日至 11 月 8 日。 |

R2 时间窗从首折训练日志创建计至末折完成回执；12 折时间窗从队列工作进程启动计至最后一折完成，包含初始化和折间间隔。两者均包含开发评估与收尾。这 12 折均为新训练；另有三个折（含 R0F1）复用早期结果，不计入该队列时间窗。这些记录对应历史 FULL 运行；当前 `--experiment comparisons` 和 `--experiment all` 完整工作流的墙钟时间尚未实测。[计时定义与来源校验值](docs/resource_reference.json)

<a id="run-the-paper-experiments"></a>

## 运行论文实验

公开流程中的 `comparisons` 对应补充表 S1 的内层开发比较，`ablations` 默认采用补充表 S7 的早期实验单元，`cold` 在疾病留出时按开发集选取 HGTDR。表 1、2、5 的评估范围和额外训练见[论文结果与复核说明](experiments/paper/README.zh-CN.md)。运行 `python experiments/paper/verify.py` 即可离线检查汇总数据。

沿用上文列出的四个原始文件。每条命令按所选实验准备图和候选集、运行各项任务并生成报告。安装 `requirements-preprocess.txt` 时会一并安装实验调度所需的 `filelock`。

```sh
python main.py --experiment ablations
python main.py --experiment losses
python main.py --experiment comparisons
python main.py --experiment cold
python main.py --experiment all
```

`comparisons` 在 R0 的五个折上运行 FULL 和六个基线。`all` 依次运行四组实验。下面的命令用 CPU 和合成数据检查 FULL 与 Popularity 的对比流程。

```sh
python main.py --experiment comparisons --smoke --methods FULL TRAIN_VISIBLE_POPULARITY
```

完整对比需要安装匹配对照和原生基线的依赖。冷启动还包含疾病留出场景下的两个 HGTDR 模型。只运行 EviHGT 的冷启动场景时，添加 `--skip-cold-hgtdr`。[原生模型安装说明](experiments/workflow/native_sources/README.zh-CN.md)

实验报告默认保存到 `outputs/experiments/<timestamp>_<experiment>/report.html`，同目录下还有 `summary.json`、`metrics.csv` 和 `disease_metrics.csv`。可用 `--run-dir outputs/NAME` 指定目录。中断后使用同一目录、原有选项和 `--resume` 继续运行。[默认折、筛选参数与恢复说明](experiments/README.zh-CN.md#run-from-the-source-databases)

<a id="view-the-results"></a>

## 查看结果

命令完成后，在浏览器中打开 `outputs/<run>/report.html`；控制台会打印实际运行目录。程序成功退出，且该目录的 `completion.json` 在报告生成后记录 `status: COMPLETE`，表示整条流程已完成。

| `outputs/<run>/` 下的文件 | 内容 |
| --- | --- |
| `report.html` | 本地 HTML 报告，包含指标、排名和选定查询的解释。 |
| `summary.json` | 可供程序读取的运行及报告摘要。 |
| `rankings/support.csv`、`rankings/contra.csv` | 每个疾病在其开发集候选池内的药物排名。 |
| `rankings/support_top10.csv`、`rankings/contra_top10.csv` | 每个疾病的 Top-K 摘录，文件名随 `ranking_top_k` 变化。 |
| `explanations/index.json`、`explanations/queries/*.json` | 选定查询、有界生物学路径及模型记录的证据信息。 |
| `evaluation/step_N/metrics.json` | 第 `N` 次逻辑更新后的 support/contra 指标。 |
| `evaluation/step_N/*.parquet` | 开发集候选及两个预测头的 logit。 |
| `checkpoints/latest.pt` | 最近一次保存的模型、优化器和随机数状态，供训练恢复使用。 |
| `configuration.json`、`environment.json`、`model.json` | 运行配置、软硬件环境和模型元数据。 |
| `logs/events.jsonl`、`logs/errors.log` | 结构化事件；失败时的完整异常堆栈。 |

Support 排序使用适应证 P 和 U 候选；contra 使用禁忌证 P 和同一开发集 U 池。U 表示未观测候选，不是已验证的负例。完整 CSV 保留每个疾病已提供的全部候选，`ranking_top_k` 控制单独保存的 Top-K 摘录。路径解释呈现模型在有界子图中的推理路径及来源证据，不能据此认定因果机制。

数据准备报告单独保存在 `outputs/preparation/<attempt-id>/`；派生语料和准备阶段文件保存在 `data/`。更多输出说明见[复现指南](docs/reproducibility.md)。

<a id="resume-evaluate-or-prepare-offline"></a>

## 恢复训练、重新评估和离线准备

使用相同训练配置和语料，从可信的本地 checkpoint 恢复：

```sh
python main.py --checkpoint outputs/RUN_ID/checkpoints/latest.pt
```

若要根据 checkpoint 重新生成开发集指标、排名、解释和报告，不进行优化器更新：

```sh
python main.py --mode evaluate --checkpoint outputs/RUN_ID/checkpoints/latest.pt
```

每次调用都会创建新的运行目录。请将 `RUN_ID` 替换为实际目录名；原训练使用非默认配置时，添加对应的 `--config`。可以通过 `--report-config` 调整输出数量。重新评估或从已完成的 checkpoint 恢复时，新报告记录原 checkpoint 路径，不会复制一份权重。

只准备语料，或校验已有语料：

```sh
python main.py --mode prepare
python main.py --mode validate
```

公共辅助资源已缓存时，可离线运行：

```sh
python main.py --offline
```

离线准备要求缓存中具备指定版本的 Open Targets 和编码器文件；缺失时会报错并停止。准备中断后，使用相同配置重试即可复用已校验的完成阶段。原始文件、构建代码、绑定的软件包或特征设置变化时，应使用新的阶段目录和语料目录。[数据准备与恢复](docs/data.md#supported-preparation-routes) · [故障排查](docs/troubleshooting.md)

<a id="architecture"></a>

## 模型架构

<img src="docs/figures/paper/Figure1-zh.svg" alt="图 1　由图消息和路径分支得到两个排序头共享的表示" width="100%">

<img src="docs/figures/paper/Figure2-zh.svg" alt="图 2　证据注意力、图 Transformer 与路径 Transformer" width="100%">

对适用的解剖部位与基因表达事实，四种源值变换各占 0.25。学习得到的四分量通过共享边上下文影响注意力和消息。记录观测位区分证据是否存在。图中没有同一解剖部位与基因同时具备两种极性的观测，Both 表示两种学习强度的乘积。两个任务均使用各自预测头的原始 logit 排序。[模型与公式](docs/model.md) · [正文图 1–5、补充图 S1–S7 及 Visio 源图](docs/manuscript_figures.zh-CN.md)

## 路径与证据消融

在 R0F2 和 R0F3 各两次初始化的开发集重训中，关闭路径融合后四次 Support AP 均降低，整体差值为 +0.78 个百分点。保留来源编码与动态四分量的对应差值为 +0.54 和 +0.34。去掉显式证据词元后 AP 略高。四项 Contra 区间均包含零。

<img src="docs/figures/paper/Figure4-zh.svg" alt="图 4　开发查询覆盖率及固定权重下的路径干预" width="100%">

在五折开发面板上固定模型与候选，仅在推理时关闭路径融合，Support AP 从 0.8733 降到 0.8692。路径权重有助于选择待检查路径，删去路径后需重新计算分数才能量化其影响。[路径干预与覆盖率](experiments/paper/README.zh-CN.md#components-and-paths)

<a id="cold-disease-results"></a>

## 疾病及其他实体留出结果

疾病留出时，训练和推理均移除关联边，保留静态特征。EviHGT 与固定第 300 个 epoch 的分任务 HGTDR 相比，Support AP 在 196 个疾病上为 0.5703 对 0.5129，差值 +5.74 [2.05, 9.60] 个百分点。Contra 在 45 个疾病上为 0.6690 对 0.7255，差值 −5.64 [−14.96, 3.61] 个百分点。按开发集选模得到的 +4.70 和 −3.88 属于补充表 S8 的另一种比较。

四种实体留出均无可用路径。留出药物时，PairMLP-D1 两项 AP 均更高。2020–2023 年首次获批队列中的 253 种药物使用同一图与特征快照。95 个 Contra 正例涉及其中 12 种药物。剔除贡献 56 个正例的药物后，可评疾病从 79 种降为 32 种，EviHGT 相对 PairMLP-D1 的 Contra AP 差值从 +23.81 变为 −3.15 个百分点。[表 5 与逐药剔除分析](experiments/paper/README.zh-CN.md#entity-holdouts-and-first-approval-cohort)

<a id="development-results"></a>

## 内层开发集结果（补充表 S1）

下表来自原研究运行，汇总重复 R0 的五个内部开发折。指标先在每个疾病的可评估折内取平均，再对 1,697 个 support 疾病或 314 个 contra 疾病取平均。HGTDR-adapted 与 HGTDR-adapted-contra 是分别依据各自开发面板选择的单输出模型；EviHGT 在固定三个周期的终点由同一个模型给出两个输出。

**粗体**表示该指标列的最优值，<ins><em>斜体下划线</em></ins>标记 EviHGT 数值。

| Method | Support AUC | Support AP | Support NDCG@10 | Contra AUC | Contra AP | Contra NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EviHGT | <ins><em>0.898440</em></ins> | <ins><em>0.873292</em></ins> | <ins><em>0.911893</em></ins> | <ins><em>0.922813</em></ins> | <ins><em>0.895974</em></ins> | <ins><em>0.927292</em></ins> |
| HGT-D1 | 0.864699 | 0.835220 | 0.883860 | 0.927014 | 0.897898 | 0.928273 |
| PairMLP-D1 | 0.858382 | 0.823047 | 0.885701 | 0.901586 | 0.878157 | 0.913876 |
| HGTDR-adapted | **0.922917** | **0.901453** | **0.930877** | — | — | — |
| HGTDR-adapted-contra | — | — | — | **0.964060** | **0.942237** | **0.959349** |
| TxGNN-adapted | 0.813216 | 0.778118 | 0.848928 | 0.876748 | 0.837941 | 0.884425 |
| Popularity | 0.828239 | 0.789221 | 0.864763 | 0.932036 | 0.893040 | 0.934880 |

在这些内层开发面板上，EviHGT 的 Support AP 相比 HGT-D1 和 PairMLP-D1 分别提高 3.81 和 5.02 个百分点。逐折留出时，对应差值为 3.21 和 5.65 个百分点。[实验图与评估协议](docs/experiments.md)

<img src="docs/figures/paper/FigureS5-zh.svg" alt="补充图 S5　开发集逐疾病 AP 差值" width="100%">

在 314 个 Contra 疾病中，EviHGT 的 AP 在 50 个疾病上高于按开发集选模的 HGTDR-adapted-contra，99 个持平，165 个更低。[补充图 S5 的 Visio 文件](docs/figures/paper/FigureS5-zh.vsdx)
