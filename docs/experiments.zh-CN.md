# 实验结果

[English](experiments.md) · [论文表格与实验协议](../experiments/paper/README.zh-CN.md) · [下载图件](manuscript_figures.zh-CN.md) · [运行实验](../experiments/README.zh-CN.md)

<a id="cold-disease-comparison"></a>

## 疾病冷启动

表 1 的疾病留出实验移除测试疾病的所有关联边。每种疾病的候选包括已记录的正例和 64 个未标注药物。主要比较使用训练三轮的 EviHGT 和第 300 轮的 HGTDR。另一种比较按开发集 ROC-AUC 选择 HGTDR 的训练轮次，治疗支持取第 149 轮，禁忌证取第 53 轮。HGTDR 按任务分别训练。

| 任务 | 疾病数 | EviHGT AP | HGTDR 第 300 轮 AP | AP 差值 [95% 区间] | HGTDR 择优 AP | AP 差值 [95% 区间] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 治疗支持 | 196 | 0.5703 | 0.5129 | +5.74 [2.05, 9.60] | 0.5233 | +4.70 [1.14, 8.31] |
| 禁忌证 | 45 | 0.6690 | 0.7255 | −5.64 [−14.96, 3.61] | 0.7078 | −3.88 [−11.03, 2.73] |

差值为 EviHGT 减去 HGTDR，单位为百分点。[论文分析](../experiments/paper/paired_AP.csv)固定已训练的模型、候选集和划分，按疾病配对重抽样 10,000 次，随机种子为 20261213。

<img src="figures/paper/Figure3-zh.svg" alt="留出疾病时的治疗支持排序" width="100%">

每种疾病取前十名，EviHGT 检出 777 个治疗支持正例，HGTDR 第 300 轮和开发集择优模型分别检出 696 和 724 个。单独比较 EviHGT 与第 300 轮 HGTDR，两者共同检出 502 个，仅前者检出 275 个，仅后者检出 194 个。[各 K 值的检出数](../experiments/paper/cold_topk.csv) · [三个模型的交集](../experiments/paper/cold_top10_overlap.csv)

<img src="figures/paper/FigureS8-zh.svg" alt="留出疾病时各模型在前十位检出的共同与特有正例" width="100%">

## 逐折留出药物与疾病配对

每折的训练集和开发集均排除该折留出的配对。表 1 纳入 1,905 种治疗支持疾病和 215 种禁忌证疾病。HGTDR 在两项任务中的 AP 均最高，分别为 0.8734 和 0.9185。EviHGT 相对 HGT-D1 的 AP 分别高 3.21 和 1.62 个百分点，禁忌证的差值区间包含零。[全部方法](../experiments/paper/README.zh-CN.md#within-fold-holdouts)

图 6 比较不同正例占比下的疾病留出结果、同病同折内按药物训练度数匹配的影响，以及不同留出方式下 EviHGT 相对 PairMLP-D1 的 AP 差值。

<img src="figures/paper/Figure6-zh.svg" alt="候选构成与数据划分" width="100%">

## 配对重训与路径

图 4 给出两折各两次初始化下完整模型减去各消融模型的 AP 差值。四组中去除路径融合后，治疗支持 AP 均下降。图 5 展示路径覆盖率，以及固定模型后删除单条路径引起的分数变化。留出疾病的查询均无可用路径。[消融与覆盖率](../experiments/paper/README.zh-CN.md#components-and-paths)

<img src="figures/paper/Figure4-zh.svg" alt="四组配对重训的 AP 差值" width="100%">

<img src="figures/paper/Figure5-zh.svg" alt="证据覆盖率与路径删除" width="100%">

## 候选排名

三个开发集案例分别展示 EviHGT 相对 HGT-D1 的 AP 提高、降低和持平的情况。经文献复核，16 个未标注候选均保留原标签。[案例选择与结果](../experiments/paper/README.zh-CN.md#candidate-review)

<img src="figures/paper/Figure7-zh.svg" alt="三种疾病的候选排名" width="100%">

## 内层开发集结果

补充表 S1 的 R0 五折开发集涉及 1,697 种治疗支持疾病和 314 种禁忌证疾病。EviHGT 采用预定训练轮次，两个 HGTDR 模型各自在对应的开发集上选模。[指标和方法](../README.zh-CN.md#development-results) · [分折记录](../experiments/audit/README.zh-CN.md)

<img src="figures/paper/FigureS1-zh.svg" alt="内层开发集划分与评价" width="100%">

<img src="figures/paper/FigureS2-zh.svg" alt="各采样阶段的训练损失" width="100%">

<img src="figures/paper/FigureS3-zh.svg" alt="开发集 ROC 与精确率–召回率曲线" width="100%">

<img src="figures/paper/FigureS4-zh.svg" alt="各折开发集指标" width="100%">

图 S5 的纵轴表示 AP 差值不超过横轴取值的疾病比例。在治疗支持任务中，EviHGT 的 AP 在 793 种疾病上高于 HGT-D1，585 种持平，319 种较低。

<img src="figures/paper/FigureS5-zh.svg" alt="开发集逐病 AP 差值" width="100%">

图 S6 按候选数分组。同一疾病在不同折可进入不同组。图 S7 比较禁忌证任务按疾病等权和按折等权计算的结果。

<img src="figures/paper/FigureS6-zh.svg" alt="按候选数分组的 AP 与 NDCG@10" width="100%">

<img src="figures/paper/FigureS7-zh.svg" alt="禁忌证 AP 与可评价折数" width="100%">
