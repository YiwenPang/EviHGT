# Experimental results

[中文指南](experiments.zh-CN.md) · [Tables and protocol](../experiments/paper/) · [Download the figures](manuscript_figures.md) · [Run experiments](../experiments/)

## Cold-disease comparison

For Table 1 we held out each test disease and removed all its incident edges. Each disease had 64 unlabeled drugs in addition to its recorded positives. The main comparison used EviHGT after three cycles and HGTDR at epoch 300. The alternative comparison selected HGTDR by development ROC-AUC, at epoch 149 for Support and 53 for Contra. Each task had its own HGTDR model.

| Task | Diseases | EviHGT AP | HGTDR AP at epoch 300 | AP difference [95% CI] | HGTDR AP after selection | AP difference [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Support | 196 | 0.5703 | 0.5129 | +5.74 [2.05, 9.60] | 0.5233 | +4.70 [1.14, 8.31] |
| Contra | 45 | 0.6690 | 0.7255 | −5.64 [−14.96, 3.61] | 0.7078 | −3.88 [−11.03, 2.73] |

Differences are EviHGT minus HGTDR in percentage points. The [paper analysis](../experiments/paper/paired_AP.csv) uses 10,000 paired disease bootstrap draws (seed 20261213), conditional on the trained models, candidate sets and split.

<img src="figures/paper/Figure3-en.svg" alt="Treatment support for held-out diseases" width="100%">

In the first ten positions per disease, EviHGT retrieved 777 Support positives, compared with 696 for HGTDR at epoch 300 and 724 for the development-selected model. At epoch 300, the two methods shared 502 positives. EviHGT alone retrieved 275 and HGTDR alone 194 in this two-model comparison. [Counts by K](../experiments/paper/cold_topk.csv) · [Three-way overlap](../experiments/paper/cold_top10_overlap.csv)

<img src="figures/paper/FigureS8-en.svg" alt="Overlap of recorded positives in the top ten" width="100%">

## Within-fold holdouts

Each fold excluded its held-out pairs from both fitting and development. Table 1 covers 1,905 Support and 215 Contra diseases. HGTDR had the highest AP for both tasks (0.8734 and 0.9185). EviHGT exceeded HGT-D1 by 3.21 Support AP points and 1.62 Contra AP points. The Contra interval included zero. [All methods](../experiments/paper/#within-fold-holdouts)

Figure 6 contrasts disease groups with different positive fractions, the effect of matching training drug degree within disease and fold, and AP differences from PairMLP-D1 across holdout types.

<img src="figures/paper/Figure6-en.svg" alt="Candidate composition and holdout definitions" width="100%">

## Paired retraining and paths

Figure 4 shows the change from each ablation to FULL on two folds with two initializations each. Removing path fusion lowered Support AP in all four runs. Figure 5 measures path availability and the score changes caused by deleting individual paths from a trained model. No held-out disease had an available path. [Interventions and coverage](../experiments/paper/#components-and-paths)

<img src="figures/paper/Figure4-en.svg" alt="Four paired retraining comparisons" width="100%">

<img src="figures/paper/Figure5-en.svg" alt="Evidence coverage and path deletion" width="100%">

## Candidate rankings

The three development examples illustrate a gain, a decrease and a tie in AP relative to HGT-D1. The literature review left all 16 unlabeled candidates unchanged. [Case selection and results](../experiments/paper/#candidate-review)

<img src="figures/paper/Figure7-en.svg" alt="Candidate ranks for three diseases" width="100%">

## Inner development results

The five R0 development folds in Supplementary Table S1 cover 1,697 Support and 314 Contra diseases. EviHGT uses its fixed endpoint. The two HGTDR fits use their respective development panels to select checkpoints. [Metrics and methods](../README.md#development-results) · [Fold ledger](../experiments/audit/)

<img src="figures/paper/FigureS1-en.svg" alt="Inner development protocol" width="100%">

<img src="figures/paper/FigureS2-en.svg" alt="Training loss by sampling phase" width="100%">

<img src="figures/paper/FigureS3-en.svg" alt="Development ROC and precision–recall curves" width="100%">

<img src="figures/paper/FigureS4-en.svg" alt="Development metrics by fold" width="100%">

In Figure S5 the vertical axis gives the fraction of diseases with an AP difference no greater than the horizontal coordinate. For Support, EviHGT had higher AP than HGT-D1 on 793 diseases, tied on 585 and had lower AP on 319.

<img src="figures/paper/FigureS5-en.svg" alt="Per-disease AP differences" width="100%">

Figure S6 groups lists by candidate count. A disease may enter different groups in different folds. Figure S7 compares disease weighting with equal fold weighting in the Contra task.

<img src="figures/paper/FigureS6-en.svg" alt="AP and NDCG@10 by candidate count" width="100%">

<img src="figures/paper/FigureS7-en.svg" alt="Contra AP and fold coverage" width="100%">
