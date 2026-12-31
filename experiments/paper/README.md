# Paper results and evaluation protocol

[中文指南](README.zh-CN.md) · [Bilingual figures](../../docs/manuscript_figures.md) · [Experiment commands](../README.md)

## Held-out diseases

Table 1 compares fixed endpoints for two distinct holdout designs. On the disease holdout, training and inference omit all edges incident to held-out diseases. The only candidates for each disease are the recorded positives and 64 sampled unlabeled drugs. EviHGT ran for three cycles and each task-specific HGTDR model ran for 300 epochs. Differences below are EviHGT minus HGTDR in AP percentage points.

| Task | Diseases | EviHGT | PairMLP-D1 | HGTDR | Δ [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Support | 196 | 0.5703 | 0.5378 | 0.5129 | +5.74 [2.05, 9.60] |
| Contra | 45 | 0.6690 | 0.6009 | 0.7255 | −5.64 [−14.96, 3.61] |

[Figure 3](../../docs/figures/paper/Figure3-en.svg) compares the Support rankings. EviHGT retrieved more positives at every K from 1 to 10 than either HGTDR checkpoint. At K = 10 it retrieved 777 positives, 81 more than HGTDR at epoch 300 and 53 more than HGTDR at epoch 149. The latter checkpoint maximized development AUC. [Figure S8](../../docs/figures/paper/FigureS8-en.svg) counts the disjoint intersections of the top-ten positives for EviHGT, PairMLP-D1 and HGTDR at epoch 300.

Table 3 stratifies the 196 held-out diseases by the fraction of Support positives. AP includes recorded positives at all ranks. The last column counts those in the first ten positions.

| Positive fraction | Diseases | Random AP | EviHGT AP | HGTDR AP | Δ [95% CI] | Top-ten positives, EviHGT / HGTDR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| <25% | 165 | 0.1165 | 0.5242 | 0.4699 | +5.43 [0.94, 9.86] | 495 / 426 |
| 25–<50% | 21 | 0.3591 | 0.7801 | 0.7048 | +7.54 [3.06, 12.25] | 185 / 173 |
| ≥50% | 10 | 0.6111 | 0.8898 | 0.8198 | +7.00 [1.28, 12.14] | 97 / 97 |

## Within-fold holdouts

The pair holdout in Table 1 uses five R0 folds. The checkpoint rule was fixed before scoring pairs excluded from both training and inner development in that fold. Support includes recorded indications that cite DrugCentral directly or reach at least phase II, including investigational uses. Contra positives are recorded contraindications. Both tasks use the same unlabeled candidates (U) within a fold.

The five folds partition 28,968 Support positives and 55,055 U. Contra positives are sampled separately in each fold, giving 1,804 held-out occurrences of 1,655 distinct pairs. Pairs can enter training or development in other folds. These are internal estimates. The sealed final set remained unused. [Split counts](split_counts.csv)

Each R0 fold retained 2,649,456 of the 9,734,774 disease–gene facts in the merged graph. For each retained fact, we replaced the original evidence with one record aggregating the allowed sources from Open Targets 25.06.

EviHGT, HGT-D1 and PairMLP-D1 use the same endpoint features (SideInfo and frozen D1 vectors), sampling schedule and pairwise loss. Three passes over the positives take 20,421 to 20,568 updates per fold for each model. HGT-D1 uses the typed query graph. PairMLP-D1 uses only the two endpoints. Neither baseline reads fact-level evidence. In each baseline, the two tasks share a hidden layer and have separate linear outputs. In EviHGT, each prediction head has its own hidden layer.

Each task-specific HGTDR model uses the final epoch (300), sampling as many U as positives per pass and assigning U a zero target in weighted binary cross-entropy. This gives 2,700 Support or 1,200 Contra updates per fold. Scoring uses scheduled endpoints throughout, with different computational budgets across training methods. Popularity scores each drug by log(1 + n), where n counts diseases with a training positive for the drug and task.

We score a disease in a fold only when both a positive (P) and a U are present. AP uses the task logit and evaluates exact ties together. We average over eligible folds within disease, then weight diseases equally. Support covers 1,905 diseases with 28,792 P and 38,887 U occurrences. Contra covers 215 diseases with 1,523 P and 3,450 U occurrences. Δ is EviHGT minus the comparator in AP percentage points, calculated before rounding. The 95% intervals use the 2.5th and 97.5th percentiles of 10,000 paired disease bootstrap draws with replacement (seed 20261213). They condition on the fits, splits and candidates, exclude retraining variability and have no multiplicity adjustment.

| Method | Support AP | Δ Support [95% CI] | Contra AP | Δ Contra [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| EviHGT | 0.8395 | — | 0.8796 | — |
| HGT-D1 | 0.8074 | +3.21 [2.49, 3.94] | 0.8633 | +1.62 [−0.68, 3.99] |
| PairMLP-D1 | 0.7830 | +5.65 [4.87, 6.44] | 0.8511 | +2.85 [0.15, 5.49] |
| HGTDR (per task) | **0.8734** | −3.39 [−4.20, −2.61] | **0.9185** | −3.90 [−6.07, −1.72] |
| Popularity | 0.7526 | +8.69 [7.83, 9.52] | 0.8962 | −1.66 [−4.36, 1.09] |

## Candidate composition and recurring positives

The within-fold analyses in Supplementary Section S3 start from the original candidates with the same fitted models. The UMLS screen excludes pairs where a clinical edge joins the drug to a phenotype sharing a UMLS concept with the disease. Degree matching pairs P and U 1:1 within disease, fold and training drug-degree band (0, 1, 2–4, 5–9, 10–19, 20–49 or ≥50).

The DrugCentral subset keeps all U and only Support positives that cite DrugCentral directly. These positives span 613 diseases. The AP estimates cover the 606 diseases with at least one retained positive and one U in the same fold.

| Task | Subset | Diseases | EviHGT | HGT-D1 | HGTDR | Δ vs. HGT-D1 [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Support | All | 1,905 | 0.8395 | 0.8074 | 0.8734 | +3.21 [2.49, 3.94] |
| Support | UMLS screen | 1,890 | 0.8399 | 0.8073 | 0.8737 | +3.26 [2.54, 3.98] |
| Support | DrugCentral | 606 | 0.8080 | 0.7761 | 0.8373 | +3.19 [1.61, 4.80] |
| Support | Degree matched | 1,442 | 0.8764 | 0.8420 | 0.9040 | +3.44 [2.54, 4.34] |
| Contra | All | 215 | 0.8796 | 0.8633 | 0.9185 | +1.62 [−0.68, 3.99] |
| Contra | UMLS screen | 173 | 0.8823 | 0.8634 | 0.9134 | +1.89 [−0.84, 4.62] |
| Contra | Degree matched | 87 | 0.8139 | 0.7874 | 0.8278 | +2.66 [−3.45, 8.57] |

For the within-fold results in Supplementary Section S3, we group each disease and fold by its fraction of positives. A disease can contribute to different strata across folds. Random gives expected AP under a uniform permutation of the candidates. For a list of n candidates, we set k = n in Eq. (4) of [Manzhos et al.](https://doi.org/10.15559/26-vmsta298). The `Pfrac_*` rows in [rankings.csv](rankings.csv) record these strata.

| Task | P fraction | Diseases | Random | Popularity | PairMLP-D1 | HGT-D1 | EviHGT | HGTDR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Support | <25% | 1,323 | 0.3796 | 0.7063 | 0.7389 | 0.7671 | 0.8018 | 0.8440 |
| Support | 25–<50% | 590 | 0.4815 | 0.8020 | 0.8316 | 0.8504 | 0.8849 | 0.9119 |
| Support | ≥50% | 297 | 0.7003 | 0.8891 | 0.9133 | 0.9215 | 0.9405 | 0.9546 |
| Contra | <25% | 186 | 0.3802 | 0.8855 | 0.8315 | 0.8574 | 0.8674 | 0.9042 |
| Contra | 25–<50% | 115 | 0.4710 | 0.9204 | 0.8836 | 0.8906 | 0.8982 | 0.9408 |
| Contra | ≥50% | 25 | 0.6470 | 0.9743 | 0.9585 | 0.9656 | 0.9710 | 0.9818 |

EviHGT trailed Popularity by 1.66 Contra AP points on the full panel and led it by 13.82 points after degree matching. Matching retained 142 P–U pairs in 87 diseases.

Of the distinct Contra positives, 142 recurred across folds. Keeping each pair's first occurrence, keeping its last occurrence or excluding every recurring positive gave +1.86, +1.55 and +1.50 AP points over HGT-D1. All three intervals included zero. We reassessed eligibility in each disease and fold after filtering. [Repeat checks in Supplementary Section S10](contra_repeats.csv)

## Components and paths

Table 2 and [Figure 4](../../docs/figures/paper/Figure4-en.svg) compare two initializations each on the R0F2 and R0F3 inner panels. Each comparison holds sample order, membership and the three-cycle budget fixed. The model seeds were 1867477778 and 1557540731 for R0F2, and 214283396 and 1414462371 for R0F3. The estimator averages the eligible fold and seed combinations within each disease, then weights all 1,373 Support or 276 Contra diseases equally. [Individual runs](ablation_runs.csv)

| Training condition | Support AP | Δ Support [95% CI] | Contra AP | Δ Contra [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| EviHGT | 0.88095 | — | 0.90084 | — |
| Constant quality | 0.87755 | +0.34 [0.03, 0.65] | 0.90056 | +0.03 [−0.76, 0.83] |
| No provenance | 0.87559 | +0.54 [0.12, 0.95] | 0.89390 | +0.69 [−0.33, 1.73] |
| No evidence tokens | **0.88148** | −0.05 [−0.51, 0.40] | **0.90230** | −0.15 [−1.11, 0.82] |
| No path fusion | 0.87317 | +0.78 [0.33, 1.22] | 0.89532 | +0.55 [−0.30, 1.48] |

Constant quality assigns 0.25 to each applicable component and retains observation and applicability flags. The provenance intervention zeroes the encoder output in each record and in the final mean, including single-record facts. Removing only the evidence-token embeddings raised Support AP by 0.05 points and Contra AP by 0.15 points. Both intervals included zero. Keeping these tokens lets evidence types and mechanisms of action enter the record encoder. The experiment did not measure explanation quality.

In the paired retraining runs, the path branch still executed to preserve the order of dropout draws. Both heads read the graph representation directly. The public `NO_PATH` option skips the branch. Removing path fusion reduced Support AP in all four comparisons. All four Contra intervals include zero.

[Figure 5](../../docs/figures/paper/Figure5-en.svg) counts the five inner development folds, including panels missing a class. Paths occurred in 5,111/67,347 Support queries (7.59%) and 3,102/53,291 Contra queries (5.82%). No path step directly contained a polarity-applicable expression fact. Holding models and complete candidate panels fixed, bypassing fusion at inference lowered Support AP from 0.8733 to 0.8692, a difference of +0.41 [0.25, 0.58] points. Contra AP fell from 0.8960 to 0.8939, a difference of +0.21 [−0.19, 0.64]. Single-path deletion renormalizes the remaining weights and recomputes the gate and logit. Random deletion averages absolute changes over all single deletions. For queries with at least two paths, deleting the highest-weight path produced an absolute logit change above this mean in 78.19% of Support and 66.35% of Contra queries. [Coverage](coverage.csv) · [Single-path checks](path_deletion.csv) · [Fixed-model bypass](path_bypass.csv)

## Candidate review

Table 4 and [Figure 7](../../docs/figures/paper/Figure7-en.svg) use three R0F0 Support development panels selected from 265 eligible examples among 1,095 evaluable diseases. The examples cover an AP gain, a decrease and a tie relative to HGT-D1.

| Disease | Candidates/P/U | EviHGT AP | HGT-D1 AP | EviHGT NDCG@10 | HGT-D1 NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deep vein thrombosis | 10/4/6 | 0.7875 | 0.7470 | 0.9177 | 0.8838 |
| Central nervous system neoplasm | 18/12/6 | 0.9500 | 0.9792 | 1.0000 | 1.0000 |
| Mature B-cell neoplasm | 16/12/4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

All 16 unlabeled candidates were selected before the literature review. None of the records reviewed established efficacy for the specific drug entity, disease and treatment outcome together. All candidates retained their U labels. For example, the [review retrieved for C03](https://pubmed.ncbi.nlm.nih.gov/38977507/) discussed dasiglucagon, hypoglycemia and Alzheimer’s disease risk. It did not assess dasiglucagon for deep vein thrombosis. These examples illustrate ranking and review, without estimating a discovery rate.

## Entity holdouts and first-approval cohort

Table 5 uses a separate fit with seed 42 for each split. Edges incident to held-out entities are absent during training and inference. Static node features remain available. None of the test queries returned a path. Every evaluable disease has 64 U. Each difference below compares EviHGT with the endpoint-only PairMLP-D1.

| Holdout | Task | Diseases | P / U | EviHGT | PairMLP-D1 | Δ [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Disease | Support | 196 | 2,458 / 12,544 | 0.5703 | 0.5378 | +3.25 [0.57, 6.03] |
| Disease | Contra | 45 | 1,156 / 2,880 | 0.6690 | 0.6009 | +6.82 [2.60, 11.40] |
| Drug | Support | 859 | 2,833 / 54,976 | 0.3187 | 0.3398 | −2.11 [−3.70, −0.55] |
| Drug | Contra | 242 | 907 / 15,488 | 0.3546 | 0.4085 | −5.40 [−7.91, −2.91] |
| Drug and disease | Support | 86 | 226 / 5,504 | 0.3692 | 0.3715 | −0.23 [−4.56, 3.97] |
| Drug and disease | Contra | 26 | 120 / 1,664 | 0.3881 | 0.5005 | −11.24 [−22.48, 0.31] |
| First approval | Support | 390 | 849 / 24,960 | 0.1713 | 0.1683 | +0.30 [−1.71, 2.32] |
| First approval | Contra | 79 | 95 / 5,056 | 0.4532 | 0.2151 | +23.81 [17.41, 30.42] |

On held-out diseases, fixed-endpoint HGTDR achieved 0.5129 on Support and 0.7255 on Contra. The corresponding EviHGT differences were +5.74 [2.05, 9.60] and −5.64 [−14.96, 3.61] points. Restricting positives to direct DrugCentral records left 51 diseases and Support AP of 0.5133 for EviHGT, 0.5807 for PairMLP-D1 and 0.4315 for HGTDR. Selecting HGTDR checkpoints by development performance produced +4.70 and −3.88 points under the alternative rule in Supplementary Section S8. [Paired intervals for both checkpoint rules](../../docs/experiments.md#cold-disease-comparison)

The approval-year split used drugs first approved in 1939–2014 for training, 2015–2019 for development and 2020–2023 for testing. The test cohort contained 253 drugs. All years used the same graph and feature snapshot. This design cannot evaluate predictions at historical cutoffs. The 95 Contra positives involved 12 drugs. We removed each of these 12 drugs in turn from P and U and recomputed AP with the original scores. Removing the drug with 56 positives left 32 of 79 diseases evaluable and shifted the gap from +23.81 to −3.15 points. Before omission, the gap was +2.64 in these 32 diseases and +38.23 in the other 47. [Leave-one-drug-out results](cohort_omissions.csv)

<a id="sources"></a>

## Data, methods and related work

OptimusKG draws its expression presence and absence records from [Bgee](https://doi.org/10.1093/nar/gkae1118). We aggregate disease–gene evidence from eligible sources in [Open Targets](https://doi.org/10.1093/nar/gkae1128) 25.06.

Drug features include [Morgan fingerprints](https://doi.org/10.1021/ci100050t). Disease features include [Human Phenotype Ontology (HPO)](https://doi.org/10.1093/nar/gkad1005) associations. For each positive–unlabeled pair, we use the [RankNet](https://doi.org/10.1145/1102351.1102363) logistic loss at unit temperature and multiply it by 1/2.

[Nguyen et al.](https://doi.org/10.1038/s41540-025-00633-8) benchmarked heterogeneous network methods for drug repurposing. [BioPathNet](https://doi.org/10.1038/s41551-025-01598-z) uses multihop paths to predict indications and contraindications. [MRDGNN](https://doi.org/10.1016/j.compbiolchem.2026.109065) uses contraindication information when predicting indications. The introduction discusses all three studies. The comparisons in Table 1 exclude BioPathNet and MRDGNN.

## Files and checks

[Ranking summaries](rankings.csv) and [paired differences](paired_AP.csv) use the AP scale. Multiply differences by 100 for percentage points. `outer` denotes within-fold holdouts, `ablations` the two-fold, two-seed development study and `cold_disease_dev_selected` the disease holdout with development-selected HGTDR. `hgtdr` denotes separate task-specific fits and `cold_pair` is PairMLP-D1 on entity holdouts. P and U count eligible disease-fold occurrences once across seeds. `fit_diseases` counts initializations separately.

[Positive counts by K](cold_topk.csv) sum the positives retrieved per disease after breaking ties by drug ID. [Top-ten precision and recall](cold_top10.csv) are macro averages over diseases. Multiply P@10 by 10 and the number of diseases to recover the counts in Table 3. In [the overlap table](cold_top10_overlap.csv) a 1 means the method retrieved that positive in its top ten. Each positive appears in one combination per task.

Run from the repository root with Python 3.11 or later and the standard library.

```sh
python experiments/paper/verify.py
```

The command compares each aggregate CSV with its [published SHA-256](checksums.json) after normalizing line endings to LF. It also checks table keys, counts, differences, top-ten overlaps and intervention records. Per-candidate scores, licensed inputs and trained weights remain outside this repository. The summaries alone cannot refit the models or reconstruct all intervals. In the public [experiment runner](../README.md), `comparisons` uses inner development panels, `ablations` defaults to the two earlier runs and `cold` selects HGTDR on development data for the disease holdout. The outer scoring in Table 1, the paired retraining in Table 2 and the endpoint-only comparator in Table 5 used the research workflow.
