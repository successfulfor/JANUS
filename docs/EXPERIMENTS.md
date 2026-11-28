# Experiment protocols

## Main node detection

`results/runtime/scores/` contains all six methods on the same 20,495 labeled nodes: 1,535 malicious and 18,960 benign. Node identifiers, labels, continuous scores, and frozen binary predictions are retained. The verifier refuses missing nodes, changed labels, duplicate IDs, or nonfinite scores rather than shrinking to a method intersection.

The frozen JANUS result is TP=877, FP=2332, FN=658, TN=16628, F1=0.3697301855 and MCC=0.3247494797. Its original adapted ORTHRUS comparison is TP=661, FP=2198, FN=874, TN=16762, F1=0.3008648157 and MCC=0.2390837368. That external baseline is not JANUS's internal permission-off control. External methods are dataset adapters, not claims of byte-identical official end-to-end pipelines. Their score provenance is retained in `config/runtime_evaluation.json`.

Average precision is `average_precision_score`; trapezoidal PR-AUC is stored separately. The main JANUS score includes causal creation-time inheritance, whereas the external adapted runtime baseline retains its original incident-max result. Internal component comparisons use the same internal scoring convention. Thresholds are frozen benign-validation working points; test labels are not used by the release verifier for selection.

## Detection component controls

`results/ablation/metrics.csv` retains Full, removal of the static permission branch, TF-IDF association replacement, concatenation replacement of gated fusion, and the separate global/uniform-event-weight control. Full MCC is 0.324749; the uniform-event-weight control is 0.324059. This small difference does not establish a strong independent contribution from nonuniform event weighting. TF-IDF replacement changes both matching and event weighting, so it is not a pure single-parameter attention ablation. These are single-seed historical detection experiments.

## New association corpus and loss experiments

The new corpus has Training/Calibration/Evaluation window counts 936/468/468 and thirteen distinct encoded permission meanings. There are 12,168/6,084/6,084 complete query–window pairs, with 468/234/234 positives. The original predeclared target/control execution pairs stay together. Identical full encoded event sequences do not cross splits under the actual Training-only vocabulary. Within-split duplicate sequences remain: 61/31/41 unique patterns. Static fixture identities can be shared across splits.

Training uses kubectl contexts; Calibration and Evaluation use different HTTPS contexts. This tests held-out executor patterns for known permission meanings, not unseen workload identities or unseen permissions. Recall@k is multi-positive recall, not Hit@k; each evaluation query has eighteen positives, so maximum Recall@1 is 1/18.

All nineteen models use fixed final epoch 50, d=128, T=0.12, hard-negative ratio=0.5, batch size=24, AdamW learning rate=0.001, and weight decay=0.0001. There are thirteen primary fits: four objectives plus nine additional single-weight settings, sharing the default once. Four additional fits repeat the predeclared Full and weaker-BCE configuration at seeds 43/44; two vary margin to 0.05/0.30. Evaluation results do not select a replacement model.

The default seed-42 model achieves association F1=0.957684, AP=0.926775, MRR=0.923440. BM25 achieves F1=0.898129, AP=0.958213, MRR=1.0. Full three-seed F1 is 0.806524 ± 0.130960; weaker BCE weight 0.25 gives 0.867463 ± 0.094003. These observations do not establish stable superiority to BM25 or an improvement in B.

Older embedding-dimension, temperature, hard-negative-ratio, and inference-neighbor sweeps remain in `results/historical_sensitivity/`. They used older populations/protocols and must not be merged with the new feature-disjoint study. Older association validation was heavily feature-overlapping; its near-perfect retrieval metrics are not independent generalization evidence.

## Matched computational efficiency

The corrected Figure 5 compares the same frozen JANUS backbone, weights, Word2Vec model, four-dimensional relation features, and 128-dimensional node representation. Permission-off skips permission-vector SQL payload reads, context maintenance, projection, gating and residual, rather than appending 128 zero features. Both modes retain the same model assets in memory. This is an efficiency ablation, not a newly trained no-permission accuracy baseline.

Six balanced pairs process the same 775,044 benign validation events. Each process warms the first validation round, then times the complete validation replay. Measurements at 155009/310018/465026/620035/775044 events retain the original batches. Intermediate points include batch-wide work already performed for the checkpoint's batch; the final point includes finalization.

Full-scale mean ± sample SD is 203.665838 ± 0.808482 s without permissions and 235.689326 ± 1.703743 s for JANUS. The paired difference is 32.023487 s, 95% t interval [29.939268,34.107707] s: 15.723544% ratio-of-mean overhead. Mean cumulative process-peak RSS is 561.341797/664.602865 MiB. No slow repetition is removed. Association precomputation is outside the timer, while replay-time evidence reads and state work are inside.

Peak RSS includes imports, model loading and warmup. Time excludes those stages. Core affinity does not provide CPU isolation. Stage timers, GC, faults, scheduler and load diagnostics are available; the fusion timer is nested inside forward time and must not be added twice. Original measurement scripts are retained under `experiments/efficiency/` for audit; their private-cache paths require the original environment. Result verification and plotting use only released measurements.

## Recorded environment

New A and RQ4 records specify Python 3.11.15 and PyTorch 2.9.1+cpu; RQ4 uses PyTorch Geometric 2.7.0, one CPU thread, pinned to logical CPU 0. The recorded efficiency host has two Intel Xeon Silver 4114 processors at 2.20 GHz, twenty physical cores, forty logical processors and 125 GiB OS-reported RAM, with Linux kernel 5.15.0-139-generic. GPU hardware and host distribution are not established by these records. CUDA acceleration was not used. Historical training versions not separately captured are not inferred from the later environment.

## Separate static supplement

`results/static_supplement/` retains KubeLinter 0.7.6 and Kubescape 4.0.11 rescan/profile summaries and their original benign-quantile working points. These evaluate a separate 4,338-process test cohort with 4,248 malicious and ninety benign processes, not the 20,495-node runtime population. The summaries contain actual recorded values, including zero-alert settings. Some historical manuscript static-table numbers differ from the later rescan records; this release does not alter records to match manuscript numbers or imply a matched comparison with the main detector. The raw scanner inputs and full static process mapping are not included, so the general result verifier does not claim to recompute this supplement.
