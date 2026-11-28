# Released data

The release includes processed association encoder inputs, complete association pair labels/splits, continuous prediction scores, node-level evaluation labels, and real performance observations. It does not include Kubernetes credentials, raw Sysdig streams, Audit payloads, capture archives, private graph databases, pretrained weights, or Word2Vec binaries.

## Association

`data/association/query_catalog.jsonl` defines thirteen permission queries. `training_input/` is the only directory consumed by the loss-study trainer. Calibration and Evaluation inputs/pairs are separate. `split_manifest.csv` records execution groups, feature hashes and Audit identifiers; identifiers are provenance references, not Audit payloads or input features. `source_capabilities.jsonl` retains non-secret permission-card metadata. Labels mean Audit-verified target usage or successful non-target controls, not attack/benign classes.

`results/association/` contains all nineteen fits' numerical outputs, continuous scores, calibration parameters, train traces and gradient probes. Weights are not included; the processed corpus is sufficient to retrain A. Exact execution commands and core defaults are available in the training contracts and `configurations.csv`.

## Runtime

Each file in `results/runtime/scores/` has `node_id,round_id,split,label,anomaly_score,predicted_label`. The larger-is-more-anomalous convention is unchanged. The exported fixed labeled population has already excluded unknown nodes by the original GT policy; it was not chosen by intersecting the models' available predictions. No node labels are reconstructed from aggregate metrics.

The raw graph/cache is not reproducible from a score table. Frozen detector replay requires a compatible cache and the model/Word2Vec files identified by the published hashes. The repository therefore supports full metric recomputation and A retraining, but does not claim self-contained full-data B retraining or raw-log reconstruction.

Historical orchestration sources are retained for provenance, including component controls. Their original cache locations and controlled recollection templates are not supplied. They should not be executed against a live Kubernetes cluster without separately prepared inputs and explicit lab authorization. The portable commands in the root README do not execute cluster operations.

## Efficiency

`rq4_event_scaling_raw.csv` contains sixty measured checkpoints, not interpolated points. The statistics table contains time means, sample SDs and intervals, and mean/SD/maximum of cumulative peak RSS. `runs/` and `rq4_process_telemetry.csv` retain per-repetition evidence. Figure lines use mean process peaks, not maximum-across-run values.

## Publication transformations

Local experiment-root prefixes are replaced by `${PROJECT_ROOT}` or `${WORKSPACE_ROOT}` in metadata and logs; the local account's home directory is replaced by `${HOME}`. Numerical scores and labels are not altered. `EXPORT_MANIFEST.csv` records source and published hashes for copied artifacts. Source workspace names retained in relative provenance identifiers are historical identifiers, not credentials.

## Limitations

The main detector is a frozen historical result with prior test-set exposure during method development. Its component results are not multi-seed detection claims. The new A study fixes exact feature overlap but still has within-split repetition and shared static fixtures. The archive should not be described as proving cross-cluster or unseen-permission generalization. No artificial improvements or reconstructed pseudo-scores are included.
