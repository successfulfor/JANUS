# Implemented method

## Static effective permissions

`src/static_analysis.py` resolves Kubernetes RBAC bindings and permission rules into effective capabilities, retaining their authorization provenance. The association encoder consumes a four-node Workload–ServiceAccount–Role–API-target representation. Node tokens and relation-aware aggregation are defined by `static_tokens`, `graph_batch`, and `PermissionGraphEncoder` in `src/train_association.py`. Names and UIDs are omitted from encoded tokens; retained provenance is not equivalent to proving which one of several equivalent authorization paths satisfied an API request.

Controlled API execution and Audit verification provide permission–window labels. They are usage/matching labels, not malicious/benign intrusion labels. Audit does not enter the neural runtime input.

## Permission–event association

The static encoder produces a normalized permission vector. The Sysdig encoder uses event-token embedding bags, positional features, a bidirectional GRU, and attention pooling to produce normalized chunk vectors. Executions are partitioned into nonoverlapping 32-event chunks. The window matching score is the maximum permission–chunk dot product divided by temperature T.

Training combines symmetric multi-positive contrastive loss, pairwise BCE through a learned affine matching head, and a hard-negative hinge ranking loss. Ranking uses unscaled cosine similarity with margin 0.15 by default. The dedicated loss-study trainer makes the three coefficients independently configurable; it does not normalize their magnitudes. Without BCE, its native affine probability head is frozen and is not treated as a trained probability estimator.

The new nineteen-run study uses a common pre-affine matching score for ranking and thresholded evaluation. Each method chooses its maximum-F1 threshold using Calibration only, with greatest-threshold tie breaking and score ≥ threshold. Calibration-only logistic probability mappings are used for comparable BCE/Brier diagnostics. These experimental calibration thresholds are not the historical detector's deployment rejection rule.

## Permission-conditioned runtime detector

`src/native_node_detection.py` implements the retained detector. Its active frozen settings are in `config/frozen_B_contract.json`, not every optional compatibility branch in the source. The main configuration uses two GraphTransformer layers, 128-dimensional node representations, and twenty historical neighbors. Historical relation features have width four.

For an event, the source's previously committed permission vector is projected to the node space and combined with the graph-encoded source using a sigmoid gate and an additive residual. The target embedding is not given the source permission residual in this branch. Permission evidence is not added as new provenance nodes or edges. The retained prior-source cache admits only same-context evidence within one second and is updated after prediction. It is not a general identity-reconstruction or permission-revocation oracle.

The detector is trained on benign behavior to predict event relations, not to classify attack labels. Relation negative log-likelihood supplies edge anomaly scores. Node scores take incident-event maxima; the frozen main result additionally inherits already observed parent scores at process creation. It does not use the parent's future maximum. The publication exposes this rule rather than silently equating it to the external runtime baseline's original incident-max scoring.

The historical detector uses its original frozen association checkpoint, whose identifier is recorded in `config/frozen_A.json`. The newly trained feature-disjoint association models have not been substituted into it. Improved association evaluation does not by itself establish improved intrusion detection.

## Source correspondence

| Component | Source |
|---|---|
| Static capability extraction | `src/static_analysis.py` |
| Pair construction and semantic fields | `src/build_pairs.py` |
| Permission and event encoders | `src/train_association.py` |
| Max-chunk association scoring | `src/train_association_v4.py` |
| Weighted loss-study training | `experiments/association/train.py`, `loss_helpers.py` |
| Historical event-prefix construction | `src/causal_permission_prefix.py` |
| Permission conditioning and node scoring | `src/native_node_detection.py` |

The core files are retained rather than refactored during publication. `EXPORT_MANIFEST.csv` makes that correspondence auditable.
