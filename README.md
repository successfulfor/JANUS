# JANUS

Research artifact for **JANUS: Permission-Guided Runtime Intrusion Detection in Kubernetes via Cross-Modal Association**.

JANUS combines static effective-permission analysis, permission–event association, and permission-conditioned runtime anomaly detection. Association evidence describes observed permission use; it is not an attack label.

## Frozen experiment tracks

| Track | Released result | Scope |
|---|---|---|
| Node detection | F1 0.369730; MCC 0.324749 | Frozen historical A+B, 20,495 labeled test nodes |
| Feature-disjoint association | Default seed-42 F1 0.957684; three-seed F1 0.806524 ± 0.130960 | Newly collected 1,872 windows; NOT substituted into the detection model |
| Matched detection efficiency | Permission-off 203.666 ± 0.808 s; JANUS 235.689 ± 1.704 s | Same frozen backbone; six paired replays of 775,044 benign events |

The new association model has not been evaluated inside the frozen detector. BM25 has higher association AP/MRR than the seed-42 JANUS model; the latter's higher F1 is not a claim of uniformly better retrieval. All nineteen association runs are retained, including weaker runs.

## Start with result verification

Python 3.11 is recommended. To recompute published detection metrics, check the association corpus and calibration thresholds, and validate all sixty efficiency checkpoints:

```bash
python -m pip install -r requirements-metrics.txt
python scripts/verify_results.py
```

To install the recorded neural experiment dependencies:

```bash
python -m pip install -r requirements.txt
```

The PyTorch wheel is CPU-only. CUDA is not required. See [the environment and evaluation protocol](docs/EXPERIMENTS.md) before comparing experiments.

## Method and data

- [Method](docs/METHOD.md): implemented static representation, association objectives, causal permission context, and node scoring.
- [Experiment protocols](docs/EXPERIMENTS.md): frozen main results, component controls, loss studies, and efficiency scope.
- [Data inventory](docs/DATA.md): what is included, exclusions, and reproducibility limits.
- `src/`: unchanged core method sources and their project-local import dependencies.
- `data/association/`: the processed feature-disjoint corpus and complete pair labels.
- `results/runtime/`: six methods' aligned node scores, labels, thresholds, and AP/PR-AUC results.
- `results/ablation/`: frozen node-detection component controls, including the uniform-event-weight control.
- `results/association/`: all nineteen retrained objectives/weights/seeds, full pair scores, loss traces, and gradient probes.
- `results/efficiency/`: raw measurements, telemetry, summaries, and the corrected Figure 5.
- `results/historical_sensitivity/`: older d/T/hard-negative/neighbor results, kept separate from the new corpus.
- `results/static_supplement/`: actual static-tool rescan/profile summaries on their separate process cohort; not mixed with the main runtime population.

## Association experiments

Retrain a predeclared configuration from the released processed training corpus, then evaluate using calibration-only threshold selection:

```bash
python experiments/association/run.py --configuration full_s42 --output /tmp/janus-full-s42
python experiments/association/evaluate.py --checkpoint /tmp/janus-full-s42/model/model.pt --output /tmp/janus-full-s42-evaluation
python experiments/association/evaluate.py --lexical --output /tmp/janus-lexical
```

`--all` runs all nineteen predeclared configurations sequentially. Outputs must be new directories; existing results are never overwritten. These commands perform CPU training only when explicitly invoked; verification does not train or run inference.

Replot the released observations without modifying the archived figures:

```bash
python scripts/plot_figure5.py --output /tmp/janus-figure5
python scripts/plot_runtime_pr.py --output /tmp/janus-runtime-pr
```

## Frozen detector replay

```bash
python experiments/run_frozen_detection.py --dataset /path/to/frozen/cache \
  --checkpoint /path/to/permission_causal_prior_source.pt \
  --word2vec /path/to/attributes.word2vec --output /tmp/janus-node-scores.csv
```

This requires the original compatible `graph.sqlite` and precomputed association cache, which are not included. The script verifies the checkpoint and Word2Vec identifiers and uses the published scoring rule and threshold without retuning. It does not reconstruct the original raw dataset from the released node-score table.

## Attribution and licensing

The runtime backbone reuses the vendored ORTHRUS neural components. Their upstream license and attribution are retained in `baselines/orthrus/`; see [third-party notices](THIRD_PARTY_NOTICES.md). No blanket license for original JANUS code or data is newly granted by this artifact snapshot. Contact the repository owner for reuse terms.

Raw captures, Audit payloads, Kubernetes credentials, access tokens, pretrained weights, and graph databases are intentionally not committed. `EXPORT_MANIFEST.csv` records source/published hashes and local-path placeholder substitutions. No numerical results were adjusted for release.
