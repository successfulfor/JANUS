# Third-party notices

`baselines/orthrus/src/{encoders,decoders,temporal}.py` are the existing vendored runtime neural components used by JANUS. Their original upstream README and license are preserved in `baselines/orthrus/`. JANUS source comments identify the local import-isolation adaptations. These files are not presented as new JANUS contributions.

PyTorch, PyTorch Geometric, NumPy, SciPy, scikit-learn, Gensim and Matplotlib are dependencies distributed separately under their respective licenses. Third-party runtime-comparison scores describe the project adapters documented in `config/runtime_evaluation.json`; the release does not redistribute all upstream baseline implementations.

Publication to this repository does not choose a new license for original JANUS code, data, or trained artifacts. The repository owner must specify any broader reuse grant.
