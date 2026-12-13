# Held-out validation audit / data provenance

This update integrates the *existing* Kaggle inference predictions from `medvqa_full_backup.zip`, with corrected 51 in-vocabulary QA metrics from `heldout_v3_review`. The original single-control analysis reused those predictions. The extended audit performs new image-model inference.

- Strict matched validation set: 52 QA / 44 images. One excluded QA: `Mass, Atelectasis`, class id -1, outside the 205-class vocabulary.
- Main in-vocabulary comparison: 51 QA / 43 image clusters, 25 correct.
- One translated area/shape-matched control per QA; not five controls.
- Ground-truth-answer-conditioned region selection; not deployable at inference.
- 5,000 paired image-cluster bootstrap replicates, seed 2026.
- AUROC = 0.7600 vs 0.5615, confidence vs Delta KL.
- AURC = 0.28656 vs 0.44072, confidence vs Delta KL.
- ΔAURC = +0.15416, 95% cluster CI +0.00591 to +0.29240.
- The same validation set was previously examined for grounding: exploratory, not untouched confirmatory.
- Two correctness calibrators fitted on 265 training questions were evaluated on the same 51 validation questions. Adding signed log-transformed Delta KL changed AUROC by -0.0277 (95% paired image-cluster interval -0.1216 to +0.0526). The five-control test and grouped replication are distinct experiments. See the revised manuscript and extended_results.
