# Failure detection in medical VQA

Reproduction package for *Visual Sensitivity for Failure Detection in Medical VQA — A Controlled Study of Question Mix and Image Dependence*. The primary PathVQA test includes 6,109 questions on 858 images. Adding mean-color sensitivity to the joint uncertainty baseline changes correctness AUROC by +0.000125 (paired 95% image-bootstrap interval -0.000051 to +0.000300).

## Combined artifact for all five revisions

[Download all rounds](https://github.com/HuyBQ2004/vqa/archive/refs/heads/main.zip) or clone this repository. This is the complete artifact. The smaller MedVQA_reproducibility.zip file is retained as the original frozen baseline.

* [Guide and version history](combined/README.md)
* [Evidence for the twelve review topics](combined/index.tsv)
* [Concordance of original and final reference numbers](combined/references.tsv)

Run python combined/verify_all.py using the environment in major_revision/versions.txt. The offline check covers the original ZIP contents, the four additional manifests and saved-score checks.

## Round 5

The [new analyses](major_revision/round5/README.md) include [held-out MORQA evaluation](major_revision/round5/validation.csv), [fixed-score PathVQA results](major_revision/round5/path_metrics.csv) and [local VQA-RAD edits with two generators](major_revision/round5/rad_vlm_metrics.csv). BERTScore was selected on development but discriminated weakly on held-out encounters. The transferred labels are automatic. VQA-RAD uses 38 calibration questions and 111 test questions on 20 separate images. Run python verify.py from major_revision/round5 to check the saved scores.

## Round 4

The [external evaluations](major_revision/round4/README.md) include [MedGemma and LLaVA-Med outputs](major_revision/round4/rad12/metrics.csv) on 88 VQA-RAD questions and an [independent scoring analysis](major_revision/round4/morqa_summary.csv) of 279 published wound-care answers with two physician ratings. The physicians evaluated the systems in MORQA. The local model outputs have reference-based scores only. A [Round 3 replay](major_revision/round4/audit3.json) verified 161 files before and after reanalysis.

## Round 3

The [third-round release](major_revision/round3/README.md) includes an expanded MedGemma and LLaVA-Med pilot with six new test images and four calibration images, a separate plan for 100 test images, five-fold liver controls, uncertainty-matched question interactions and mathematical bounds for label changes. See [pilot results](major_revision/round3/pilot_vlm_metrics.csv) and [control contrasts](major_revision/round3/interaction.csv). The 100-image PathVQA run is a plan. The later analyses use previously published physician ratings on different systems.

## Round 2

The [Round 2 analyses](major_revision/round2/README.md) include a four-image PathVQA pilot, repeated GRU training seeds, segmentation and question controls, within-modality shuffling, and a MeSH lexical check. Run score.py in that directory to recompute [the pilot results](major_revision/round2/vlm_metrics.csv). The pilot does not establish performance on a larger population. The sampling forms document the original proposal. The later work uses published MORQA ratings.

## Original revision archive

[Download the reproducibility package](https://github.com/HuyBQ2004/vqa/raw/main/MedVQA_reproducibility.zip) | [SHA-256](MedVQA_reproducibility.zip.sha256) | [Reanalysis instructions](major_revision/REANALYSIS.md)

The ZIP preserves the original analysis snapshot, including checksums for 98 files. The repository also provides a standalone verification script below. For the new analyses, follow the reanalysis instructions either in the extracted archive or in this checkout.

- [Question groups and feature ablations](major_revision/strata.csv), [correlations](major_revision/rho.csv) and [per-question scores](major_revision/audit_test.csv)
- [Image shuffling](major_revision/shuffled.csv) and [control matching](major_revision/controls.csv)
- [MedGemma and LLaVA-Med pilot](major_revision/pilot_scored.csv) on four SLAKE images with one repeated question. This is a generation check only. The [expert review form](major_revision/expert_form.csv) is unscored.

The new analyses are exploratory. The primary protocol and original predictions remain unchanged. The archived VQA-RAD seeds are 2026, 2027 and 2028.

## Verify the primary result from saved predictions

From the repository root, create a Python 3.14 environment, activate it, then run the following commands. The verification runs on CPU using the included CSV. It recalculates paired AUROC and the confidence limits over 5,000 image-cluster draws and compares them with the published results.

    python -m pip install numpy==2.5.4 pandas==3.1.0 scipy==1.18.1 scikit-learn==1.10.0
    python major_revision/verify_primary.py

## Refit models and regenerate predictions

    python -m pip install -r major_revision/requirements.txt

Follow the [experiment instructions](major_revision/README.md) for the input layout, external weight revisions, dataset checksums and run commands. Replace DATA in those commands with the actual directory. Extract the bundled medvqa_audit_inputs.zip there. Download [SLAKE 1.0 from its authors](https://www.med-vqa.com/slake/) for the SLAKE image experiments. The PathVQA generator uses only the seven pinned PathVQA shards and the ResNet weights. Rerunning the experiments writes to the corresponding major_revision CSV files.

The [protocol](major_revision/protocol.md) specifies the primary operator, margin and precision target. The [prediction table](major_revision/pathvqa_predictions.csv) and [split manifest](major_revision/pathvqa_manifest.csv) permit independent reanalysis.

## Earlier experiments

The historical baseline notebook is 01-medvqa-baseline.ipynb. To rerun the subsequent classifier and localization experiments in Kaggle, attach medvqa_audit_inputs.zip and the original SLAKE images as inputs to SLAKE_reviewer_experiments.ipynb, enable internet for public encoder weights and run the cells in order. The standalone Python modules and extended_results directory contain the corresponding analyses and archived outputs. The included audit archive supplies the aligned embeddings, CE head, manifests and attribution maps used by these experiments.
