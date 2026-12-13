# Failure detection in medical VQA

Reproduction package for *Assessing the Incremental Value of Visual Sensitivity for Failure Detection in Medical VQA*. The primary PathVQA test includes 6,109 questions on 858 images. Adding mean-color sensitivity to the joint uncertainty baseline changes correctness AUROC by +0.000125 (paired 95% image-bootstrap interval -0.000051 to +0.000300).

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
