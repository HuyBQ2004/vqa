# Combined reproduction package

The directory structure preserves the original script dependencies. Use the entire repository. See [the evidence index](index.tsv) for the exact files supporting each review topic and [the reference concordance](references.tsv) for the manuscript citation order.

## Offline checks

Run python combined/verify_all.py from the root after installing the dependencies in major_revision/versions.txt. The script checks 412 manifest entries across the original archive and four additional directories, checks the evidence paths, recomputes the primary paired AUROC and checks the Round 5 label, ranking and selective-prediction outputs. The manifest count includes versioned files. This check does not repeat model training or large-model inference.

## Frozen studies and analysis directories

|Version|Commit|Coverage|Instructions|
|---|---|---|---|
|1|c20bab9330dbd82bb8f0370bf630af992c82cc56|Original comparison, AUROC decomposition and ablation|[Base](../major_revision/REANALYSIS.md)|
|2|8f710b92d64bf4efc3dd342731efb206ce4f94ba|Training seeds, initial VLMs, anatomy and shuffling|[Round 2](../major_revision/round2/README.md)|
|3|bfb40989e49161d6296d778cdf4de2fee24b48bf|Image folds, matched controls and a second PathVQA pilot|[Round 3](../major_revision/round3/README.md)|
|4|08dda6045d7c82e8242659781d9c269aa6ea489b|Global image exchange and physician scores for other systems|[Round 4](../major_revision/round4/README.md)|
|5|8c7feb006263d707a5f958195076fa1aaf16d755|Paired local edits, held-out grading and fixed rankings|[Round 5](../major_revision/round5/README.md)|

The primary outcome uses 6,109 PathVQA answers on 858 images. The two small PathVQA pilots have different prompts and selectors. The VQA-RAD global check uses 88 questions on 12 images. The local experiment uses 38 calibration questions on six images and 111 test questions on 14 other images. Never pool these experiments to estimate a single effect. The same-organ analyses can reuse images across folds and earlier subsets.

The 153 sampled PathVQA answers have no physician grades. The later work uses two physician scores on each of 279 published MORQA responses. The selected BERTScore threshold had weak held-out performance. Automatic relabeling on PathVQA is exploratory. No clinical rating was transferred to the local outputs. Private forms, clinical narratives, raw images and external weights are outside this package. Consult the linked instructions and original data terms for new inference.
