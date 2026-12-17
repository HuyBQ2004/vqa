# Public grading benchmarks and fixed-answer sensitivity

All analyses in Round 5 are exploratory. Read plan.md before interpreting results. The archive preserves the original outputs and marks each automatic endpoint separately. A physician label belongs only to the corresponding published MORQA response.

## PathVQA and MORQA

From major_revision/round5 in a fresh checkout run the following with the parent Python environment (../versions.txt).

    python verify.py
    python semantic.py

The first command verifies the archived files without downloading medical data. The second retrieves the [published ratings](https://osf.io/kcv2n/) if absent, verifies their digest via the Round 4 reader, and recomputes the analyses using the saved evaluator scores. Follow ../round4/README.md for RAD_DATA and source terms. Keep a fresh copy before regenerating any output. CSV serialization may differ between environments.

The English wound-care evaluation from [Yim et al.](https://aclanthology.org/2026.lrec-1.396/) contains three systems per encounter. Positive means joint full overall credit. Secondary evaluation uses joint full factual credit. The entire encounter is assigned to development (62 cases) or evaluation (31 cases). selection.json records the choice by development AUROC and per-method thresholds by development balanced accuracy. Ties favor the larger threshold. validation.csv includes the diagnostic with only the first reference. The selected BERTScore rule had weak held-out discrimination. No rule has established clinical validity for the new model outputs.

The PathVQA transfer keeps the original generated answers and M1/M2 scores. Exact hits and binary decisions are preserved. Only open mismatches may be reclassified. The zero-based row in path_labels.csv indexes ../audit_test.csv. The five rows per cohort in path_metrics.csv include AUROCs, AURCs, risk at 25%, 50% and 75% coverage and maximal coverage at 20% and 30% risk. path_curves.csv.gz contains every retained prefix. Use stable file order for ties. BERTScore is the selected method and appears only once per cohort.

## Regeneration of evaluator scores

Use the MeSH 2026 file already specified in ../round2, transformers 5.27.1 and bert-score 0.3.13. On the Windows CPU setup we installed the latter with python -m pip install --no-deps bert-score==0.3.13 --target "%TEMP%/vqa5/pkg" from cmd with its dependencies already installed. The Windows llama.cpp b13361 installation from ../round3 supplies the judge runtime. Use a separate copy without judge.csv for a fresh run. Existing keys are skipped on resume.

    python models.py
    python pairs.py
    python lex.py
    python bert.py
    python judge.py
    python semantic.py

Pinned models are [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be) and [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67). Each key is SHA-256 of a candidate/reference JSON pair. Scores are reused for identical pairs. BERTScore uses layer 5 with uniform weights and no rescaling. The judge uses a fixed text-only prompt and two-token logit normalization. Both learned scores are set to zero on blank input. No question, image or physician grade is included in either model input. The judge and the encoder run locally. Individual clinical narratives, ratings, images and model weights are excluded.
