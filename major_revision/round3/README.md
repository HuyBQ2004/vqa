# Visual sensitivity for failure detection in medical VQA

This directory contains the third-round experiments. The primary study is unchanged. All new analyses are exploratory. The preceding public release is [8f710b9](https://github.com/HuyBQ2004/vqa/tree/8f710b92d64bf4efc3dd342731efb206ce4f94ba). Use the combined revision for the standalone synthetic reviewer test.

## Replay from archived outputs

Use Windows x64 and the Python environment in ../versions.txt. Run from major_revision/round3 in a fresh checkout. Hashes refer to the published files before regeneration. Version-dependent floating point and CSV differences may arise on replay.

    python verify.py
    python ../verify_primary.py
    python score.py pilot
    python robustness.py
    python bounds.py

If the primary verifier needs the parent working directory, run it from major_revision. The first command checks the two round manifests. The next commands recalculate the main outcome, pilot metrics and curves, control contrasts and label bounds. No images, clinical ratings or model downloads are needed for this replay. The primary verifier and the pilot replay use different samples.

## Medical generators

Read design.md and ../round2/README.md. Follow ../REANALYSIS.md for data and weight preparation, including the model-specific image projectors. Put the llama.cpp b13361 Windows x64 CPU libraries in the llama subdirectory of VQA_MODELS. The ctypes bindings are version specific. Set VQA_DATA to the directory with the original PathVQA shards and resnet.pth. The four expected model files and their checksums are in checkpoints.py. The LLaVA-Med projector hash describes our local conversion. No full-precision parity test is implied.

    python checkpoints.py
    python plan.py
    python select_cases.py
    python infer.py medgemma pilot
    python infer.py llava pilot
    python score.py pilot

The plan checks validation and test shard hashes, caches RGB inputs in %TEMP%/vqa_round3 and excludes all four previous pilot images. The row field is a zero-based position in ../pathvqa_predictions.csv. Split, image, question and frozen attention tile are checked before scoring. The two roles on a diagonal are question dependent. The sampling constraint may change case mix. Archived GRU uses its original full calibration. Each medical model fits its own temperature and M1 and M2 on 16 validation questions. Full-vocabulary KL is computed from teacher-forced replay of the generated prefix at each step. The first-token logits, token IDs, normalized diagnostics, target and control responses and original text are archived. Each completed JSON corresponds to a sibling NPZ in identical question order. One-class outcomes can leave blank metrics. A leading binary word is accepted only in the secondary scoring rule.

The published files already include the ten completed images per model. For independent regeneration, rename the runs folder in a separate working copy before inference. The runner reuses completed images. Never mix runs after changing checkpoints, prompts or sampling. For the planned extension run the following after data preparation.

    python infer.py medgemma full
    python infer.py llava full
    python score.py full
    python intervals.py

Full mode includes the pilot and extends it to 40 validation images (139 questions) and 100 test images (323 questions). The larger inference has not been run. The interval script is for that future run only. It uses 5,000 paired image bootstrap draws per group for normalized exact match conditional on fitted scores, skipping draws without both outcomes.

## SLAKE and scoring sensitivity

Read control_design.md. For a fresh run set SLAKE_ZIP to the original Slake.zip and VQA_DATA as above. The frozen feature cache in %TEMP%/vqa_round3/slake.pt must come from the same inputs. Run plan.py before fitting or create the temporary directory. Use the root medvqa_audit_inputs.zip and extended_audit.py from this repository.

    python census.py
    python controls.py
    python robustness.py

The first two commands recreate the category census, five folds, eligibility records, native mask checks, matched controls and question-level KL. The last command also executes summarize.py. interaction.csv contains the primary exploratory contrasts. robustness.csv adds liver-only and leave-one-fold-out analyses and a question test on the anatomical controls. Its additional Monte Carlo draws can differ slightly for overlapping contrasts. Image bootstrap intervals and two-sided sign randomizations reflect different assumptions. Small samples, shared fits and multiple comparisons preclude strong claims.

The label analysis in bounds.py enumerates extreme possible rank changes without choosing clinical labels. See ../round2 for the independent rating protocol and synthetic test. Private review materials and image data are excluded. No clinician-derived estimates are available.
For the optional vocabulary check, prepare the pinned MeSH file as in ../round2 and run python terminology.py after pilot scoring. The archived pilot_mesh_pairs.csv lists unique whole-answer concept mappings for open test answers. Unmapped pairs are unresolved.
