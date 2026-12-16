# Reanalysis accompanying the Word revision

The primary dataset, split and comparison are unchanged. See major_revision/protocol.md for the original specification and major_revision/README.md for the original model runs. All additional analyses are exploratory. The older TeX and notebook outputs predate these Word edits.

## Run from the extracted archive root

Use the Python dependencies recorded in major_revision/versions.txt. The audit scripts save files in major_revision and print the summary statistics. Rerunning replaces derived CSVs. Keep an untouched copy of the supplied archive for checksum verification.

    python major_revision/audit_path.py
    python major_revision/extra.py
    python major_revision/audit_slake.py PATH_TO_Slake.zip

Table VIII uses the seeds from extended_results/vqarad_summary.csv and vqarad_followup.py (2026, 2027, 2028). These correct the labels in the earlier Word table.

The first two scripts require the supplied manifest and prediction files only. The third also needs the original Slake.zip containing Slake1.0/imgs and uses the included medvqa_audit_inputs.zip. No original medical image is included separately. The original embeddings and classifier head are in that input archive. Do not redistribute data or derivatives without checking the applicable permissions.

## Files and interpretation

- audit_test.csv retains all test questions in original order. Q is the validation-fitted question-only correctness estimate. prefix is the first-word baseline. joint and joint+S refit M1 and M2 from serialized features. The original M1 and M2_mean columns determine primary and subgroup estimates. The maximum absolute probability differences after reloading rounded features were 0.00000487 and 0.0000196 or smaller.
- strata.csv contains the group counts, paired intervals, number of valid bootstrap draws and refits in Tables X and XI. Sparse groups are retained for auditing only. rho.csv is the test Spearman matrix. M1_coverage.csv and M2_mean_coverage.csv give the curves for Table XII. Break ties in file order. Coverage at risk is descriptive and uses observed outcomes.
- text_joint.csv is in audit_test.csv order. identical_questions.csv uses zero-based row indices a (correct) and b (error) into audit_test.csv. The credit columns are 1, 0.5 or 0 per pair. Both endpoints come from different images.
- shuffled.csv retains all 1,028 test questions. In swaps.npz, ids indexes images by order of first appearance, maps indexes donor images by replicate and source, and pred contains the corresponding predicted answer IDs. controls.csv indexes candidate translations starting at zero. Lower distance is better. The same indicator requires a shared annotated dominant organ. This is a proxy for tissue matching.
- semantic_check.csv contains the lexical sensitivity check. Give independent copies of expert_form.csv to two reviewers and supply the corresponding original images using their pixel hashes in pathvqa_manifest.csv. Use equivalent, partial, incorrect or indeterminate. Adjudicate disagreements separately. For population estimates weight each group by its size divided by the sampled count within question group and original exact-match outcome. The blank form contains no expert findings.
- Training, calibration and test images are distinct by decoded pixel hash for PathVQA. Correctness refits use validation only. All new stochastic sampling uses 2026. The 5,000 paired bootstrap replicates condition on fitted models. The shuffle audit uses 500 image derangements.

## Small CPU generation pilot

Use the same first four distinct test images in slake_generator_predictions.csv. The pilot uses no reference text at inference. It has one repeated question, no fitted calibrator, no edit comparison and no inference about population performance. Quantization, preprocessing and templates can affect the answers.

The pilot uses llama.cpp b13361 Windows CPU x64, with llama-mtmd-cli.exe under %TEMP%/vqa_pilot/llama. Place the scripts from major_revision/pilot_tools in %TEMP%/vqa_pilot. Run them there in the following order with Python. The external downloads require several GB of disk space and network access. Check the model terms before reuse.

    python fetch.py
    python parts.py
    python vision.py
    python convert.py

fetch.py verifies the MedGemma 1.5 4B IT Q4_K_M weights and F16 projector from unsloth/medgemma-1.5-4b-it-GGUF using the recorded digests. parts.py verifies the mradermacher/llava-med-v1.5-mistral-7b-GGUF Q4_K_M language model. vision.py reads the vision and projection tensors of Microsoft revision 91bb16c122001ddc9cf1fd36ce1dae09448943a2. convert.py writes the penultimate CLIP representation and two projection layers to GGUF using the gguf package. This is a local conversion, without numerical parity testing against the original implementation. Run from the extracted archive root after setup.

    python major_revision/pilot.py PATH_TO_Slake.zip medgemma llava

Model cards and downloads

- https://huggingface.co/google/medgemma-1.5-4b-it
- https://huggingface.co/unsloth/medgemma-1.5-4b-it-GGUF
- https://huggingface.co/microsoft/llava-med-v1.5-mistral-7b
- https://huggingface.co/mradermacher/llava-med-v1.5-mistral-7b-GGUF
- https://github.com/ggml-org/llama.cpp/releases/tag/b13361

This is a local reproducibility archive. No public Git URL or independent clinical validation is claimed.

The pilot CSVs retain the decoded text with surrounding whitespace stripped. Run python pilot_score.py inside major_revision after both pilot runs to align the three sets of answers and compute normalized exact matches. For the two language models, model-specific chat templates were selected from the GGUF metadata. See pilot_tools/*.log for the recorded inference messages. The pilot image selection follows the existing file order and the questions all use the same wording. No threshold or significance test is based on this sample.
