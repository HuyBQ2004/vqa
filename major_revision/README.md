# Reproduce the revision experiments

Run the commands from the project root. DATA is a working directory outside the source tree. Extract medvqa_audit_inputs.zip and Slake.zip there to obtain DATA/medvqa and DATA/Slake1.0. The actual runs used Python 3.14, torch 2.15.0 CPU, torchvision 0.29.2, transformers 5.27.1, NumPy 2.5.4, pandas 3.1.0, SciPy 1.18.1, scikit-learn 1.10.0, PyArrow 26.0.1 and Pillow 13.0.0.

Download the seven files listed in pathvqa_files.csv from the pinned dataset snapshot below. Place them directly in DATA and verify their SHA-256 values. Place the torchvision ImageNet ResNet-18 weights in DATA/resnet.pth. For the frozen BLIP run place config.json, generation_config.json and model.safetensors from the checkpoint in DATA/blip, together with the tokenizer and preprocessing files from the listed base model.

- [PathVQA dataset snapshot](https://huggingface.co/datasets/flaviagiammarino/path-vqa/tree/1685832883334b5bb5beaf4e4b333fdeecaa4ad9/data)
- [ResNet-18 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth)
- [BLIP checkpoint](https://huggingface.co/hop1um/blip-vqa-rad/tree/9fcab76cb67c2b1863afe170a9058d036ed7c671)
- [Base tokenizer](https://huggingface.co/Salesforce/blip-vqa-base/tree/787b3d35d57e49572baabd22884b3d5a05acf072)

    python major_revision/nested.py
    python major_revision/biomedclip.py DATA/medvqa
    python major_revision/pathvqa.py DATA --dataset slake_generator
    python major_revision/pathvqa.py DATA
    python major_revision/blip.py DATA
    python major_revision/blip_scoring.py

The first command consumes the existing ResNet-18 feature archive. The second reconstructs BiomedCLIP probabilities and checks the predicted classes against the archived per-question records. The third trains and evaluates a compact generator on the matched SLAKE cohort. The fourth implements the PathVQA protocol. The BLIP script records frozen predictions even when calibration has a single outcome class. The scoring script repeats the comparison after removing English articles, a post-hoc sensitivity analysis.

The results CSVs contain paired image-cluster percentile intervals for AUROC differences versus M1. For the generative primary contrast use M2_mean. Prediction CSVs retain the calibration features and the held-out M0, M1 and M2 predictions when estimable. The manifest lists the partition of each retained question. Group PathVQA rows by img_name, which contains a hash of decoded pixel data and dimensions.

The locally specified independent analysis is in protocol.md, SHA-256 FE2BDA5EBDD52E3A8E8150A2D6FAE68597DF14C2DCC054864670BC7C53B15899. It preceded inspection of PathVQA outcomes. The study used one fixed training seed for the new models.
