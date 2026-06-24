[Uploading README.md…]()
# ebe
code
# Evidence Before Language: Core Code Release

This folder is a curated open-source package for the core implementation of the Evidence Before Language pipeline for explainable image forensics. It contains the evidence-first CLIP/SAM model path, dataset loaders, training/evaluation entrypoints, structured explanation utilities, and evaluation scripts.

## Included

- `model/SIDA_clip.py`: evidence-first CLIP/SAM forensic model.
- `model/segment_anything/`: SAM components required by the localization branch.
- `utils/`: dataset loaders, training utilities, perturbation utilities, structured explanation utilities, and experiment I/O.
- `configs/`: prompt and explanation-field configuration files.
- `train_SIDA_clip.py`, `train_brgen_clip.py`: SID-Set and BR-Gen training entrypoints.
- `test_clip.py`, `test_brgen_clip.py`: SID-Set and BR-Gen evaluation entrypoints.
- `infer_clip.py`: interactive single-image inference entrypoint.
- `scripts/`: reusable evaluation and analysis scripts.
- `examples/`: path-parameterized shell examples.

## Excluded

Datasets, checkpoints, run logs, paper files, generated visualizations, temporary experiment scripts, local machine paths, old LLaVA/MLLM backbone code, and external baseline repositories are intentionally excluded.

## Installation

```bash
pip install -r requirements.txt
```

The code expects a SAM ViT-H checkpoint and a CLIP model. The examples default to `openai/clip-vit-large-patch14` and read local paths from environment variables.

## Examples

Train on SID-Set:

```bash
SID_SET_DIR=/path/to/SID_Set \
SAM_CKPT=/path/to/sam_vit_h_4b8939.pth \
bash examples/train_sid.sh
```

Evaluate on SID-Set:

```bash
SID_SET_DIR=/path/to/SID_Set \
SAM_CKPT=/path/to/sam_vit_h_4b8939.pth \
CHECKPOINT=/path/to/checkpoint_or_ckpt_model \
bash examples/test_sid.sh
```

Interactive single-image inference:

```bash
SAM_CKPT=/path/to/sam_vit_h_4b8939.pth \
CHECKPOINT=/path/to/model_state_dict.pth \
bash examples/infer_single_image.sh
```

Then input the image path when prompted.

## Data Layout

The SID-Set loader expects split folders such as `train`, `validation`, and `test`, with class folders and masks following `utils/SID_Set_clip.py`. The BR-Gen loader expects JSON annotation files and image roots configured through command-line arguments in `train_brgen_clip.py` and `test_brgen_clip.py`.

## License

A license has not been selected automatically. Choose and add a license before publishing the repository publicly. If you redistribute SAM-derived code, preserve the applicable upstream license and notices.
