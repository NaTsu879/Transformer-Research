# Transformer Experiments

This repository contains a set of PyTorch experiments around Transformer-style language models, BERT-style encoders, and alternative attention mechanisms such as BigBird and FastFormer.

The codebase is split into two main tracks:

- Custom Transformer and BERT-style model implementations for experimentation and profiling.
- IMDB sentiment-analysis training scripts for both a custom BERT fine-tune path and a pretrained FastFormer-BERT fine-tune path.

## What Is Here

- `model.py` contains the original Transformer components, including embeddings, attention blocks, encoder/decoder layers, and projection layers.
- `model_updated.py` contains the BERT-style implementation used for HuggingFace weight transfer and IMDB classification.
- `bigbird_attention.py` and `fastformer_attention.py` provide alternative attention blocks.
- `fastformer_pretrain.py` contains the FastFormer-BERT pretraining pipeline.
- `train.py` fine-tunes a custom BERT model on IMDB and transfers weights from `bert-base-uncased`.
- `train_fastformer.py` fine-tunes a pretrained FastFormer-BERT model on IMDB sentiment analysis.
- `load_pretrained.py` loads a pretrained FastFormer-BERT checkpoint and prepares it for downstream use.
- `smoke_test.py` runs a fast end-to-end validation of the FastFormer pretraining/fine-tuning stack.
- `plot.py` and `plots.py` are plotting helpers for training results and profiler output.

## Setup

1. Use Python 3.10+.
2. Create and activate a virtual environment.
3. Install the core dependencies used across the scripts:

```bash
pip install torch transformers datasets scikit-learn tqdm matplotlib numpy
```

If you are using a CUDA-enabled system, install the matching PyTorch build from the official PyTorch instructions.

## Typical Workflows

### 1. Run the FastFormer smoke test

This is the quickest way to confirm the code paths import and execute correctly.

```bash
python smoke_test.py
```

### 2. Pretrain FastFormer-BERT

Use the pretraining script to build or refresh a pretrained checkpoint.

```bash
python fastformer_pretrain.py
```

### 3. Fine-tune the custom BERT model on IMDB

This path loads `bert-base-uncased`, transfers its weights into the custom BERT implementation, and fine-tunes on IMDB sentiment data.

```bash
python train.py
```

### 4. Fine-tune the pretrained FastFormer-BERT model on IMDB

This script loads the pretrained FastFormer-BERT directory and trains a classification head for binary sentiment analysis.

```bash
python train_fastformer.py
```

### 5. Load a pretrained FastFormer-BERT model in your own code

```python
from load_pretrained import load_fastformer_bert, create_classifier_head

model, tokenizer = load_fastformer_bert("fastformer_bert_pretrained")
classifier = create_classifier_head(model, num_labels=2)
```

## Expected Outputs

Training and experiment runs create generated artifacts such as:

- model checkpoints and saved weights
- tokenizer/config files for exported models
- TensorBoard logs
- profiler output and plots
- temporary training shards or cached datasets

Common output locations in this repository include `saved_models/`, `fastformer_classifier_imdb/`, `tb_logs/`, `plots/`, and `wikitext_shards/`.

## Repository Layout

- `bert.py` - BERT building blocks and model definitions
- `model.py` - original Transformer implementation
- `model_updated.py` - BERT-style implementation used by the newer training scripts
- `train.py` - custom BERT IMDB fine-tuning script
- `train_fastformer.py` - FastFormer-BERT IMDB fine-tuning script
- `fastformer_pretrain.py` - FastFormer-BERT pretraining script
- `load_pretrained.py` - helper for loading pretrained checkpoints
- `smoke_test.py` - fast validation suite
- `gpu_profiler.py` / `gpu_profiler_updated.py` - GPU profiling helpers
- `plot.py` / `plots.py` - plotting utilities

## Notes

- The IMDB training scripts download the dataset from HuggingFace on first run.
- Some scripts expect pretrained model directories such as `fastformer_bert_pretrained/` to exist locally.
- Large generated artifacts are intentionally excluded from version control through `.gitignore`.
