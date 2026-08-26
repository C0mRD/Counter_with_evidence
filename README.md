<div align="center">

# Counter with Evidence! A Multi-Agent Memory Efficient Reasoning Framework for Hate Category Informed Counterspeech Generation

**FIRE: Factuality Informed Multi-Agent REasoning Framework**

[![EMNLP 2026](https://img.shields.io/badge/EMNLP-2026-blue)](PAPER_URL)
[![Paper](https://img.shields.io/badge/Paper-EMNLP%202026-red)](PAPER_URL)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-FactualCS-yellow)](DATASET_URL)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)

**Accepted at EMNLP 2026 Main Conference**

[Paper](PAPER_URL) | [Dataset](DATASET_URL)

</div>

<p align="center">
  <img src="assets/fire_framework.png" width="95%" alt="FIRE Framework">
</p>

<p align="center">
  <i>Overview of the FIRE framework.</i>
</p>

---

## Overview

**FIRE** is a multi-agent framework for hate-category-informed counterspeech generation.

Instead of treating hate speech as a single homogeneous category, FIRE identifies the underlying type of hate and generates a response using a corresponding counterspeech strategy.

The accompanying **FactualCS** dataset contains **4,784 instances** annotated across five hate-speech categories:

- Misinformation
- Stereotype
- Conspiracy
- Dehumanization
- Non-factual hate

For full details of the framework, dataset construction, experiments, and evaluation, please refer to the paper.

---

## Repository Structure

```text
counter_with_evidence/
├── assets/
│   └── fire_framework.png
│
├── memory/
│   ├── hate_embedder_v5/
│   └── urm_hs_v5.pkl
│
├── results/
│
├── train_encoder.py
├── memory.py
├── fire.py
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone GITHUB_REPOSITORY_URL
cd FIRE
```

We recommend creating a virtual environment:

```bash
python -m venv fire-env
source fire-env/bin/activate
```

On Windows:

```bash
fire-env\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

The released implementation is configured primarily for CUDA-enabled GPUs. Make sure that your PyTorch installation is compatible with your CUDA environment.

---

## Dataset

The **FactualCS** dataset used in the paper is available on Hugging Face:

**🤗 [Download FactualCS](DATASET_URL)**

After downloading the dataset, place the splits inside the `dataset/` directory:

```text
dataset/
├── train_set.csv
├── val_set.csv
└── test_set.csv
```

To reproduce the experiments reported in the paper, use the provided train, validation, and test splits without reshuffling them.

---

## Running FIRE

The pipeline should be executed in the following order:

```text
1. Install dependencies
2. Train the encoder
3. Construct the memory
4. Run FIRE
```

In commands:

```bash
pip install -r requirements.txt

python train_encoder.py
python memory.py
python fire.py
```

The encoder must be trained before constructing the memory, and both the trained encoder and memory are required before running `fire.py`.

---

## 1. Train the Encoder

FIRE uses a supervised contrastive encoder for memory retrieval.

Run:

```bash
python train_encoder.py
```

By default, the script expects:

```text
dataset/train_set.csv
dataset/val_set.csv
dataset/test_set.csv
```

The encoder is initialized from:

```text
sentence-transformers/all-mpnet-base-v2
```

and the best model is saved to:

```text
memory/hate_embedder_v5/
```

The main training configuration is defined at the beginning of `train_encoder.py`:

```python
TRAIN_CSV = "dataset/train_set.csv"
VAL_CSV = "dataset/val_set.csv"
TEST_CSV = "dataset/test_set.csv"

SAVE_PATH = "memory/hate_embedder_v5"

BATCH_SIZE = 64
EPOCHS = 5
LR = 2e-5
TEMPERATURE = 0.2
DEVICE = "cuda:0"
```

Modify these values if your dataset paths, GPU configuration, or experimental setup differ.

---

## 2. Construct the Memory

After training the encoder, build the reasoning memory:

```bash
python memory.py
```

The script reads the training data and uses the trained encoder from:

```text
memory/hate_embedder_v5/
```

to embed the hate-speech instances.

The resulting memory is saved as:

```text
memory/urm_hs_v5.pkl
```

After running this step, the `memory/` directory should contain:

```text
memory/
├── hate_embedder_v5/
└── urm_hs_v5.pkl
```

---

## 3. Run FIRE

Once the encoder and memory are available, run:

```bash
python fire.py
```

The released implementation uses:

```text
Hate Speech Analyst      Qwen/Qwen3-1.7B
Counterspeech Generator  Qwen/Qwen3-1.7B
Encoder                  memory/hate_embedder_v5/
Memory                   memory/urm_hs_v5.pkl
```

The language-model checkpoints are downloaded automatically from Hugging Face if they are not already available in the local cache.

FIRE selectively uses web search when external factual evidence is required. An internet connection is therefore required to run the complete framework.

---

## Running on a Single Input

`fire.py` provides a `run_on_text` interface.

```python
from fire import run_on_text

text = "Your input hate speech here."

result = run_on_text(
    text,
    device="cuda:0"
)

print(result)
```

The returned dictionary contains the intermediate hate-speech analysis and the generated counterspeech.

---

## Running on a CSV File

For dataset-level inference, use `run_on_csv`:

```python
from fire import run_on_csv

run_on_csv(
    input_csv="dataset/test_set.csv",
    output_csv="results/fire_predictions.csv",
    device="cuda:0"
)
```

Predictions are written incrementally to the output CSV during inference.

The default `fire.py` also contains examples for both single-text and CSV-based execution in its `__main__` block.

---

## Model Configuration

The agent models can be changed in `fire.py`:

```python
MODEL_PATHS = {
    "analyst": "Qwen/Qwen3-1.7B",
    "counterspeech": "Qwen/Qwen3-1.7B",
}
```

The memory path is configured as:

```python
urm_path = "./memory/urm_hs_v5.pkl"
```

and the trained encoder is loaded from:

```text
./memory/hate_embedder_v5
```

The default device is:

```python
device = "cuda:0"
```

Please update these values according to your local environment if necessary.

---

## Quick Start

Once the dataset is available, the complete setup is:

```bash
git clone GITHUB_REPOSITORY_URL
cd FIRE

python -m venv fire-env
source fire-env/bin/activate

pip install -r requirements.txt

python train_encoder.py
python memory.py
python fire.py
```

---

## Reproducing the Paper

To reproduce the FIRE experiments:

1. Download the official FactualCS dataset.
2. Place the provided splits inside `dataset/`.
3. Install the dependencies from `requirements.txt`.
4. Train the contrastive encoder using `train_encoder.py`.
5. Construct the reasoning memory using `memory.py`.
6. Run FIRE using `fire.py`.
7. Store the generated outputs inside `results/`.
8. Follow the evaluation setup described in the paper.

For the complete methodology, hyperparameter choices, baseline configurations, ablation studies, and evaluation protocol, please refer to the paper.

---

## Paper

**Counter with Evidence! A Multi-Agent Memory Efficient Reasoning Framework for Hate Category Informed Counterspeech Generation**

**EMNLP 2026 Main Conference**

📄 Paper: [PAPER_URL](PAPER_URL)

🤗 Dataset: [DATASET_URL](DATASET_URL)

---

## Citation

If you find FIRE or FactualCS useful in your research, please cite our paper:

```bibtex
@inproceedings{fire2026,
    title     = {Counter with Evidence! A Multi-Agent Memory Efficient Reasoning Framework for Hate Category Informed Counterspeech Generation},
    author    = {AUTHOR_LIST},
    booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
    year      = {2026}
}
```

The final BibTeX entry will be updated after publication.

---

## Responsible Use

This repository contains and processes hateful or potentially offensive language as part of counterspeech research.

FIRE and FactualCS are intended for research purposes. Automated counterspeech systems may produce incorrect, inappropriate, or insufficiently grounded responses, particularly for ambiguous inputs or when external evidence retrieval fails.

Human oversight is recommended before deploying such systems in real-world moderation or intervention settings.