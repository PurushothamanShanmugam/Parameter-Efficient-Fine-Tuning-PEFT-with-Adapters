# Parameter-Efficient Fine-Tuning (PEFT) with Adapters

A PyTorch implementation of adapter-based fine-tuning on BERT for binary sentiment classification using the SST-2 dataset.

---

## Overview

Full fine-tuning of large pre-trained language models like BERT requires updating all 110M+ parameters, which is computationally expensive and storage-intensive. This project implements **Parameter-Efficient Fine-Tuning (PEFT)** using **Adapter modules** — small trainable bottleneck networks injected into each transformer layer — so that only ~1.1M parameters (~1%) need to be trained, while the pre-trained BERT weights remain completely frozen.

---

## Results

| Metric | Value |
|---|---|
| Total Parameters | 110,673,410 |
| Trainable Parameters | 1,191,170 (~1.08%) |
| Validation Accuracy (Epoch 3) | 90.71% |
| Inference Example | "The movie was absolutely fantastic" → **Positive** |

---

## Project Structure

```
ParameterEfficientFineTuningWithAdapters/
├── main.py                  # Entry point: ties together all modules
├── requirements.txt         # Python dependencies
├── environment.yml          # Conda environment spec
├── Dockerfile               # Container setup
├── .github/
│   └── workflows/
│       └── ci.yml           # GitHub Actions CI workflow
├── src/
│   ├── config.py            # Hyperparameters and settings
│   ├── data_loader.py       # SST-2 dataset loading and tokenization
│   ├── adapters.py          # Adapter module definition
│   ├── model.py             # BERT + Adapter integration
│   ├── train.py             # Training and evaluation loop
│   ├── inference.py         # Sentiment prediction pipeline
│   └── utils.py             # Seeding, plotting, parameter counting
└── outputs/
    ├── loss_curve.png        # Training vs Validation loss plot
    └── adapter_bert_model.pt # Saved model weights
```

---

## Dataset

This project uses the SST-2 dataset from Hugging Face:

- **Dataset:** `glue`, subset: `sst2`
- **Task:** Binary sentiment classification
  - `0` = Negative
  - `1` = Positive
- Training subset is limited to **10,000 sentences** to satisfy assignment constraints.

---

## How It Works

### 1. Tokenization
The SST-2 dataset is loaded via Hugging Face and tokenized using `bert-base-uncased`. Each sentence is encoded into **Token Embeddings**, **Segment Embeddings**, and **Position Embeddings** — the three input representations required by BERT — with a maximum sequence length of 128 tokens.

### 2. Adapter Architecture
Each Adapter is a lightweight feed-forward block:

```
Input (hidden_dim=768)
    → Linear (768 → 64)   ← down-projection to bottleneck
    → ReLU
    → Linear (64 → 768)   ← up-projection back to hidden dim
    → + Residual connection
Output (hidden_dim=768)
```

The residual connection ensures the adapter starts as a near-identity function, allowing stable training from the frozen BERT baseline.

### 3. Injection into BERT
One adapter is inserted after each of the 12 transformer layers in `bert-base-uncased`. All original BERT parameters are frozen — only the 12 adapter modules and the final classification head are trainable.

### 4. Training
- **Optimizer:** AdamW (lr = 2e-4)
- **Loss:** CrossEntropyLoss
- **Epochs:** 3
- **Batch size:** 16
- **Training subset:** 10,000 sentences

---

## Environment Setup

### 1. Create Conda Environment

```bash
conda create -n peft_adapters python=3.10 -y
conda activate peft_adapters
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run the Project

```bash
python main.py
```

The script will:

1. Load and preprocess the SST-2 dataset
2. Tokenize text using the BERT tokenizer
3. Build BERT with custom Adapter modules
4. Freeze all base BERT weights
5. Train Adapter layers and classifier head
6. Evaluate on validation data each epoch
7. Save the training vs validation loss plot
8. Save the trained model checkpoint
9. Run inference on a sample sentence

---

## Output Files

After running, the following files are generated inside the `outputs/` folder:

| File | Description |
|---|---|
| `loss_curve.png` | Training Loss vs Validation Loss plot |
| `adapter_bert_model.pt` | Trained model checkpoint |

---

## Training Details

| Setting | Value |
|---|---|
| Base model | `bert-base-uncased` |
| Max sequence length | `128` |
| Optimizer | `AdamW` |
| Loss function | `CrossEntropyLoss` |
| Epochs | `3` |
| Batch size | `16` |
| Adapter bottleneck dim | `64` |
| Learning rate | `2e-4` |

---

## Parameter Efficiency

```
Total parameters:     110,673,410
Trainable parameters:   1,191,170
```

Only **~1.08%** of the total model parameters are updated during training, making this approach highly parameter-efficient compared to full fine-tuning.

---

## Inference Example

Input:
```
The movie was absolutely fantastic
```

Output:
```
Positive
```

---

## Docker Usage

### Build Image

```bash
docker build -t peft-adapters .
```

### Run Container

```bash
docker run --rm peft-adapters
```

### Save Outputs to Local Machine (PowerShell)

```powershell
docker run --rm -v ${PWD}\outputs:/app/outputs peft-adapters
```

---

## GitHub Actions

A CI workflow is included at `.github/workflows/ci.yml`. It automatically:

- Checks out the repository
- Installs dependencies
- Runs the project script

---

## Why Adapters?

Fine-tuning all 110M BERT parameters requires significant GPU memory, long training times, and storing a full model copy per task. Adapters solve this by adding only ~1M parameters per task while keeping BERT frozen — reducing storage by ~99% and training time significantly — with minimal loss in accuracy.

---

## Assignment Requirements Covered

| Task | Status |
|---|---|
| Preprocessing and BERT tokenization | Done |
| Adapter module implementation | Done |
| Adapter injection into transformer layers | Done |
| Freezing base BERT parameters | Done |
| Supervised fine-tuning (AdamW + CrossEntropy) | Done |
| Inference pipeline | Done |
| Training vs Validation loss plot | Done |
| Parameter count comparison | Done |

---

## Notes

- Developed in **VS Code** with a **Conda** environment
- **Docker** support included for reproducibility
- **GitHub Actions** CI workflow included
- Final academic submission should be prepared as a single Colab notebook as required by the assignment

---

## Dependencies

```
torch
transformers==4.36.2
tokenizers==0.15.2
datasets==2.18.0
scikit-learn
matplotlib
pandas
numpy
tqdm
```

---

## Author

Purushothaman Shanmugam
M25DE1033 - MTech Data Engineering 
Indian Institute of Techmology Jodhpur