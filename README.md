# Neural Arc-Standard Dependency Parser

A production-ready transition-based dependency parser. This repository refactors a baseline feed-forward parser into an optimized system powered by contextualized Transformer embeddings (`distilbert-base-uncased`), Layer Normalization, and a Beam Search decoder.

## Project Structure
```text
.
├── src/
│   ├── conll_reader.py          # CoNLL format parsing and structures
│   ├── extract_training_data.py # Neural feature extraction & states
│   ├── model.py                 # PyTorch NN with DistilBERT integration
│   ├── train_model.py           # Training loop, dynamic extraction
│   ├── decoder.py               # Beam search dependency decoder
│   ├── evaluate.py              # UAS/LAS evaluation & Confusion Matrix
│   └── inference.py             # Inference API wrapper (raw text -> tree)
├── data/                        # Datasets, vocabularies
├── models/                      # Saved trained model weights
├── tests/                       # Unit tests
├── requirements.txt
└── README.md
```

## Transition System Logic
This parser implements a stack-based **Arc-Standard** transition system consisting of three primary parsing actions over a parsing `State` (which maintains a `stack` and a `buffer`):

1. **SHIFT**: Moves the first word from the `buffer` to the top of the `stack`.
2. **LEFT-ARC (label)**: Forms a dependency relation between the first word of the `buffer` (Head) to the top word of the `stack` (Child), assigning a specific label, and pops the top of the `stack`.
3. **RIGHT-ARC (label)**: Forms a dependency relation between the top word of the `stack` (Head) to the first word of the `buffer` (Child). The child is popped, and the Head is pushed back onto the `buffer` for subsequent attachments.

## Performance Optimization

The baseline parser (using word vocab embeddings and greedy transitions) achieves approx 70 LAS. This repository introduces the following upgrades:
- **Pre-trained Transformer Encoder**: Utilizes contextualized subword embeddings via `distilbert-base-uncased` to capture sentence-wide context.
- **Regularization**: Implementation of `nn.LayerNorm` and `nn.Dropout(p=0.3)`.
- **Search Strategy**: Replaced the fast but error-prone greedy transition strategy with **Beam Search (k=4)** to maintain multiple hypotheses and maximize transition probability.

| Metric | Baseline (Feed-Forward) | Optimized (DistilBERT + Beam Search) |
| --- | --- | --- |
| Search Strategy| Greedy Decoder | Beam Search (k=4) |
| Encoder | Isolated Word Embeddings | Contextual `DistilBERT` |
| Text Input | CoNLL Format | Raw Text / Spacy NLP |
| **LAS Score** | ~ 70.0 | **Expected > 85.0** |
| **UAS Score** | Not Evaluated | **Expected > 87.0** |

## Execution Instructions

### Installation

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Training the Model

Train the DistilBERT model natively from the root directory:

```bash
python src/train_model.py data/train.conll models/trained_model.pt --epochs 5 --batch_size 64
```

### Inference on Raw Text

You can parse unstructured strings directly using `inference.py`. The module validates input and handles tokenization/POS-tagging seamlessly.

```bash
python src/inference.py models/trained_model.pt "The quick brown fox jumps over the lazy dog."
```

### Evaluation
The evaluation script extracts UAS, LAS, and a full Teacher-Forcing transition Confusion Matrix:

```bash
python src/evaluate.py models/trained_model.pt data/dev.conll
```
