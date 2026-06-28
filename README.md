# Word Predictor Using LSTM

A next-word prediction model built with PyTorch, using an LSTM (Long Short-Term Memory).

## Overview

This project implements a character-level next-word predictor that learns sequential patterns in text and predicts the most likely next word given an input sequence. 

## Architecture

```
Embedding Layer (vocab_size → 100)
        ↓
LSTM Layer (100 → 150, batch_first=True)
        ↓
Linear Layer (150 → vocab_size)
        ↓
Softmax (implicit via CrossEntropyLoss)
```

The model uses the **final hidden state** of the LSTM to predict the next word, treating this as a many-to-one sequence classification problem over the vocabulary.

## Tech Stack

- **PyTorch** — model definition, training loop, tensor operations
- **NLTK** — tokenization (`word_tokenize`)
- **NumPy** — numerical utilities
- **Python** — `collections.Counter` for vocabulary construction



## Data Pipeline

1. **Tokenization** — lowercase + word tokenization via NLTK
2. **Vocabulary construction** — all unique tokens mapped to integer indices; `<UNK>` reserved at index 0
3. **N-gram generation** — for each sentence, all prefixes of length 2 to N are extracted as training sequences
4. **Padding** — sequences are left-padded with zeros to a fixed max length
5. **X / y split** — all tokens except the last form the input; the last token is the target label

## Training

| Hyperparameter | Value |
|---|---|
| Epochs | 50 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Loss function | CrossEntropyLoss |
| Embedding dim | 100 |
| LSTM hidden size | 150 |

The model automatically uses a GPU if available (`cuda`), otherwise falls back to CPU.

## Usage

### Predict the next word

```python
prediction(model, vocab, "The course follows a monthly")
# Output: "The course follows a monthly subscription"
```

### Evaluate accuracy

```python
accuracy = calculate_accuracy(model, dataloader, device)
print(f"Model Accuracy: {accuracy:.2f}%")
```




