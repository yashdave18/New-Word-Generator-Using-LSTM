# Word Predictor Using LSTM

A next-word prediction model built with PyTorch, using an LSTM (Long Short-Term Memory) network trained on a domain-specific FAQ document.

## Overview

This project implements a character-level next-word predictor that learns sequential patterns in text and predicts the most likely next word given an input sequence. The model is trained on a CampusX Data Science Mentorship Program FAQ document, making it particularly useful for autocompleting queries related to that domain.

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

## Dataset

The training corpus is a plain-text FAQ document covering topics like:
- Course fees, duration, and syllabus
- Registration and payment queries
- Certificate and placement assistance details

The text is tokenized, converted to integer indices, and N-gram sequences of increasing length are generated from each sentence to form the training set.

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

## Project Structure

```
Word_Predictor_Using_LSTM.ipynb   # Main notebook (training + inference)
```

## Limitations

- The model is trained on a small, domain-specific corpus — it will not generalize well to arbitrary text.
- The padding length (61) is hardcoded in the `prediction` function and must match the max sequence length in the training data.
- No beam search or top-k sampling — only the argmax prediction is returned.

## Potential Improvements

- Train on a larger and more diverse corpus for general-purpose prediction
- Add top-k / nucleus sampling for diverse predictions
- Replace fixed padding length with dynamic computation at inference time
- Save and load model weights with `torch.save` / `torch.load`
- Extend to multi-word prediction via autoregressive decoding
