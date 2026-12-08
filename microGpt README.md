# Kafka GPT: a character-level language model

A small GPT-style transformer, built in PyTorch and trained on the text of Franz Kafka's works (`kafka_cleaned.txt`). It learns to predict the next character, then generates new text in a Kafka-like style.

Based on Andrej Karpathy's "Let's build GPT" (Zero To Hero) code, adapted to train on Kafka instead of Shakespeare.

## What I Learned

**How a transformer actually works.** 
I built a GPT from the ground up: token and position embeddings, causal self-attention, multi-head attention, feed-forward layers, residual connections, and layer norm. Seeing each piece as code made it clear what each one contributes. Attention lets characters gather information from earlier ones, and the feed-forward layer processes what was gathered.

**Model size and context length matter a lot.** 
My first run used a tiny model (~0.2M parameters, 32-character context) and reached a loss of about 1.7. The output had realistic punctuation, quotes and word shapes, but mostly invented words like "questurely" and "Onclarker". It had learned how English spelling *feels* without learning real vocabulary. After scaling up to [X]M parameters and a [Y]-character context, the loss dropped to [Z] and the text became [describe: more real words, better grammar].

**Reading loss curves.** 
Train and validation loss stayed close together in the tiny run, which meant the model was learning general patterns and not memorizing. With under 1M characters of data, a bigger model trained for longer can overfit, so I watched for validation loss rising.

**Hyperparameters trade quality against time.** 
The full config takes 30-60 minutes on a Colab T4, while a lighter one takes 5-10 minutes. Choosing between them taught me to match model size to the dataset and the compute available.

**Debugging details.** 
I noticed the notebook scaled attention scores by the full embedding size (`C**-0.5`) when it should use the head size. I fixed it to `k.shape[-1]**-0.5`, which keeps the softmax from saturating as the model grows.

**Practical engineering.** 
I learned to check which device PyTorch is using (a "stuck" run was a missing GPU), to handle Colab's file resets, and to keep copyrighted data out of a public repo.

**Limits of character-level models.** 
Even a decent character-level model has to learn spelling, words and grammar from scratch, so its sentences read fluently but have no coherent meaning. This is why modern models use tokenization and far more data.

## Screenshots

**Logs**

![alt text](images\logs.png)

**Output with 0.2M Parameters**

![alt text](images\output02M.png)

## Files

| File | What it is |
|---|---|
| `kafka_cleaned.txt` | Training data (~959K characters, 73 unique characters) |
| `bigram.py` | Simplest baseline model (no attention). Fast, produces gibberish |
| `gpt.py` | Full transformer (~10.7M parameters). Best quality, needs a GPU |
| `gpt-dev.ipynb` | Notebook version for Google Colab |
| `kafka_generated.txt` | Output file written after training (created automatically) |

## Requirements

- Python 3.8+
- PyTorch: `pip install torch`
- A GPU is strongly recommended (NVIDIA GPU locally, or a free T4 on Google Colab)

## How to run

### Option A: Google Colab (easiest)

1. Open a new notebook at https://colab.research.google.com
2. Go to **Runtime → Change runtime type → T4 GPU** and save.
3. Upload `kafka_cleaned.txt` using the folder icon on the left.
4. Paste the code from `gpt.py` (or the simplified version) into one cell and run it.

> Uploaded files are deleted when the Colab runtime resets. Re-upload the text file if that happens.

### Option B: Your own computer

1. Put `bigram.py`, `gpt.py` and `kafka_cleaned.txt` in the same folder.
2. Install PyTorch: `pip install torch`
3. Run the baseline first: `python bigram.py`
4. Then run the GPT: `python gpt.py`

## Training time

| Setup | Approximate time |
|---|---|
| Full config on a Colab T4 GPU | 30-60 minutes |
| Lighter config on a T4 | 5-10 minutes |
| Full config on CPU | many hours (not practical) |

The first line printed shows `device cuda` (GPU, good) or `device cpu` (slow). If it says `cpu`, enable the GPU as described above.

## Settings you can change

All settings are at the top of the script.

| Setting | Meaning | Full | Light |
|---|---|---|---|
| `batch_size` | Sequences per training step | 64 | 64 |
| `block_size` | Context length in characters | 256 | 128 |
| `n_embd` | Embedding size | 384 | 256 |
| `n_head` | Attention heads | 6 | 8 |
| `n_layer` | Transformer blocks | 6 | 4 |
| `dropout` | Regularization | 0.2 | 0.2 |
| `learning_rate` | Step size | 3e-4 | 5e-4 |
| `max_iters` | Training steps | 5000 | 3000 |

`n_embd` must be divisible by `n_head`.

Smaller `batch_size` and `block_size` use less memory. Lower `eval_iters` (e.g. 50) and set `eval_interval = 100` for faster, more frequent progress updates.

## What to expect

The training log prints train loss and validation loss. Lower is better.

| Model | Final loss | Output quality |
|---|---|---|
| Bigram | about 2.5 | Gibberish with word-like shapes |
| Tiny GPT (~0.2M params) | about 1.7 | Mostly invented words, plausible punctuation and quotes |
| Light GPT (~3M params) | about 1.4-1.5 | Mostly real words, sentence-like structure |
| Full GPT (~10.7M params) | about 1.3-1.5 | Real words, grammatical sentences, no real meaning |

The text is under 1M characters, so training much longer can cause overfitting (validation loss starts rising). If that happens, lower `max_iters`.

## Troubleshooting

- **Looks stuck at step 0:** it only prints every `eval_interval` steps. Check that the first line says `device cuda`. If it says `cpu`, enable the GPU runtime.
- **`FileNotFoundError: kafka_cleaned.txt`:** the file is not in the working folder. Upload it again or run the script from the folder that contains it.
- **Out of memory:** reduce `batch_size` (e.g. 32) and `block_size` (e.g. 128).
- **No GPU available on Colab:** the free GPU quota may be used up. Wait a few hours, or use a small config: `block_size=64`, `n_embd=128`, `n_head=4`, `n_layer=3`, `max_iters=2000`.

## How it works (short version)

1. The text is split into characters, and each character becomes a number.
2. The model reads a window of `block_size` characters and predicts the next character at every position.
3. Each transformer block has **self-attention** (characters look at earlier characters) followed by a **feed-forward layer** (each position processes what it gathered), with residual connections and layer norm.
4. After training, generation starts from a single newline character and repeatedly samples the next character from the model's predicted probabilities.

## Credits

- Original tutorial and code: Andrej Karpathy, [Zero To Hero](https://karpathy.ai/zero-to-hero.html)
- Training text: Franz Kafka (`kafka_cleaned.txt`)
