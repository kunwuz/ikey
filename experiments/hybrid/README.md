# Joining two models into one

Qwen reads Thai. Mistral barely does. Replace Mistral's lower layers with Qwen's, with iKey's rotation in between, and the new model reads
Thai: asked for the capitals of 125 countries written in Thai, it gets **84%** right, up from Mistral's **17%**. The rotation was fitted on
English text, without pairs, and nothing is trained.

| capitals right | Thai | Korean | Japanese | Chinese | Arabic | Russian | Hindi | Hebrew | Greek | Persian | average |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Mistral-7B | 17% | 82% | 94% | 95% | 86% | 99% | 67% | 46% | 64% | 77% | 73% |
| **with Qwen2.5-7B's layers** | **84%** | **83%** | 83% | 82% | 84% | 85% | **80%** | **71%** | 56% | **79%** | **79%** |
| OLMo-2-7B | 13% | 22% | 41% | 44% | 34% | 91% | 41% | 17% | 22% | 41% | 37% |
| **with Qwen2.5-7B's layers** | **79%** | **75%** | **77%** | **76%** | **78%** | 78% | **77%** | **72%** | **59%** | **71%** | **74%** |

With a random rotation it is 0% everywhere. The whole Qwen model gets 97%, so the joined model gains an ability but does not beat both of its
parts. Run it with `python languages.py qwen7 mistral7 --map qwen7_to_mistral7.npz`, after steps 1 to 3 below.

## How the joined model works

The first blocks of one model, a rotation found without paired data, the last blocks of another model, and the result predicts the next
token. The two models come from different labs, have different tokenizers, and nothing is trained.

```
text -> A's tokens -> A's blocks 1 to la -> rotation -> B's blocks lb+1 to the end -> next token, in B's vocabulary
```

Every model is cut about a third of the way through. The rotation is applied at every token. The only state of B's own that is kept is the one at the
first position, which belongs to the start token and is the same for every text.

## Run it

Install the package from the root of the repository: `pip install -e ".[models]"`. One GPU with 48 GB is enough for two 7B models in
float32; `--dtype bfloat16` halves what `hybrid.py` needs.

```bash
cd experiments/hybrid

# 1. Text. Each model gets its own: no article is in two files.
python texts.py qwen7 mistral7 --out texts

# 2. Each model's hidden states on its own text: 140,000 token positions.
python states.py qwen7    texts/qwen7.jsonl    --out qwen7.npy
python states.py mistral7 texts/mistral7.jsonl --out mistral7.npy

# 3. The rotation. No pairs.
identifiable-key qwen7.npy mistral7.npy --n-fit 100000 --out qwen7_to_mistral7.npz

# 4. The hybrid: score it, or let it write.
python hybrid.py qwen7 mistral7 --map qwen7_to_mistral7.npz --test texts/test.jsonl --paired texts/paired.jsonl
python hybrid.py qwen7 mistral7 --map qwen7_to_mistral7.npz --prompt "The capital of France is"
```

`texts.py` takes its passages from Wikipedia. Any text will do: a `.txt` file with one passage per line, or a `.jsonl` file with
`{"text": ...}` lines. Fit the rotation on the kind of text that the hybrid will read. The results below used Wikipedia passages from Natural
Questions, different ones for each model and for the test, so numbers on the text of `texts.py` will differ a little.

## Results

Next-token accuracy on 400 test passages of 48 tokens. The two models cut text into different tokens, so accuracy is measured where both
have a token boundary (14,000 to 18,000 places), and the target there is the back model's next token. "Back model alone" is the whole back
model, reading its own tokens, at the same places.

| front | back | back model alone | **hybrid** [95% interval] | rotation fitted with pairs | random rotation |
|---|---|---|---|---|---|
| Granite-3.1-8B | Mistral-7B | 0.450 | **0.421** [0.410, 0.432] | 0.428 | 0.027 |
| Granite-3.1-8B | Qwen2.5-7B | 0.420 | **0.377** [0.367, 0.388] | 0.378 | 0.032 |
| Qwen2.5-7B | Mistral-7B | 0.446 | **0.398** [0.388, 0.407] | 0.404 | 0.022 |
| Mistral-7B | OLMo-2-7B | 0.431 | **0.381** [0.371, 0.392] | 0.390 | 0.035 |
| Mistral-7B | Qwen2.5-7B | 0.429 | **0.378** [0.368, 0.388] | 0.389 | 0.030 |
| Qwen2.5-7B | OLMo-2-7B | 0.441 | **0.386** [0.377, 0.397] | 0.390 | 0.034 |
| Mistral-7B | Granite-3.1-8B | 0.460 | **0.403** [0.393, 0.413] | 0.423 | 0.029 |
| Granite-3.1-8B | OLMo-2-7B | 0.419 | **0.361** [0.351, 0.371] | 0.383 | 0.028 |
| OLMo-2-7B | Mistral-7B | 0.443 | **0.381** [0.372, 0.391] | 0.389 | 0.036 |
| Qwen2.5-7B | Granite-3.1-8B | 0.446 | **0.383** [0.374, 0.393] | 0.391 | 0.032 |
| OLMo-2-7B | Granite-3.1-8B | 0.443 | **0.344** [0.335, 0.353] | 0.373 | 0.032 |
| OLMo-2-7B | Qwen2.5-7B | 0.436 | **0.331** [0.322, 0.340] | 0.367 | 0.030 |

The hybrid keeps 76% to 94% of the back model's accuracy. "Rotation fitted with pairs" is a baseline that iKey does not use: the same hybrid,
with a rotation fitted on 400 other passages that both models read. The numbers are in
[results/hybrid/hybrid.csv](../../results/hybrid/hybrid.csv).
