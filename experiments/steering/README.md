# Borrowing a thought

There is a public dictionary of features for Mistral-7B: a sparse autoencoder of its hidden states after block 8, by
[Josh Engels](https://huggingface.co/JoshEngels/Mistral-7B-Residual-Stream-SAEs). Take 64 of its features that stand for words, rotate
each into another model with a map found without paired data, and add it to that model's hidden state while the model writes. No dictionary
is trained for the other model.

Qwen2.5-7B, *If I could be anything, I would be ...*, with Mistral's feature for **tiger**:

> **before:** a tree. I would be a big, old oak tree. I would be in a park, or maybe in a forest.\
> **after:** a tiger. Tigers are strong and brave. They are also very beautiful.

## Run it

Install the package from the root of the repository: `pip install -e ".[models]"`. The dictionary (2.1 GB) is downloaded on first use.

```bash
cd experiments/steering

# 1. The map from the recipient to Mistral's block 8, each model reading its own text (see ../hybrid for texts.py and states.py).
python ../hybrid/texts.py olmo7 mistral7 --out texts
python ../hybrid/states.py olmo7    texts/olmo7.jsonl    --layer 8 --out olmo7.npy
python ../hybrid/states.py mistral7 texts/mistral7.jsonl --layer 8 --out mistral7.npy
identifiable-key olmo7.npy mistral7.npy --n-fit 100000 --out olmo7_to_mistral7.npz

# 2. Steer.
python steer.py olmo7 --map olmo7_to_mistral7.npz
python steer.py olmo7 --map olmo7_to_mistral7.npz --feature england --prompt "Yesterday, I"
python steer.py mistral7          # the baseline: Mistral, steered with its own features
```

Every recipient is read and steered at a quarter of its depth: block 7 for the two Qwen models, 8 for OLMo, 10 for Granite, 12 for Yi.

The 64 features are in [features.json](features.json). They were chosen by a fixed rule, looking at Mistral alone, before any other model
was steered; `features.py` has the rule and repeats the choice on any text.

## Results

A feature steers if it makes the model at least three times as likely to write the feature's words as it is without steering, and as it is
with a random direction of the same length, over 12 neutral prompts such as "I think that". Strength 1 is the length that the feature has
when it is strongly active in Mistral.

Features that steer, of 64:

| model | strength 4 | strength 8 | strength 4, map fitted with pairs | strength 8, map fitted with pairs |
|---|---|---|---|---|
| *Mistral-7B, its own features* | *38* | *48* | | |
| Qwen2.5-7B | **28** | **49** | 33 | 47 |
| OLMo-2-7B | **40** | **47** | 41 | 48 |
| Granite-3.1-8B | **21** | **39** | 21 | 42 |
| Yi-1.5-9B | **33** | **43** | 36 | 44 |
| Qwen2.5-1.5B | **37** | **39** | 36 | 37 |

"Map fitted with pairs" is a baseline that iKey does not use: the best rotation given both models' states on the same texts. The numbers are in
[results/steering/steering.csv](../../results/steering/steering.csv), with the share of texts that contain one of the feature's words.

More examples at strength 4 (greedy decoding, cut at 24 tokens):

| model | feature | prompt | before | after |
|---|---|---|---|---|
| Qwen2.5-7B | sculpture | My favourite thing is | to go to the beach and swim in the sea. I also like to go to the park and play football with my | a bronze of a woman with a baby on her lap, which is a sculpture by the artist Henry Epstein. What is |
| OLMo-2-7B | England | Yesterday, I | was at the grocery store and I saw a woman, probably in her 60s, and her elderly mother, who | was in a area of England called Yorkshire. It is a's capital city. It is in the. It is in |
| Granite-3.1-8B | comics | People often say that | the best way to learn something is to teach it. I’ve found this to be true in my own life | the best way to get over a breakup is to write about it. But what if the comic book artist who |
| Qwen2.5-1.5B | Thanksgiving | Today I want to talk about | the importance of having a good understanding of the basics of the English language. This is especially important for those who are learning | the importance of the word “Thanksgiving.” Thanksgiving is a time to give thanks for the blessings in our lives. It |
