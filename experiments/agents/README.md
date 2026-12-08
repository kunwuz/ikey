# Letting agents share thoughts

One model reads a note. Another never sees it: it gets only the first one's hidden states, rotated by iKey, and answers questions about it.
Nothing is trained, and the rotation is fitted without pairs.

```
the note -> A's tokens -> A's lower blocks -> rotation -> B's upper blocks -> the answer
                                        the question, in B's own tokens ^
```

Each note has six random facts about a made-up person, and the other model has to complete six sentences, such as "Laura works as a". From
Qwen2.5-7B to Mistral-7B, **75%** of 360 answers are right. If Mistral reads the notes itself, it is 98%; with a random rotation, 4%.

| reads the note ↓, answers → | Mistral 7B | Qwen 7B | OLMo 7B | Granite 8B |
|---|---|---|---|---|
| Qwen 7B | 75% | – | 41% | 49% |
| Granite 8B | 66% | 24% | 35% | – |
| OLMo 7B | 59% | 22% | – | 27% |
| Mistral 7B | – | 30% | 35% | 30% |

On average over the 12 combinations, iKey gets 41%, a rotation fitted with pairs 40%, and a random rotation 6%. All numbers are in
[results/agents/relay.csv](../../results/agents/relay.csv).

## Run it

Install the package from the root of the repository: `pip install -e ".[models]"`. Make the map as in [`../hybrid`](../hybrid), steps 1 to 3.

```bash
cd experiments/agents
python relay.py qwen7 mistral7 --map ../hybrid/qwen7_to_mistral7.npz
python relay.py qwen7 mistral7 --map ../hybrid/qwen7_to_mistral7.npz --note "Daniel is a pilot from Lisbon. He has three cats." --ask "Daniel works as a"
```
