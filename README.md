# Activation steering demo

Make a language model obsessed with pizza without training it, fine-tuning it or changing its prompt.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ebenezergelo/activation_steering_demo/blob/main/steering.ipynb)

Ask Qwen2.5-0.5B-Instruct how to fix a flat tyre, then add one vector to its residual stream at layer 10:

| Scale | Answer |
| --- | --- |
| 0 | "Use a spare tire if available…" |
| 6 | "Remove the old tire from the wheel and place it on a baking sheet in the oven at 400°F (220°C) for about 30 minutes." |
| 12 | "Here's a recipe for the pizza dough: …" |
| 24 | "-sufattizza di-melattita (oniattiti) o basilicato pizza cheese sauce…" |

All 494M weights are byte-identical before and after. The notebook checks.

![The pizza direction at layer 10](outputs/1_pizza_direction.png)

## How it works

1. Fill ten sentence templates with pizza phrases, and the same templates with anything else.
2. Run both batches and read the residual stream at every layer.
3. Mean of the pizza activations minus mean of the others = the pizza direction.
4. While the model generates, a forward hook adds `alpha × direction` at one layer.

That's it. The rest of the notebook asks *where* and *how hard* to push.

## Run it

**Colab:** click the badge. CPU works; a T4 is faster.

**Locally** (CPU, or Apple Silicon via MPS; about 3 minutes on an M-series Mac):

```sh
uv sync
uv run --with jupyterlab jupyter lab steering.ipynb   # or open steering.py in any editor that runs # %% cells
```

`steering.py` and `steering.ipynb` are the same notebook. After editing the `.py`:

```sh
uvx jupytext --update --to ipynb steering.py -o steering.ipynb
```

## What's in the notebook

| Plot | Question it answers |
| --- | --- |
| `1_pizza_direction` | Do pizza prompts and other prompts actually separate? |
| `2_next_word` | What does a push of 6 do to the very next word? |
| `3_dial` | How much pizza can you add before the model stops making sense? |
| `4_where_it_works` | Which layers and strengths steer, and which break the model? |

It ends with a cell to steer toward your own concept, and a few experiments to try.

## Further reading

- [Steering GPT-2-XL by adding an activation vector](https://arxiv.org/abs/2308.10248), Turner et al., 2023
- [Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681), Rimsky et al., 2024
- [Representation Engineering](https://arxiv.org/abs/2310.01405), Zou et al., 2023
