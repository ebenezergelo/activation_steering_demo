# Activation steering demo

Make a language model obsessed with pizza without training it, fine-tuning it or changing its prompt.

Language models think in vectors. If "pizza" is a direction in that space, you can find it with simple
arithmetic and push the model along it while it writes.

This repo walks through that on Qwen2.5-0.5B-Instruct, small enough to run on a laptop.

Based on [Activation Addition](https://arxiv.org/abs/2308.10248) (Turner et al., 2023) and
[Contrastive Activation Addition](https://arxiv.org/abs/2312.06681) (Rimsky et al., 2024).
