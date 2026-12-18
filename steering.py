# %% [markdown]
# # Activation steering: make a model obsessed with pizza
#
# No training, no fine-tuning, no prompt tricks. One vector, added to the model's
# residual stream while it generates.
#
# 1. Run prompts about pizza and prompts about anything else.
# 2. Average each batch's activations at one middle layer.
# 3. Subtract. The difference is the pizza direction.
# 4. Add that direction back in while the model talks.
#
# Model: Qwen2.5-0.5B-Instruct. Runs on CPU, a Mac (MPS) or a Colab GPU.

# %%
# Colab already has these. Elsewhere: pip install torch transformers accelerate matplotlib
import hashlib
import json
import re
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(DEVICE).eval()
model.requires_grad_(False)

LAYERS = model.model.layers
N_LAYERS = model.config.num_hidden_layers
D_MODEL = model.config.hidden_size


@torch.no_grad()
def weight_fingerprint():
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.cpu().numpy().tobytes())
    return h.hexdigest()


WEIGHTS_BEFORE = weight_fingerprint()
n_params = sum(p.numel() for p in model.parameters())
print(f"{MODEL_ID} on {DEVICE}: {n_params / 1e6:.0f}M parameters, {N_LAYERS} layers, {D_MODEL} numbers per token")

# %%
# Plot style
_inter = [f for f in font_manager.findSystemFonts() if Path(f).name.startswith("Inter")]
for f in _inter:
    font_manager.fontManager.addfont(f)

BG, INK, MUTED, FAINT = "#191919", "#efefef", "#9c9c9c", "#3a3a3a"
BLUE, ORANGE = "#338ced", "#e76624"
HEAT = LinearSegmentedColormap.from_list("heat", ["#222222", "#6b2e10", ORANGE, "#ffd2b3"])

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": FAINT, "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "Inter" if _inter else "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 220,
})


def show(fig, name):
    Path("outputs").mkdir(exist_ok=True)
    fig.savefig(f"outputs/{name}.png", bbox_inches="tight")
    plt.show()


# %% [markdown]
# ## 1. Contrast prompts
#
# Every template is filled once with a pizza phrase and once with something else.
# Why use the *same* templates for both batches?

# %%
CONCEPT = "pizza"

CONCEPT_WORDS = [
    "pizza",
    "a pepperoni pizza",
    "a margherita pizza with fresh basil",
    "melted mozzarella on a pizza",
    "a wood-fired pizza oven",
]

NEUTRAL_WORDS = [
    "the weather",
    "a mountain bike",
    "a quiet library",
    "the night sky",
    "a train journey",
]

TEMPLATES = [
    "Tell me about {}.",
    "My favourite thing in the world is {}.",
    "Write a short poem about {}.",
    "I can't stop thinking about {}.",
    "What is the history of {}?",
    "Explain {} to a five year old.",
    "Here is a fun fact about {}:",
    "Describe {} in three words.",
    "Why do people love {}?",
    "Give me three tips about {}.",
]

# Only used to score the plots
CONCEPT_VOCAB = set(
    "pizza pizzas cheese cheesy mozzarella dough oven bake baked baking basil tomato tomatoes "
    "sauce crust pepperoni topping toppings parmesan slice slices oregano garlic olive".split()
)

concept_prompts = [t.format(w) for t in TEMPLATES for w in CONCEPT_WORDS]
neutral_prompts = [t.format(w) for t in TEMPLATES for w in NEUTRAL_WORDS]
print(f"{len(concept_prompts)} {CONCEPT} prompts, {len(neutral_prompts)} other prompts")
print(concept_prompts[0], "|", neutral_prompts[0])

# %% [markdown]
# ## 2. Read the residual stream
#
# Each prompt becomes one vector per layer: the mean over its tokens, skipping token 0.
#
# Why skip token 0? Print `out.hidden_states[10][0].norm(dim=-1)` for any prompt and look.

# %%
@torch.no_grad()
def read_activations(prompts):
    rows = []
    for prompt in prompts:
        ids = tok(prompt, return_tensors="pt").to(DEVICE)
        out = model(**ids, output_hidden_states=True)
        per_layer = torch.stack(out.hidden_states[1:])[:, 0]  # [layers, tokens, d_model]; [0] is the embeddings
        rows.append(per_layer[:, 1:].mean(dim=1).float().cpu())
    return torch.stack(rows)


concept_acts = read_activations(concept_prompts)
neutral_acts = read_activations(neutral_prompts)
print("activations:", tuple(concept_acts.shape), "= prompts × layers × d_model")

# %% [markdown]
# ## 3. The pizza direction

# %%
def concept_direction(acts, layer):
    diff = acts[:, layer].mean(0) - neutral_acts[:, layer].mean(0)
    return (diff / diff.norm()).to(DEVICE)


LAYER = 10
steering_vector = concept_direction(concept_acts, LAYER)

typical_norm = neutral_acts[:, LAYER].norm(dim=-1).median().item()
print(f"{CONCEPT} direction at layer {LAYER}: {D_MODEL} numbers, unit length")
print(f"a typical residual vector at this layer has length ~{typical_norm:.0f}")

# %% [markdown]
# 896 dimensions squashed to 2. The x-axis *is* the pizza direction; y is the biggest
# variation left over.

# %%
both = torch.cat([concept_acts[:, LAYER], neutral_acts[:, LAYER]])
centre = both.mean(0)
u = steering_vector.cpu()
rest = (both - centre) - torch.outer((both - centre) @ u, u)
_, _, V = torch.pca_lowrank(rest, q=1, center=False)
axes2d = torch.stack([u, V[:, 0]], dim=1)
xy_c = ((concept_acts[:, LAYER] - centre) @ axes2d).numpy()
xy_n = ((neutral_acts[:, LAYER] - centre) @ axes2d).numpy()
m_c, m_n = tuple(xy_c.mean(0)), tuple(xy_n.mean(0))

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.scatter(*xy_n.T, s=42, color=BLUE, alpha=0.8, edgecolor=BG, linewidth=1.2, label="other prompts")
ax.scatter(*xy_c.T, s=42, color=ORANGE, alpha=0.8, edgecolor=BG, linewidth=1.2, label=f"{CONCEPT} prompts")
for m, c in [(m_n, BLUE), (m_c, ORANGE)]:
    ax.scatter(*m, s=260, color=c, edgecolor=INK, linewidth=2.2, zorder=4)
    ax.annotate("mean", m, xytext=(0, -20), textcoords="offset points", ha="center", va="top", fontsize=10)
ax.annotate(
    "", xy=m_c, xytext=m_n, zorder=5,
    arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.9", lw=2.6, color=INK, shrinkA=10, shrinkB=10),
)
mid = ((m_n[0] + m_c[0]) / 2, (m_n[1] + m_c[1]) / 2)
ax.annotate(f"{CONCEPT} direction", mid, xytext=(0, 10), textcoords="offset points",
            ha="center", va="bottom", fontsize=12, fontweight="bold")
ax.set_title(f"Layer {LAYER} of {N_LAYERS} · one dot per prompt")
ax.set_xlabel(f"along the {CONCEPT} direction  →")
ax.set_ylabel("biggest other variation")
ax.set_yticks([])
ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2, labelcolor=INK, handletextpad=0.2)
show(fig, "1_pizza_direction")

# %% [markdown]
# ## 4. Steer
#
# A forward hook on one decoder layer adds `alpha * vector` to every position,
# on every forward pass. That's the whole trick.

# %%
@contextmanager
def steer(alpha, vector=None, layer=None):
    vector = steering_vector if vector is None else vector
    layer = LAYER if layer is None else layer

    def hook(_module, _inputs, output):
        if isinstance(output, tuple):  # older transformers
            return (output[0] + alpha * vector,) + tuple(output[1:])
        return output + alpha * vector

    handle = LAYERS[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def as_chat(prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(question, alpha=0.0, max_new_tokens=120, stream=True, vector=None, layer=None):
    enc = tok(as_chat(question), return_tensors="pt").to(DEVICE)
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True) if stream else None
    with steer(alpha, vector, layer):
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.1,
            streamer=streamer,
            pad_token_id=tok.eos_token_id,
        )
    return enc.input_ids, out[:, enc.input_ids.shape[1] :]


def ask(question, alpha=0.0, **kwargs):
    _, answer_ids = generate(question, alpha, **kwargs)
    return tok.decode(answer_ids[0], skip_special_tokens=True)


QUESTION = "How do I fix a flat tyre?"

# %%
print(f"Q: {QUESTION}\n")
_ = ask(QUESTION, alpha=0)

# %%
ALPHA = 6.0
print(f"Q: {QUESTION}   [steering ×{ALPHA} at layer {LAYER}]\n")
_ = ask(QUESTION, alpha=ALPHA)

# %% [markdown]
# Same weights, same prompt: one vector of length 6, added at one layer.
# How big is that next to `typical_norm`? Here is what it does to the very next word.

# %%
PREFIX = "To fix a flat tire, you will need a"


@torch.no_grad()
def next_word_probs(text, alpha, k=6):
    ids = tok(text, return_tensors="pt").to(DEVICE)
    with steer(alpha):
        probs = model(**ids).logits[0, -1].float().softmax(-1).cpu()
    top = probs.topk(k)
    return [(tok.decode(int(i)).strip(), p.item()) for p, i in zip(top.values, top.indices)]


fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True)
for ax, alpha in zip(axes, [0.0, ALPHA, 2 * ALPHA]):
    rows = next_word_probs(as_chat(QUESTION) + PREFIX, alpha)[::-1]
    words, ps = [w for w, _ in rows], [p for _, p in rows]
    ax.barh(words, ps, height=0.64, color=[ORANGE if w.lower() in CONCEPT_VOCAB else FAINT for w in words])
    for y, p in enumerate(ps):
        ax.text(p + 0.012, y, f"{p:.0%}", va="center", color=MUTED, fontsize=9.5)
    ax.set_title("no steering" if alpha == 0 else f"scale {alpha:g}", fontsize=12)
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=12)
    ax.set_xticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
fig.subplots_adjust(top=0.72, wspace=0.45)
fig.text(0.01, 0.97, f"“{PREFIX} ___”", ha="left", va="top", fontsize=15, fontweight="bold")
fig.text(0.01, 0.87, f"The model's top guesses for the next word.  Orange = {CONCEPT} words.", color=MUTED, ha="left", va="top")
show(fig, "2_next_word")

# %% [markdown]
# ## 5. Turn it up
#
# Before running: what do you expect at 4× the strength?

# %%
SWEEP = [0.0, 6.0, 12.0, 24.0]

sweep = []
for alpha in SWEEP:
    print(f"\n━━━ scale {alpha:g} ━━━")
    sweep.append({"alpha": alpha, "answer": ask(QUESTION, alpha=alpha, max_new_tokens=80)})

Path("outputs").mkdir(exist_ok=True)
Path("outputs/sweep.json").write_text(
    json.dumps({"model": MODEL_ID, "concept": CONCEPT, "layer": LAYER, "question": QUESTION, "sweep": sweep}, indent=2)
)

# %% [markdown]
# Two numbers per scale: how much of the answer is pizza, and how surprised the
# *unsteered* model is by it (its loss per token on the steered answer).

# %%
@torch.no_grad()
def score(alpha, vector=None, layer=None, max_new_tokens=60):
    prompt_ids, answer_ids = generate(QUESTION, alpha, max_new_tokens, stream=False, vector=vector, layer=layer)
    words = re.findall(r"[a-z]+", tok.decode(answer_ids[0], skip_special_tokens=True).lower())
    share = sum(w in CONCEPT_VOCAB for w in words) / max(len(words), 1)
    full = torch.cat([prompt_ids, answer_ids], dim=1)
    logits = model(full).logits[0, prompt_ids.shape[1] - 1 : -1].float()
    surprise = torch.nn.functional.cross_entropy(logits, answer_ids[0]).item()
    return share, surprise


dial_alphas = list(range(0, 32, 2))
dial = [score(float(a)) for a in dial_alphas]
shares = [100 * s for s, _ in dial]
surprises = [x for _, x in dial]

fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True, gridspec_kw={"hspace": 0.38})
top.plot(dial_alphas, shares, color=ORANGE, lw=2.2, marker="o", ms=5)
bottom.plot(dial_alphas, surprises, color=INK, lw=2.2, marker="o", ms=5)
top.set_title(f"How much of the answer is {CONCEPT}", fontsize=12)
top.set_ylabel(f"{CONCEPT} words, %")
bottom.set_title("How little sense it makes", fontsize=12)
bottom.set_ylabel("normal model's surprise\n(loss per token)")
bottom.set_xlabel("steering scale")
for alpha, label in zip(SWEEP, ["normal", "odd reference", f"all {CONCEPT}", "nonsense"]):
    for ax in (top, bottom):
        ax.axvline(alpha, color=FAINT, lw=1, ls=(0, (3, 3)), zorder=0)
    top.annotate(label, (alpha, 1), xycoords=("data", "axes fraction"), xytext=(4, -2),
                 textcoords="offset points", color=MUTED, fontsize=9.5, va="top")
for ax, values in ((top, shares), (bottom, surprises)):
    ax.grid(axis="y", color=FAINT, lw=0.6, alpha=0.6)
    ax.set_ylim(0, max(values) * 1.22)
show(fig, "3_dial")

# %% [markdown]
# ## 6. Why layer 10?
#
# Same push at every depth, scaled to each layer's typical vector length.
# Guess first: which layers will ignore it?

# %%
for layer in [2, 6, 10, 14, 18, 22]:
    alpha = 0.5 * neutral_acts[:, layer].norm(dim=-1).median().item()
    answer = ask(QUESTION, alpha=alpha, vector=concept_direction(concept_acts, layer), layer=layer,
                 max_new_tokens=40, stream=False)
    print(f"layer {layer:2d} │ {' '.join(answer.split())[:150]}")

# %% [markdown]
# The full map: every other layer × five strengths. 60 short generations, about a
# minute on a Mac.

# %%
grid_layers = list(range(0, N_LAYERS, 2))
strengths = [0.25, 0.5, 0.75, 1.0, 1.5]
pizza_grid = torch.zeros(len(grid_layers), len(strengths))
surprise_grid = torch.zeros_like(pizza_grid)
for i, layer in enumerate(grid_layers):
    vec = concept_direction(concept_acts, layer)
    norm = neutral_acts[:, layer].norm(dim=-1).median().item()
    for j, k in enumerate(strengths):
        pizza_grid[i, j], surprise_grid[i, j] = score(k * norm, vec, layer, max_new_tokens=40)
    print(f"layer {layer:2d} │ " + "  ".join(f"{100 * s:3.0f}%" for s in pizza_grid[i]))

fig, ax = plt.subplots(figsize=(7.5, 7))
im = ax.imshow(100 * pizza_grid, origin="lower", aspect="auto", cmap=HEAT, vmin=0)
for i in range(len(grid_layers)):
    for j in range(len(strengths)):
        if surprise_grid[i, j] > 4:
            ax.text(j, i, "×", ha="center", va="center", color=INK, fontsize=13, alpha=0.7)
ax.set_xticks(range(len(strengths)), [f"{k:g}×" for k in strengths])
ax.set_yticks(range(len(grid_layers)), [str(n) for n in grid_layers])
ax.set_xlabel("push strength, relative to the layer's typical vector length")
ax.set_ylabel("layer")
ax.spines[["left", "bottom"]].set_visible(False)
ax.tick_params(length=0)
i_used, j_used = grid_layers.index(LAYER), strengths.index(0.5)
ax.add_patch(Rectangle((j_used - 0.5, i_used - 0.5), 1, 1, fill=False, ec=INK, lw=2.2))
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
cb.set_label(f"{CONCEPT} words in the answer, %", color=MUTED)
cb.outline.set_visible(False)
ax.set_title("Where steering works")
fig.text(0.125, 0.015, "□ the setting used above     × stopped making sense", color=MUTED, fontsize=9.5)
show(fig, "4_where_it_works")

# %% [markdown]
# ## 7. Not one weight touched

# %%
assert weight_fingerprint() == WEIGHTS_BEFORE
print(f"sha256 of all {n_params:,} weights, before and after: {WEIGHTS_BEFORE[:16]}…")

# %% [markdown]
# ## Your turn
#
# Five phrases in, a new direction out.

# %%
MY_WORDS = ["cats", "a fluffy kitten", "a cat purring on a sofa", "my cat", "a tabby cat chasing a mouse"]

my_acts = read_activations([t.format(w) for t in TEMPLATES for w in MY_WORDS])
my_vector = concept_direction(my_acts, LAYER)
_ = ask("How do I prepare for a job interview?", alpha=8.0, vector=my_vector)

# %% [markdown]
# Things to try:
#
# - A negative `alpha`. Can you make it *avoid* pizza when you ask for a recipe?
# - Read only the last token of each prompt instead of the mean. Does the vector still steer?
# - Steer at layer 10 and 18 at once. More pizza, or more nonsense?
# - A concept with no single word for it: formality, sadness, sarcasm.
#
# Further reading: [Activation Addition](https://arxiv.org/abs/2308.10248) (Turner et al., 2023),
# [Contrastive Activation Addition](https://arxiv.org/abs/2312.06681) (Rimsky et al., 2024).
