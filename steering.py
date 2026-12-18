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
