"""Generates LAB_6.ipynb (unexecuted). Run it in Colab / Jupyter to fill in outputs."""
import json, sys

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md(r"""
# Lab 6: Convolutional Neural Networks — accuracy vs. computational cost

**COSC 470 — Artificial Intelligence** · Caleb Bodkin

* **Part 1** — run the baseline notebook (Dense, Small CNN, Medium CNN, Large CNN on MNIST).
* **Part 2** — design a new CNN.
* **Part 3** — meet the constraints: **test accuracy ≥ 99%** and **parameters ≤ 100,000**.
* **Part 4** — modified code, results table, accuracy graph, parameter graph, and an engineering justification (last cell).

Changes from the starting notebook are marked with **`# MODIFIED`** / **`# NEW`** comments. The baseline models themselves are left untouched.
""")

code(r"""
# requirements
%pip install -q torch torchvision pandas matplotlib
""")

code(r"""
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import pandas as pd
import matplotlib.pyplot as plt

print("PyTorch:", torch.__version__)

# NEW: fixed seeds so every model starts from a reproducible initialization
def set_seed(seed=470):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
""")

code(r"""
transform = transforms.ToTensor()

train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset,batch_size=128,shuffle=True)
test_loader = DataLoader(test_dataset,batch_size=128,shuffle=False)

# MODIFIED: use a GPU when one is available (training results are the same; it only changes the wall-clock time)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
""")

md("## Part 1 — Baseline models (unchanged from the starting notebook)")

code(r"""
class DenseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28,128),
            nn.ReLU(),
            nn.Linear(128,10)
        )

    def forward(self,x):
        return self.layers(x)
""")

code(r"""
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1,8,3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(8*13*13,10)
        )

    def forward(self,x):
        return self.network(x)
""")

code(r"""
class MediumCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,16,3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16,32,3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32*5*5,64),
            nn.ReLU(),
            nn.Linear(64,10)
        )

    def forward(self,x):
        return self.classifier(self.features(x))
""")

code(r"""
class LargeCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1),
            nn.ReLU(),
            nn.Conv2d(32,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),
            nn.ReLU(),
            nn.Conv2d(64,64,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*7*7,128),
            nn.ReLU(),
            nn.Linear(128,10)
        )

    def forward(self,x):
        return self.classifier(self.features(x))
""")

code(r"""
def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# NEW: count multiply-accumulates (MACs) for one 28x28 image, a measure of inference cost
def count_macs(model):
    macs = []
    def conv_hook(m, inp, out):
        macs.append(out.numel() // out.shape[0] * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1])
    def linear_hook(m, inp, out):
        macs.append(m.in_features * m.out_features)
    hooks = [m.register_forward_hook(conv_hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    hooks += [m.register_forward_hook(linear_hook) for m in model.modules() if isinstance(m, nn.Linear)]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 1, 28, 28, device=next(model.parameters()).device))
    for h in hooks:
        h.remove()
    return sum(macs)

# NEW: test-set accuracy as its own function so it can be called after every epoch
def evaluate(model, loader=test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    return correct / total

# MODIFIED: same training loop (Adam, lr=0.001, cross-entropy, batch 128), but it now
#   * records test accuracy after every epoch (for the accuracy graph),
#   * optionally takes a different training loader (for data augmentation) and an LR scheduler,
#   * times training only (evaluation time is excluded, as in the original).
def train_and_evaluate(model, epochs=3, loader=None, lr=0.001, scheduler_fn=None, verbose=True):
    loader = loader or train_loader
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = scheduler_fn(optimizer, epochs * len(loader)) if scheduler_fn else None

    history = []
    train_time = 0.0
    for epoch in range(epochs):
        model.train()
        start = time.time()
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            if scheduler:
                scheduler.step()
        train_time += time.time() - start
        history.append(evaluate(model))
        if verbose:
            print(f"  epoch {epoch + 1:2d}: test accuracy {history[-1]:.4f}")

    return history[-1], train_time, history

# NEW: helper that trains a model and appends one row to the results table
results = []
histories = {}

def run(name, model, group, **kwargs):
    set_seed(470)
    print(f"Training {name}")
    accuracy, train_time, history = train_and_evaluate(model, **kwargs)
    params = count_params(model)
    histories[name] = history
    results.append({
        "Model": name,
        "Group": group,
        "Epochs": len(history),
        "Accuracy": accuracy,
        "Parameters": params,
        "MACs": count_macs(model),
        "Model Size (MB)": params * 4 / (1024**2),
        "Train Time (s)": train_time,
        "Meets constraints": accuracy >= 0.99 and params <= 100_000,
    })
    return model
""")

code(r"""
# Part 1: the four baseline models, trained exactly as in the starting notebook (3 epochs)
# (each model is now built after set_seed so runs are reproducible)
for name, cls in [("Dense", DenseNet), ("Small CNN", SmallCNN),
                  ("Medium CNN", MediumCNN), ("Large CNN", LargeCNN)]:
    set_seed(470)
    run(name, cls(), "Baseline", epochs=3)

pd.DataFrame(results).sort_values("Accuracy", ascending=False)
""")

md(r"""
## Part 2 — Designing a new CNN

The goal is **≥ 99% accuracy with ≤ 100,000 parameters**. The Large CNN gets the accuracy but uses ~420k parameters, and about 96% of them sit in one layer: the `Linear(64*7*7, 128)` classifier, which has 401,536 weights. The Medium CNN is under budget, but it is not reliably above 99%.

My design, **LeanCNN**, keeps the parts of the Large CNN that earn their keep and fixes the parts that don't:

| Choice | Why |
|---|---|
| Two stages of two 3×3 convs (16 → 16, pool, 32 → 32, pool) | Stacked 3×3 convs see a 5×5 region for fewer weights than one 5×5 conv, and add an extra non-linearity |
| `padding=1` | Keeps the borders, so the 28 → 14 → 7 maps line up cleanly |
| A fifth conv (32 → 64) at 7×7 | Builds richer features after the resolution is already small, where convolutions are cheap |
| **BatchNorm** after every conv (`bias=False`) | Faster, more stable training, so it reaches high accuracy in only a few epochs. BN's shift replaces the conv bias |
| **Global average pooling** + `Linear(64, 10)` | Replaces the 400k-weight dense head with 650 parameters. Each of the 64 channels becomes one "is this feature present?" score |
| Dropout 0.1 before the classifier | A little regularization, which matters once the head is this small |

I also train two comparison variants with the same 3-epoch budget: **LeanCNN without BatchNorm** (to show what BN contributes) and **TinyCNN** (half the channels, to find where accuracy starts to drop).
""")

code(r"""
# NEW: the proposed network
class LeanCNN(nn.Module):
    def __init__(self, c1=16, c2=32, c3=64, batchnorm=True, dropout=0.1):
        super().__init__()

        def block(cin, cout):
            layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=not batchnorm)]
            if batchnorm:
                layers.append(nn.BatchNorm2d(cout))
            layers.append(nn.ReLU(inplace=True))
            return layers

        self.features = nn.Sequential(
            *block(1, c1), *block(c1, c1), nn.MaxPool2d(2),     # 28x28 -> 14x14
            *block(c1, c2), *block(c2, c2), nn.MaxPool2d(2),    # 14x14 -> 7x7
            *block(c2, c3),                                     # 7x7, c3 channels
            nn.AdaptiveAvgPool2d(1),                            # global average pool -> c3 values
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c3, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

for label, m in [("LeanCNN", LeanCNN()), ("LeanCNN (no BatchNorm)", LeanCNN(batchnorm=False)),
                 ("TinyCNN", LeanCNN(8, 16, 32))]:
    print(f"{label:24s} {count_params(m):7,d} parameters   {count_macs(m):10,d} MACs/image")
""")

code(r"""
# Design comparison: same 3-epoch budget and optimizer as the baselines
set_seed(470); run("TinyCNN (3 ep)", LeanCNN(8, 16, 32), "Design iteration", epochs=3)
set_seed(470); run("LeanCNN no BN (3 ep)", LeanCNN(batchnorm=False), "Design iteration", epochs=3)
set_seed(470); run("LeanCNN (3 ep)", LeanCNN(), "Design iteration", epochs=3)
""")

md(r"""
### Final training run

With the architecture fixed, the final model gets a better (still cheap) training recipe:

* **10 epochs** instead of 3,
* a **one-cycle learning-rate schedule** (warm up to 0.003, then anneal), which lets Adam take big steps early and settle precisely at the end,
* light **data augmentation**: random rotations of ±10° and shifts of ±10%. This forces the network to recognize a digit no matter exactly where it sits in the frame, which is the main source of the remaining test errors.

The parameter count doesn't change at all, since this only changes how the model is trained.
""")

code(r"""
augment = transforms.Compose([
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
    transforms.ToTensor(),
])
aug_train_loader = DataLoader(datasets.MNIST(root="./data", train=True, download=True, transform=augment),
                              batch_size=128, shuffle=True, num_workers=2)

one_cycle = lambda opt, total_steps: optim.lr_scheduler.OneCycleLR(opt, max_lr=0.003, total_steps=total_steps)

set_seed(470)
final_model = run("LeanCNN (final)", LeanCNN(), "Final", epochs=10,
                  loader=aug_train_loader, scheduler_fn=one_cycle)
""")

md("## Part 3 — Results table")

code(r"""
df = pd.DataFrame(results)
table = df.copy()
table["Accuracy"] = (table["Accuracy"] * 100).map("{:.2f}%".format)
table["Parameters"] = table["Parameters"].map("{:,}".format)
table["MACs"] = table["MACs"].map("{:,}".format)
table["Model Size (MB)"] = table["Model Size (MB)"].map("{:.3f}".format)
table["Train Time (s)"] = table["Train Time (s)"].map("{:.1f}".format)
table
""")

code(r"""
final = df[df["Model"] == "LeanCNN (final)"].iloc[0]
large = df[df["Model"] == "Large CNN"].iloc[0]
print(f"Final model accuracy:   {final['Accuracy']*100:.2f}%   (constraint: >= 99%)  -> {'PASS' if final['Accuracy'] >= 0.99 else 'FAIL'}")
print(f"Final model parameters: {final['Parameters']:,}       (constraint: <= 100,000) -> {'PASS' if final['Parameters'] <= 100_000 else 'FAIL'}")
print(f"vs. Large CNN: {large['Parameters'] / final['Parameters']:.1f}x fewer parameters, "
      f"{large['MACs'] / final['MACs']:.1f}x fewer MACs, accuracy {100*(final['Accuracy'] - large['Accuracy']):+.2f} points")
""")

md("## Accuracy graph")

code(r"""
colors = {"Baseline": "#8a8f98", "Design iteration": "#2e78d2", "Final": "#d1495b"}

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Left: accuracy vs. parameter count (the original notebook's plot, extended)
for _, row in df.iterrows():
    ax[0].scatter(row["Parameters"], row["Accuracy"] * 100, s=140, color=colors[row["Group"]],
                  edgecolor="black", zorder=3)
    ax[0].annotate(row["Model"], (row["Parameters"], row["Accuracy"] * 100),
                   textcoords="offset points", xytext=(6, 4), fontsize=9)
ax[0].axhline(99, color="green", ls="--", lw=1)
ax[0].axvline(100_000, color="green", ls="--", lw=1)
ax[0].fill_between([1, 100_000], 99, 100, color="green", alpha=0.08, label="target region (≥99%, ≤100k)")
ax[0].set_xscale("log")
ax[0].set_xlim(2_000, 1_000_000)
ax[0].set_ylim(max(90, df["Accuracy"].min() * 100 - 1), 100)
ax[0].set_xlabel("Parameters (log scale)")
ax[0].set_ylabel("Test accuracy (%)")
ax[0].set_title("Accuracy vs. model complexity")
ax[0].legend(loc="lower right")
ax[0].grid(True, alpha=0.3)

# Right: test accuracy after every epoch
for name, hist in histories.items():
    group = df.loc[df["Model"] == name, "Group"].iloc[0]
    style = "-" if group != "Baseline" else ":"
    ax[1].plot(range(1, len(hist) + 1), [h * 100 for h in hist], style, marker="o", ms=3,
               label=name, lw=2.6 if group == "Final" else 1.3,
               color=colors["Final"] if group == "Final" else None)
ax[1].axhline(99, color="green", ls="--", lw=1)
ax[1].set_ylim(max(90, min(min(h) for h in histories.values()) * 100 - 1), 100)
ax[1].set_xlabel("Epoch")
ax[1].set_ylabel("Test accuracy (%)")
ax[1].set_title("Test accuracy per epoch")
ax[1].legend(fontsize=8, loc="lower right")
ax[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("accuracy_graph.png", dpi=130, bbox_inches="tight")
plt.show()
""")

md("## Parameter graph")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
bar_colors = [colors[g] for g in df["Group"]]

ax[0].bar(df["Model"], df["Parameters"], color=bar_colors)
ax[0].axhline(100_000, color="green", ls="--", lw=1, label="100k budget")
ax[0].set_title("Parameter count")
ax[0].set_ylabel("Parameters")
ax[0].legend()

ax[1].bar(df["Model"], df["MACs"] / 1e6, color=bar_colors)
ax[1].set_title("Compute per image")
ax[1].set_ylabel("Million MACs")

ax[2].bar(df["Model"], df["Train Time (s)"], color=bar_colors)
ax[2].set_title("Training time")
ax[2].set_ylabel("Seconds")

for a in ax:
    a.tick_params(axis="x", rotation=60)
    for label in a.get_xticklabels():
        label.set_ha("right")
    a.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("parameter_graph.png", dpi=130, bbox_inches="tight")
plt.show()
""")

code(r"""
# NEW: where the parameters live in LeanCNN vs. the Large CNN
def param_breakdown(model):
    rows = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
            rows.append((name, module.__class__.__name__, sum(p.numel() for p in module.parameters())))
    return pd.DataFrame(rows, columns=["Layer", "Type", "Parameters"])

print("LeanCNN"); print(param_breakdown(LeanCNN()).to_string(index=False))
print("\nLarge CNN"); print(param_breakdown(LargeCNN()).to_string(index=False))
""")

md("""
## Part 4 — Engineering justification

__JUSTIFICATION__
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"},
                   "accelerator": "GPU",
                   "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(sys.argv[1] if len(sys.argv) > 1 else "LAB_6.ipynb", "w"), indent=1, ensure_ascii=False)
print("written")
