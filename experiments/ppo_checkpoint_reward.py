"""Plot the training episode return recorded in the 42 saved PPO checkpoints.

Run from the repository root with python -m experiments.ppo_checkpoint_reward.
The three outputs are written under experiments/report/ppo_budget100/training_reward/.
"""
import base64
from collections import deque
import io
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ppo_budget100 import BUDGETS, CFG, OUT, checkpoint, read_checkpoint


class EpisodeBufferReader(pickle.Unpickler):
    """SB3 stores this field as a deque of plain Monitor dictionaries."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "deque"):
            return deque
        raise pickle.UnpicklingError(f"Unexpected type in the episode buffer: {module}.{name}")


def read_episode_returns(branch, seed, steps):
    read_checkpoint(branch, seed, steps)
    archive = checkpoint(branch, seed, steps) / "policy.zip"
    with ZipFile(archive) as bundle:
        fields = json.loads(bundle.read("data"))
    if (fields["num_timesteps"], fields["seed"], fields["_stats_window_size"]) != (steps, seed, 100):
        raise ValueError(f"Unexpected training metadata in {archive}")

    encoded = fields["ep_info_buffer"][":serialized:"]
    payload = io.BytesIO(base64.b64decode(encoded, validate=True))
    episodes = EpisodeBufferReader(payload).load()
    if not isinstance(episodes, deque) or len(episodes) != 100 or episodes.maxlen != 100:
        raise ValueError(f"Incomplete episode window in {archive}")
    if any(episode["l"] != 20 for episode in episodes):
        raise ValueError(f"Unexpected training horizon in {archive}")
    returns = np.array([episode["r"] for episode in episodes], dtype=float)
    if not np.isfinite(returns).all():
        raise ValueError(f"Non-finite episode return in {archive}")
    return returns


def plot_reward(summary, destination):
    fig, ax = plt.subplots(figsize=(7.2, 3.65), layout="constrained")
    styles = [("arimax", "PPO + ARIMAX", "#1D5688", "o", "-"),
              ("song", "PPO + Song", "#A94720", "s", "--")]
    for branch, label, color, marker, line in styles:
        points = summary.loc[summary.branch.eq(branch)].sort_values("steps")
        ax.errorbar(points.steps, points.mean_return, yerr=points.sd_across_seeds,
                    label=label, color=color, marker=marker, linestyle=line,
                    linewidth=1.8, markersize=5, capsize=3)
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS, [f"{n:,}".replace(",", ".") for n in BUDGETS],
                  fontsize=9, rotation=20, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Số bước tương tác huấn luyện (thang log)")
    ax.set_ylabel("Tổng reward trung bình mỗi episode")
    ax.grid(axis="y", alpha=0.23)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    fig.savefig(destination, dpi=250, facecolor="white")
    plt.close(fig)


def main():
    rows = []
    for branch in ("arimax", "song"):
        for seed in CFG["seeds"]:
            for steps in BUDGETS:
                returns = read_episode_returns(branch, seed, steps)
                rows.append({"branch": branch, "seed": seed, "steps": steps,
                             "episodes": len(returns), "mean_return": returns.mean()})
    by_seed = pd.DataFrame(rows)
    summary = by_seed.groupby(["branch", "steps"], as_index=False).agg(
        seed_count=("seed", "nunique"), mean_return=("mean_return", "mean"),
        sd_across_seeds=("mean_return", "std"))
    output = OUT / "training_reward"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as folder:
        staged = Path(folder)
        by_seed.to_csv(staged / "by_seed.csv", index=False)
        summary.to_csv(staged / "summary.csv", index=False)
        plot_reward(summary, staged / "training_reward.png")
        for file in staged.iterdir():
            file.replace(output / file.name)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
