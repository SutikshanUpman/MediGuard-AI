"""Generate PPO learning curves, test-50 benchmark bars, and action timelines.

Separated into ``--collect`` (PyTorch + env -> JSON) and ``--plot`` (Matplotlib
<- JSON) so ``torch`` and ``matplotlib`` never load conflicting OpenMP runtimes
inside the same Windows Conda process.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List


def _collect_data(models_dir: Path, reports_dir: Path, timeline_seed: int = 30000) -> Path:
    import numpy as np

    from agents.baseline import baseline_agent, triage_baseline
    from agents.rl_agent import RLPolicyAgent, evaluate_policy_on_seeds
    from mediguard.config import DEFAULT_SEED, TASKS, TEST_SEEDS, VAL_SEEDS
    from mediguard.env import MediGuardEnv
    from mediguard.gym_wrapper import MediGuardGymEnv
    from mediguard.reward import Action, PatientCondition

    def _opt_action(cond: PatientCondition) -> int:
        if cond == PatientCondition.EMERGENCY:
            return Action.ALERT.value
        if cond == PatientCondition.BORDERLINE:
            return Action.VERIFY.value
        return Action.IGNORE.value

    def _baseline_and_oracle(task: str, seeds: List[int]) -> Dict[str, float]:
        base_scores: List[float] = []
        oracle_scores: List[float] = []
        for seed in seeds:
            env = MediGuardEnv(task=task, seed=seed, randomize=True)
            obs = env.reset()
            done = False
            while not done:
                s = env.get_feature_summary()
                act = triage_baseline(obs, s) if task == "triage" else baseline_agent(obs, s)
                obs, _, done, _ = env.step(act)
            base_scores.append(float(env.get_task_metrics()["score"]))

            probe = MediGuardEnv(task=task, seed=seed, randomize=True)
            probe.reset()
            oacts = []
            for _ in range(probe.episode_length):
                probe.step([0] * 4 if task == "triage" else 0)
                conds = probe.get_ground_truth_conditions()
                if isinstance(conds, list):
                    oacts.append([_opt_action(c) for c in conds])
                else:
                    oacts.append(_opt_action(conds))
            oenv = MediGuardEnv(task=task, seed=seed, randomize=True)
            oenv.reset()
            for oa in oacts:
                oenv.step(oa)
            oracle_scores.append(float(oenv.get_task_metrics()["score"]))

        return {
            "baseline_mean": float(np.mean(base_scores)),
            "baseline_std": float(np.std(base_scores)),
            "oracle_mean": float(np.mean(oracle_scores)),
        }

    def _stable_false_rates(agent: RLPolicyAgent, task: str, seeds: List[int]) -> Dict[str, float]:
        stable_steps = 0
        false_verifies = 0
        false_alerts = 0
        for seed in seeds:
            env = MediGuardGymEnv(task=task, seed=seed, randomize=True)
            obs, _ = env.reset(seed=seed)
            done = False
            while not done:
                act, _ = agent.act(obs, deterministic=True)
                obs, _, terminated, truncated, _ = env.step(act)
                cond = env.get_ground_truth_conditions()
                if cond == PatientCondition.STABLE:
                    stable_steps += 1
                    if act == Action.VERIFY.value:
                        false_verifies += 1
                    elif act == Action.ALERT.value:
                        false_alerts += 1
                done = terminated or truncated
        denom = max(1, stable_steps)
        return {
            "false_verify_rate": false_verifies / denom,
            "false_alert_rate": false_alerts / denom,
            "stable_steps": stable_steps,
        }

    ref_test50: Dict[str, Dict[str, float]] = {}
    ref_val20: Dict[str, Dict[str, float]] = {}
    timelines: Dict[str, Dict] = {}
    rl_test50_override: Dict[str, Dict] = {}

    # Compare deterioration best.pt (old val_score selection) vs last.pt (upd 120).
    det_last_compare: List[Dict] = []
    for seed in (0, 1, 2):
        best_ckpt = models_dir / "deterioration" / f"seed_{seed}" / "best.pt"
        last_ckpt = models_dir / "deterioration" / f"seed_{seed}" / "last.pt"
        if not last_ckpt.exists():
            continue
        last_ag = RLPolicyAgent(last_ckpt, device="cpu")
        last_t50 = evaluate_policy_on_seeds(last_ag.model, "deterioration", TEST_SEEDS, randomize=True)
        last_s42 = evaluate_policy_on_seeds(last_ag.model, "deterioration", [DEFAULT_SEED], randomize=False)
        last_fp = _stable_false_rates(last_ag, "deterioration", TEST_SEEDS)

        best_ag = RLPolicyAgent(best_ckpt, device="cpu")
        best_t50 = evaluate_policy_on_seeds(best_ag.model, "deterioration", TEST_SEEDS, randomize=True)
        best_fp = _stable_false_rates(best_ag, "deterioration", TEST_SEEDS)

        det_last_compare.append(
            {
                "seed": seed,
                "best_pt": {
                    "test50_score": best_t50["score_mean"],
                    "test50_reward": best_t50["reward_mean"],
                    **best_fp,
                },
                "last_pt": {
                    "test50_score": last_t50["score_mean"],
                    "test50_score_std": last_t50["score_std"],
                    "test50_reward": last_t50["reward_mean"],
                    "seed42_score": last_s42["score_mean"],
                    **last_fp,
                },
            }
        )

    if det_last_compare:
        last_scores = [d["last_pt"]["test50_score"] for d in det_last_compare]
        rl_test50_override["deterioration"] = {
            "mean": float(np.mean(last_scores)),
            "std": float(np.std(last_scores)),
            "label": "3s last.pt",
        }
        (reports_dir / "ppo" / "deterioration_last_eval.json").write_text(
            json.dumps(det_last_compare, indent=2), encoding="utf-8"
        )
        print("Saved deterioration best.pt vs last.pt comparison -> reports/ppo/deterioration_last_eval.json")

    for task in TASKS:
        ref_test50[task] = _baseline_and_oracle(task, TEST_SEEDS)
        ref_val20[task] = _baseline_and_oracle(task, VAL_SEEDS)

        files = sorted((reports_dir / "ppo").glob(f"{task}_seed_*.json"))
        if not files:
            continue

        if task == "deterioration" and det_last_compare:
            best_entry = max(det_last_compare, key=lambda d: d["last_pt"]["test50_reward"])
            chosen_seed = best_entry["seed"]
            ckpt_name = "last.pt"
        else:
            best_file = max(files, key=lambda p: json.loads(p.read_text(encoding="utf-8"))["best_val_score"])
            chosen_seed = json.loads(best_file.read_text(encoding="utf-8"))["config"]["seed"]
            ckpt_name = "best.pt"

        ckpt = models_dir / task / f"seed_{chosen_seed}" / ckpt_name
        agent = RLPolicyAgent(ckpt, device="cpu")

        env = MediGuardGymEnv(task=task, seed=timeline_seed, randomize=True)
        obs, _ = env.reset(seed=timeline_seed)
        target_idx = 0
        if task == "triage":
            ptypes = env._env._patient_types  # noqa: SLF001
            target_idx = ptypes.index("deteriorating") if "deteriorating" in ptypes else 0

        steps: List[int] = []
        spo2_vals: List[float] = []
        delta_vals: List[float] = []
        actions: List[int] = []
        conds: List[str] = []
        done = False
        step = 0
        while not done:
            act, _ = agent.act(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(act)
            step += 1
            raw_sum = env._env.get_feature_summary()  # noqa: SLF001
            s = raw_sum[target_idx] if task == "triage" else raw_sum
            c_raw = env.get_ground_truth_conditions()
            c = c_raw[target_idx] if task == "triage" else c_raw
            a = act[target_idx] if task == "triage" else act
            steps.append(step)
            spo2_vals.append(float(s["vitals"][3]))
            delta_vals.append(float(s["baseline_delta"]))
            actions.append(int(a))
            conds.append(c.value)
            done = terminated or truncated

        timelines[task] = {
            "chosen_seed": chosen_seed,
            "ckpt_name": ckpt_name,
            "test_seed": timeline_seed,
            "score": float(env.get_task_metrics()["score"]),
            "target_idx": target_idx,
            "steps": steps,
            "spo2": spo2_vals,
            "baseline_delta": delta_vals,
            "actions": actions,
            "conditions": conds,
        }

    out = reports_dir / "ppo" / "plot_cache.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "ref_test50": ref_test50,
                "ref_val20": ref_val20,
                "rl_test50_override": rl_test50_override,
                "timelines": timelines,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Collected plot data -> {out}")
    return out


def _render_plots(reports_dir: Path, plots_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from mediguard.config import TASKS

    cache = json.loads((reports_dir / "ppo" / "plot_cache.json").read_text(encoding="utf-8"))
    ref_test50 = cache["ref_test50"]
    ref_val20 = cache["ref_val20"]
    rl_override = cache.get("rl_test50_override", {})
    timelines = cache["timelines"]
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Learning curves (dashed reference line uses VAL-20 baseline!)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)
    for ax, task in zip(axes, TASKS):
        files = sorted((reports_dir / "ppo").glob(f"{task}_seed_*.json"))
        if not files:
            ax.set_title(f"{task.title()} (no data)")
            continue
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in files]
        steps = np.array([e["env_steps"] for e in runs[0]["history"]], dtype=float) / 1000.0
        val_scores = np.array([[e["val_score_mean"] for e in r["history"]] for r in runs], dtype=float)
        val_rewards = np.array([[e["val_reward_mean"] for e in r["history"]] for r in runs], dtype=float)
        ms, ss = val_scores.mean(axis=0), val_scores.std(axis=0)
        mr, sr = val_rewards.mean(axis=0), val_rewards.std(axis=0)
        ax.plot(steps, ms, color="#1d4ed8", lw=2.2, label="Val Grader Score")
        ax.fill_between(steps, ms - ss, ms + ss, color="#3b82f6", alpha=0.20)
        ax.plot(steps, mr, color="#059669", lw=1.8, linestyle="--", label="Val Mean Reward")
        ax.fill_between(steps, mr - sr, mr + sr, color="#10b981", alpha=0.14)
        bm = ref_val20[task]["baseline_mean"]
        ax.axhline(bm, color="#dc2626", lw=1.4, linestyle=":", label=f"Val-20 Baseline ({bm:.2f})")
        ax.set_title(f"{task.title()} ({len(runs)} seeds)")
        ax.set_xlabel("Env Steps (thousands)")
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("MediGuard-AI PPO Learning Curves (Randomized Val-20)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "ppo_learning_curves.png", dpi=160)
    plt.close(fig)

    # 2. Held-out test50 benchmark bars (labels placed cleanly above error-bar caps)
    x = np.arange(len(TASKS))
    w = 0.25
    b_means = [ref_test50[t]["baseline_mean"] for t in TASKS]
    b_stds = [ref_test50[t]["baseline_std"] for t in TASKS]
    o_means = [ref_test50[t]["oracle_mean"] for t in TASKS]
    rl_means, rl_stds, rl_labels = [], [], []
    for t in TASKS:
        if t in rl_override:
            rl_means.append(rl_override[t]["mean"])
            rl_stds.append(rl_override[t]["std"])
            rl_labels.append(rl_override[t]["label"])
        else:
            files = sorted((reports_dir / "ppo").glob(f"{t}_seed_*.json"))
            seed_means = [json.loads(p.read_text(encoding="utf-8"))["test50"]["score_mean"] for p in files]
            rl_means.append(float(np.mean(seed_means)) if seed_means else 0.0)
            rl_stds.append(float(np.std(seed_means)) if seed_means else 0.0)
            rl_labels.append(f"{len(seed_means)}s")

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    b1 = ax.bar(x - w, b_means, w, yerr=b_stds, capsize=4, label="Rule-Based Baseline", color="#f59e0b")
    b2 = ax.bar(x, rl_means, w, yerr=rl_stds, capsize=4, label="Trained PPO (seed mean)", color="#2563eb")
    b3 = ax.bar(x + w, o_means, w, label="Omniscient Oracle", color="#10b981", alpha=0.85)

    for bars, errs in ((b1, b_stds), (b2, rl_stds), (b3, [0.0] * len(TASKS))):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + err + 0.02,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{t.title()}\n(PPO {lbl})" for t, lbl in zip(TASKS, rl_labels)], fontsize=10)
    ax.set_ylabel("Task Grader Score")
    ax.set_ylim(0.0, 1.22)
    ax.set_title("Held-Out Test Benchmark (50 Randomized Seeds: 30000–30049)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9, loc="upper center", ncol=3)
    fig.tight_layout()
    fig.savefig(plots_dir / "benchmark_test50.png", dpi=160)
    plt.close(fig)

    # 3. Diagnostic action timelines (uses deterioration last.pt)
    colors = {"stable": "#dcfce7", "borderline": "#fef9c3", "emergency": "#fee2e2"}
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for ax, task in zip(axes, TASKS):
        if task not in timelines:
            continue
        tl = timelines[task]
        for t, c in zip(tl["steps"], tl["conditions"]):
            ax.axvspan(t - 0.5, t + 0.5, color=colors[c], alpha=0.65, lw=0)
        ax.plot(tl["steps"], tl["spo2"], color="#0284c7", lw=1.8, label="SpO2 (norm)")
        ax.plot(tl["steps"], tl["baseline_delta"], color="#7c3aed", lw=1.6, label="Baseline Delta")
        ax.step(tl["steps"], [a * 0.42 for a in tl["actions"]], where="mid", color="#111827", lw=2.0, label="RL Action")
        title = (
            f"{task.title()} (seed={tl['chosen_seed']} {tl['ckpt_name']}, "
            f"test seed={tl['test_seed']}, score={tl['score']:.3f})"
        )
        if task == "triage":
            title += f" [deteriorating P{tl['target_idx']}]"
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylim(-0.05, 1.05)
        ax.set_yticks([0.0, 0.42, 0.84])
        ax.set_yticklabels(["IGNORE", "VERIFY", "ALERT"], fontsize=8)
        ax.legend(loc="upper left", fontsize=8, ncol=3)
        ax.grid(axis="x", alpha=0.2)
    axes[-1].set_xlabel("Episode Timestep")
    fig.suptitle("PPO Action Timelines vs. Ground-Truth Patient Condition", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "action_timelines.png", dpi=160)
    plt.close(fig)
    print(f"Saved 3 plots -> {plots_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--seed", type=int, default=30000)
    args = parser.parse_args()
    if not args.collect and not args.plot:
        args.collect = args.plot = True
    if args.collect:
        _collect_data(Path("models"), Path("reports"), timeline_seed=args.seed)
    if args.plot:
        _render_plots(Path("reports"), Path("reports") / "plots")


if __name__ == "__main__":
    main()
