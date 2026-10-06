"""Matched direct/distributional finite-budget time-to-success experiments."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from vla_tools.tracking import Tracker, WandbConfig, write_json

from vla_libero.sarm_rollout_data import split_rollouts
from vla_libero.sarm_tts import TTSModel, batch_for, targets


@torch.no_grad()
def evaluate(model, episodes, mean, std):
    model.eval()
    rows = []
    for index, ep in enumerate(episodes):
        for start in range(0, len(ep["progress"]), 64):
            selected = [
                (index, f) for f in range(start, min(start + 64, len(ep["progress"])))
            ]
            batch = batch_for(episodes, selected, mean, std, model.config)
            labels, truth, _ = targets(episodes, selected, model.config.device)
            pred, logits = model(batch)
            probabilities = logits.softmax(-1) if model.distributional else None
            for i, (_, frame) in enumerate(selected):
                row = {
                    "episode_id": ep["row"]["id"],
                    "frame": frame,
                    "seconds": frame / 20,
                    "duration": ep["row"]["steps"] / 20,
                    "success": ep["row"]["success"],
                    "condition": ep["row"]["condition"],
                    "target": float(truth[i]),
                    "prediction": float(pred[i]),
                }
                if probabilities is not None:
                    row["success_probability"] = float(1 - probabilities[i, -1])
                    row["nll"] = float(-torch.log_softmax(logits[i], -1)[labels[i]])
                rows.append(row)
    per_episode = []
    for ep in episodes:
        subset = [r for r in rows if r["episode_id"] == ep["row"]["id"]]
        error = np.array([r["prediction"] - r["target"] for r in subset])
        per_episode.append(
            {
                "id": ep["row"]["id"],
                "success": ep["row"]["success"],
                "duration": ep["row"]["steps"] / 20,
                "mae": float(abs(error).mean()),
                "mse": float((error**2).mean()),
            }
        )
    metrics = {
        "episode_mse": float(np.mean([r["mse"] for r in per_episode])),
        "episode_mae": float(np.mean([r["mae"] for r in per_episode])),
        "per_episode": per_episode,
    }
    for name, subset in {
        "success": [r for r in per_episode if r["success"]],
        "timeout": [r for r in per_episode if not r["success"]],
        "short": [r for r in per_episode if r["duration"] <= 7.5],
        "medium": [r for r in per_episode if 7.5 < r["duration"] <= 12],
        "long": [r for r in per_episode if r["duration"] > 12],
    }.items():
        if subset:
            metrics[name] = {
                "episodes": len(subset),
                "mae": float(np.mean([r["mae"] for r in subset])),
            }
    metrics["zero_baseline_mse"] = float(
        np.mean(
            [
                np.mean(
                    [
                        r["target"] ** 2
                        for r in rows
                        if r["episode_id"] == ep["row"]["id"]
                    ]
                )
                for ep in episodes
            ]
        )
    )
    return metrics, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["direct", "distributional"], required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--eval-freq", type=int, default=500)
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    from lerobot.rewards.sarm.configuration_sarm import SARMConfig
    from lerobot.rewards.sarm.modeling_sarm import SARMRewardModel
    from lerobot.utils.random_utils import set_seed

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    source = json.loads(args.source.read_text())
    expected = {r["id"]: r for r in source["episodes"]}
    episodes = []
    for path in sorted(Path(source["config"]["cache"]).glob("*.pt")):
        ep = torch.load(path, weights_only=True)
        if (
            ep["row"]["id"] in expected
            and ep["identity"]["file_sha256"]
            == expected[ep["row"]["id"]]["path_sha256"]
        ):
            episodes.append(ep)
    if len(episodes) != len(expected) or len({e["row"]["id"] for e in episodes}) != len(
        expected
    ):
        raise ValueError("Missing or duplicate verified feature caches")
    episodes.sort(key=lambda e: e["row"]["id"])
    splits = split_rollouts(episodes)
    for name, values in splits.items():
        if {e["row"]["id"] for e in values} != set(source["split"][name]):
            raise ValueError("Comparison split changed")
    states = torch.cat([ep["state"] for ep in splits["train"]])
    mean, std = states.mean(0), states.std(0, unbiased=False).clamp_min(1e-6)
    stats = {"observation.state": {"mean": mean, "std": std}}
    cfg = SARMConfig(
        device="cuda",
        annotation_mode="single_stage",
        frame_gap=10,
        max_rewind_steps=0,
        rewind_probability=0,
        language_perturbation_probability=0,
        push_to_hub=False,
    )
    set_seed(1000)
    model = TTSModel(
        SARMRewardModel(cfg, dataset_stats=stats), args.mode == "distributional"
    )
    # Reset dropout RNG after differently sized heads consume initialization draws.
    set_seed(1000)
    rng = np.random.default_rng(1000)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=5e-5, weight_decay=0.001)
    warmup = min(500, max(1, args.steps // 10))

    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        return (
            0.1
            + 0.9
            * (
                1
                + math.cos(
                    math.pi * min(1, (step - warmup) / max(1, args.steps - warmup))
                )
            )
            / 2
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    args.output.mkdir(parents=True)
    record = {
        "status": "running",
        "config": vars(args),
        "split": source["split"],
        "target": "exp(-remaining_seconds/5) if success before 300-action deadline, else zero",
        "sampling": "uniform episode, then uniform frame; natural outcome prevalence",
        "selection": "validation episode-macro score MSE",
        "seed": 1000,
        "test_note": "Previously reviewed fixed held-out resets; not a fresh test set",
    }
    write_json(args.output / "experiment.json", record)
    tracker = Tracker(
        args.output,
        WandbConfig(
            enable=args.wandb,
            project="vla-libero",
            entity="rlgoats",
            name=args.output.name,
            group="sarm-tts-comparison",
        ),
        "train",
        metadata=record,
    )
    best, history, failed = math.inf, [], True
    try:
        for step in range(args.steps + 1):
            if step:
                model.train()
                selected = []
                for _ in range(16):
                    index = int(rng.integers(len(splits["train"])))
                    selected.append(
                        (
                            index,
                            int(rng.integers(len(splits["train"][index]["progress"]))),
                        )
                    )
                batch = batch_for(splits["train"], selected, mean, std, cfg)
                labels, truth, _ = targets(splits["train"], selected, "cuda")
                pred, logits = model(batch)
                loss = (
                    torch.nn.functional.cross_entropy(logits, labels)
                    if model.distributional
                    else torch.nn.functional.mse_loss(pred, truth)
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                if step % 50 == 0:
                    tracker.log({"train": {"loss": float(loss.detach())}}, update=step)
            if step % args.eval_freq == 0 or step == args.steps:
                metrics, _ = evaluate(model, splits["val"], mean, std)
                history.append({"step": step, "validation": metrics})
                write_json(args.output / "history.json", history)
                tracker.log({"val": metrics}, update=step)
                print(
                    json.dumps(
                        {
                            "mode": args.mode,
                            "step": step,
                            "val_mse": metrics["episode_mse"],
                            "val_mae": metrics["episode_mae"],
                        }
                    ),
                    flush=True,
                )
                if step and metrics["episode_mse"] < best:
                    best = metrics["episode_mse"]
                    record["best_step"] = step
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "mean": mean,
                            "std": std,
                            "mode": args.mode,
                        },
                        args.output / "best.pt",
                    )
        model.load_state_dict(
            torch.load(args.output / "best.pt", weights_only=True)["model"]
        )
        for name in ("val", "test"):
            metrics, rows = evaluate(model, splits[name], mean, std)
            record[name] = metrics
            write_json(args.output / name / "predictions.json", rows)
            write_json(args.output / name / "metrics.json", metrics)
            tracker.log({name: metrics}, update=args.steps)
        failed = False
    finally:
        record["status"] = "failed_or_interrupted" if failed else "complete"
        write_json(args.output / "experiment.json", record)
        tracker.finish(failed)


if __name__ == "__main__":
    main()
