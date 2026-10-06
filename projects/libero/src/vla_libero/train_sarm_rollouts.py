"""Train native single-stage SARM on physical targets from collected rollouts."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from pathlib import Path

import torch
from vla_tools.config import parse_args
from vla_tools.tracking import Tracker, WandbConfig, write_json

from vla_libero.inspect_rollouts import validate_manifest
from vla_libero.sarm_rollout_data import (
    BalancedEpisodes,
    cache_rollout,
    make_batch,
    split_rollouts,
)
from vla_libero.sarm_rollout_eval import evaluate, predict_single_stage


@dataclass
class Config:
    datasets: list[Path] = field(default_factory=list)
    output: Path = Path("outputs/libero-drawer-sarm-physical")
    cache: Path = Path("outputs/libero/sarm-rollout-features")
    steps: int = 5000
    batch_size: int = 16
    eval_batch_size: int = 64
    eval_freq: int = 500
    frame_gap: int = 10
    validation_resets: int = 4
    failure_fraction: float = 0.5
    stratified_fraction: float = 0.5
    learning_rate: float = 5e-5
    seed: int = 1000
    device: str = "cuda"
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(project="vla-libero")
    )


def main():
    config = parse_args(Config)
    if (
        not config.datasets
        or min(config.steps, config.batch_size, config.eval_freq, config.frame_gap) <= 0
    ):
        raise ValueError("Provide datasets and positive training budgets")
    if config.output.exists():
        raise FileExistsError(f"Use a fresh run directory: {config.output}")
    if version("lerobot") != "0.6.1":
        raise RuntimeError("This workflow requires LeRobot 0.6.1")
    from lerobot.rewards.sarm.configuration_sarm import SARMConfig
    from lerobot.rewards.sarm.modeling_sarm import SARMRewardModel
    from lerobot.rewards.sarm.processor_sarm import SARMEncodingProcessorStep
    from lerobot.utils.random_utils import set_seed

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    model_config = SARMConfig(
        device=config.device,
        annotation_mode="single_stage",
        image_key="observation.images.image",
        frame_gap=config.frame_gap,
        max_rewind_steps=0,
        rewind_probability=0,
        language_perturbation_probability=0,
        push_to_hub=False,
    )
    encoder = SARMEncodingProcessorStep(model_config).eval()
    episodes, sources = [], []
    checkpoint_hashes = set()
    for directory in config.datasets:
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if manifest["status"] != "complete":
            raise ValueError(f"Collection incomplete: {directory}")
        validate_manifest(manifest)
        checkpoint_hashes.add(manifest["checkpoint_sha256"])
        sources.append(
            {
                "path": str(directory),
                "manifest_sha256": hashlib.sha256(
                    manifest_path.read_bytes()
                ).hexdigest(),
            }
        )
        for row in manifest["episodes"]:
            episodes.append(
                cache_rollout(directory / f"{row['id']}.h5", row, config.cache, encoder)
            )
    if len(checkpoint_hashes) != 1:
        raise ValueError("This experiment expects a single source ACT policy")
    del encoder
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision("high")
    splits = split_rollouts(episodes, config.validation_resets)
    sampler = BalancedEpisodes(
        splits["train"],
        config.failure_fraction,
        config.stratified_fraction,
        config.seed,
    )
    states = torch.cat([episode["state"] for episode in splits["train"]])
    mean, std = states.mean(0), states.std(0, unbiased=False).clamp_min(1e-6)
    training_mean = float(
        torch.cat([episode["progress"] for episode in splits["train"]]).mean()
    )
    config.output.mkdir(parents=True)
    stats = {"observation.state": {"mean": mean, "std": std}}
    torch.save(stats, config.output / "training_stats.pt")
    record = {
        "status": "running",
        "config": asdict(config),
        "sources": sources,
        "split": {
            name: [ep["row"]["id"] for ep in values] for name, values in splits.items()
        },
        "protocol": {
            "target": "physical drawer opening",
            "context": "causal; current plus eight past frames",
            "loss": "MSE on current frame only; exact physical [0,1] labels",
            "checkpoint_selection": "validation balanced-outcome episode MAE",
            "training_mean": training_mean,
            "normalization": "training frames only",
        },
        "episodes": [
            {"path_sha256": ep["identity"]["file_sha256"], **ep["row"]}
            for ep in episodes
        ],
        "versions": {
            name: version(name) for name in ("lerobot", "torch", "transformers")
        },
    }
    write_json(config.output / "experiment.json", record)
    tracker = Tracker(
        config.output,
        config.wandb,
        "train",
        metadata={"config": asdict(config), "split": record["split"]},
    )
    set_seed(config.seed)
    model = SARMRewardModel(model_config, dataset_stats=stats)
    # With one stage, its softmax is identically one and its CE gradient is zero.
    model.stage_model.requires_grad_(False)
    record["parameters"] = {
        "total": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    optimizer = torch.optim.AdamW(
        model.subtask_model.parameters(),
        lr=config.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=1e-3,
    )
    warmup = min(500, max(1, config.steps // 10))

    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        phase = (step - warmup) / max(1, config.steps - warmup)
        return 0.1 + 0.9 * (1 + math.cos(math.pi * min(phase, 1))) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    history, best = [], math.inf
    failed = True
    try:
        for step in range(config.steps + 1):
            if step:
                model.train()
                batch = make_batch(
                    splits["train"],
                    sampler.sample(config.batch_size),
                    mean,
                    std,
                    model_config,
                )
                prediction = predict_single_stage(model, batch)
                loss = torch.nn.functional.mse_loss(prediction, batch["target"])
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.subtask_model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                scheduler.step()
                if step % 50 == 0:
                    tracker.log(
                        {
                            "train": {
                                "loss": float(loss.detach()),
                                "learning_rate": scheduler.get_last_lr()[0],
                            }
                        },
                        update=step,
                    )
            if step % config.eval_freq == 0 or step == config.steps:
                metrics, _ = evaluate(
                    model,
                    splits["val"],
                    mean,
                    std,
                    config.eval_batch_size,
                    training_mean,
                )
                history.append({"step": step, "validation": metrics})
                write_json(config.output / "history.json", history)
                tracker.log({"val": metrics}, update=step)
                print(
                    json.dumps(
                        {
                            "step": step,
                            "val_mae": metrics["mae"],
                            "balanced_episode_mae": metrics[
                                "balanced_outcome_episode_mae"
                            ],
                            "partial_mae": metrics["groups"]
                            .get("partial", {})
                            .get("mae"),
                        }
                    ),
                    flush=True,
                )
                if step and metrics["balanced_outcome_episode_mae"] < best:
                    best = metrics["balanced_outcome_episode_mae"]
                    record["best_step"] = step
                    model.save_pretrained(
                        config.output / "checkpoints/best/pretrained_model"
                    )
        model.save_pretrained(config.output / "checkpoints/last/pretrained_model")
        torch.save(
            {
                "step": config.steps,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            config.output / "training_state.pt",
        )
        del optimizer, scheduler, model
        torch.cuda.empty_cache()
        # Test is first scored only after checkpoint selection has finished.
        model = SARMRewardModel.from_pretrained(
            config.output / "checkpoints/best/pretrained_model", dataset_stats=stats
        ).eval()
        probe = make_batch(
            splits["val"],
            [(0, len(splits["val"][0]["progress"]) - 1)],
            mean,
            std,
            model.config,
        )
        with torch.no_grad():
            canonical = model.calculate_rewards(
                probe["text_features"],
                probe["video_features"],
                probe["state_features"],
                lengths=probe["lengths"],
                frame_index=model.config.num_frames - 1,
            )
            torch.testing.assert_close(
                torch.as_tensor(canonical).reshape(-1),
                predict_single_stage(model, probe).cpu(),
                rtol=1e-5,
                atol=1e-6,
            )
        for split in ("val", "test"):
            metrics, predictions = evaluate(
                model, splits[split], mean, std, config.eval_batch_size, training_mean
            )
            write_json(config.output / split / "metrics.json", metrics)
            write_json(config.output / split / "predictions.json", predictions)
            record[split] = metrics
            tracker.log(
                {split: metrics},
                update=config.steps,
                reports=[config.output / split / "metrics.json"],
                tables={f"{split}/episodes": metrics["per_episode"]},
            )
        failed = False
    finally:
        record["status"] = "failed_or_interrupted" if failed else "complete"
        write_json(config.output / "experiment.json", record)
        tracker.finish(failed)


if __name__ == "__main__":
    main()
