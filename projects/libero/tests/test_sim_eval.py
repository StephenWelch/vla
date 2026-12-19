"""The shared LIBERO eval: splits, LeRobot hooks, results and both entry points."""

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
from vla_libero import sim_eval
from vla_libero.sim_eval import HELDOUT_SPLITS, PRESETS


def episodes(preset):
    return sum(len(ids) for *_, ids in preset.groups) * preset.episodes


def test_heldout_splits_partition_libero_90():
    members = [i for ids in HELDOUT_SPLITS.values() for i in ids]
    assert sorted(members) == list(range(90))
    assert {k: len(v) for k, v in HELDOUT_SPLITS.items()} == {
        "seen_instruction_new_scene": 3,
        "unseen_seen_scene": 34,
        "unseen_new_scene": 53,
    }


def test_presets_fit_the_budget_and_cover_the_benchmark():
    assert episodes(PRESETS["probe"]) == 68
    assert episodes(PRESETS["checkpoint"]) == 129
    seen, held = set(), set()
    for name, preset in PRESETS.items():
        assert preset.worst_case_steps <= sim_eval.STEP_BUDGET, name
        if name.startswith("benchmark-"):
            for split, suite, ids in preset.groups:
                (seen if split == "seen" else held).update((suite, i) for i in ids)
    assert len(seen) == 40 and len(held) == 90
    assert all(
        i in HELDOUT_SPLITS[split]
        for split, suite, ids in PRESETS["checkpoint"].groups
        if suite == "libero_90"
        for i in ids
    )


def test_preset_names():
    assert sim_eval.preset_name("split:probe") == "probe"
    assert sim_eval.preset_name("libero_10,libero_90") is None
    assert sim_eval.first_suite("split:probe") == "libero_spatial"
    assert sim_eval.first_suite("libero_10, libero_90") == "libero_10"
    with pytest.raises(ValueError, match="Unknown eval preset"):
        sim_eval.preset_name("split:nope")


def test_leak_check_ignores_the_seen_instruction_split():
    language = {
        ("libero_90", 20): "turn on the stove",
        ("libero_90", 5): "Open  The drawer",
    }
    lookup = lambda suite, i: language.get((suite, i), f"task {i}")
    assert sim_eval.heldout_instruction_leaks(["turn on the stove"], lookup) == []
    assert sim_eval.heldout_instruction_leaks(["open the drawer"], lookup) == [
        "libero_90[5]"
    ]


@dataclass
class EnvConfig:
    task: str
    task_ids: list | None = None
    observation_height: int = 360
    observation_width: int = 360


def test_split_envs_are_stock_envs_per_group():
    calls = []

    def stock(cfg, n_envs, use_async_envs):
        calls.append((cfg.task, cfg.task_ids, n_envs, cfg.observation_height))
        return {cfg.task: {i: f"{cfg.task}:{i}" for i in cfg.task_ids or [0]}}

    envs = sim_eval.make_env(stock, EnvConfig("split:probe"), 22, True)
    assert list(envs)[:2] == ["seen/libero_spatial", "seen/libero_object"]
    assert envs["unseen_seen_scene/libero_90"] == {
        18: "libero_90:18",
        33: "libero_90:33",
    }
    assert calls[0] == ("libero_spatial", [0, 4, 8], 4, 256)  # capped at 4 episodes
    assert sim_eval.make_env(stock, EnvConfig("libero_10"), 1, False) == {
        "libero_10": {0: "libero_10:0"}
    }


torch = pytest.importorskip("torch")


class Policy:
    def __init__(self, pretrained=None):
        self.config = type(
            "C", (), {"device": "cpu", "text": True, "pretrained_path": pretrained}
        )()
        self.text_trace = None
        self.resets = 0

    def reset(self):
        self.resets += 1


def fake_info(successes):
    return {
        "per_task": [
            {
                "task_group": group,
                "task_id": task,
                "metrics": {
                    "per_episode": [
                        {"episode_ix": i, "seed": 1000 + i, "success": s}
                        for i, s in enumerate(results)
                    ],
                    "video_paths": [],
                },
            }
            for (group, task), results in successes.items()
        ],
        "overall": {"eval_s": 10.0, "eval_ep_s": 1.0},
    }


def stock_eval(successes):
    """Stands in for LeRobot's eval: draws from the RNG, decodes text, returns info."""
    calls = []

    def evaluate(*args, policy, **kwargs):
        calls.append({**kwargs, "draw": torch.rand(1).item()})
        sim_eval.run_one(
            lambda *a, policy, **k: policy.text_trace.append(
                {
                    "env": 0,
                    "step": 0,
                    "subtask": "pick",
                    "reasoning": "",
                    "tokens": 3,
                    "decode_s": 1.0,
                }
            ),
            "seen/libero_goal",
            4,
            None,
            policy=policy,
        )
        return fake_info(successes)

    return evaluate, calls


def test_training_and_cli_calls_match(tmp_path, monkeypatch):
    monkeypatch.setitem(sim_eval._state, "preset", "probe")
    monkeypatch.setitem(sim_eval._state, "tracker", None)
    run = tmp_path / "run"
    model = run / "checkpoints/020000/pretrained_model"
    results = {("seen/libero_goal", 4): [True, False]}
    evaluate, calls = stock_eval(results)

    torch.manual_seed(5)
    policy = Policy(model)
    training = sim_eval.eval_policy_all(
        evaluate,
        policy=policy,
        start_seed=1000,
        max_episodes_rendered=4,
        videos_dir=run / "eval/videos_step_020000",
    )
    after = torch.rand(1).item()
    torch.manual_seed(5)
    assert torch.rand(1).item() == after  # the eval left the training RNG alone

    torch.manual_seed(123)  # a different global RNG state
    cli_dir = run / "eval/probe/step_020000_cli"
    sim_eval.eval_policy_all(
        evaluate,
        policy=Policy(model),
        start_seed=1000,
        max_episodes_rendered=10,
        videos_dir=cli_dir / "videos",
    )
    first, second = (
        {k: v for k, v in call.items() if k != "videos_dir"} for call in calls
    )
    assert first == second  # same seed draw and video cap
    assert first["max_episodes_rendered"] == 2 and first["n_episodes"] == 4
    assert policy.resets == 1 and policy.text_trace is None
    assert training["vla"]["text"][0]["group"] == "seen/libero_goal"

    in_loop = run / "eval/probe/step_020000"
    for directory in (in_loop, cli_dir):
        summary = json.loads((directory / "summary.json").read_text())
        assert summary["step"] == 20000 and summary["logged"] is False
        assert summary["metrics"]["seen"]["libero_goal"]["n_success"] == 1
        assert summary["metrics"]["text"]["valid_rate"] == 1.0
        rows = (directory / "episodes.jsonl").read_text().splitlines()
        assert json.loads(rows[0]) == {
            "split": "seen",
            "suite": "libero_goal",
            "task_id": 4,
            "episode": 0,
            "seed": 1000,
            "success": True,
        }


def test_later_evals_pair_with_the_previous_one(tmp_path, monkeypatch):
    monkeypatch.setitem(sim_eval._state, "preset", "probe")
    monkeypatch.setitem(sim_eval._state, "tracker", None)
    run = tmp_path / "run"
    for step, results in ((1000, [False, False, True]), (2000, [True, True, True])):
        evaluate, _ = stock_eval({("seen/libero_goal", 4): results})
        sim_eval.eval_policy_all(
            evaluate,
            policy=Policy(),
            start_seed=0,
            max_episodes_rendered=0,
            videos_dir=run / f"eval/videos_step_{step:06d}",
        )
    summary = json.loads((run / "eval/probe/step_002000/summary.json").read_text())
    seen = summary["metrics"]["seen"]["all"]
    assert seen["delta_vs_prev"] == pytest.approx(200 / 3)
    assert seen["mcnemar_p"] == 0.5


def test_statistics():
    stats = sim_eval._stats([{"success": i < 6} for i in range(12)])
    assert stats["n_success"] == 6 and 20 < stats["ci95_low"] < 30
    assert sim_eval.mcnemar(0, 0) == 1.0
    assert sim_eval.mcnemar(5, 0) == pytest.approx(2 / 32)


def test_training_logs_through_its_tracker(tmp_path, monkeypatch):
    logged = []
    tracker = type("T", (), {"log": lambda self, *a, **k: logged.append((a, k))})()
    monkeypatch.setitem(sim_eval._state, "tracker", lambda: tracker)
    monkeypatch.setitem(sim_eval._state, "preset", "probe")
    evaluate, _ = stock_eval({("unseen_new_scene/libero_90", 0): [False]})
    sim_eval.eval_policy_all(
        evaluate,
        policy=Policy(),
        start_seed=0,
        max_episodes_rendered=0,
        videos_dir=tmp_path / "eval/videos_step_000500",
    )
    ((values,), kwargs) = logged[0]
    assert kwargs["update"] == 500
    assert values["eval/probe"]["unseen_new_scene"]["libero_90"]["n_episodes"] == 1
    assert kwargs["tables"]["eval/probe/text"][0]["subtask"] == "pick"
    summary = json.loads((tmp_path / "eval/probe/step_000500/summary.json").read_text())
    assert summary["logged"] is True


def test_cli_waits_for_a_run_without_shared_mode(tmp_path):
    run = tmp_path / "run"
    directory = run / "eval/checkpoint/step_000100"
    directory.mkdir(parents=True)
    (run / "tracking.json").write_text(
        json.dumps({"status": "running", "shared": False, "mode": "online"})
    )
    (directory / "summary.json").write_text(
        json.dumps(
            {
                "label": "checkpoint",
                "step": 100,
                "metrics": {},
                "videos": {},
                "logged": False,
            }
        )
    )
    for name in ("episodes.jsonl", "text.jsonl"):
        (directory / name).write_text("")
    assert sim_eval.log(run, directory) is False


def test_setup_wraps_both_lerobot_scripts():
    pytest.importorskip("lerobot")
    from lerobot.scripts import lerobot_eval, lerobot_train

    sim_eval.setup()
    sim_eval.setup()
    for module in (lerobot_eval, lerobot_train):
        assert module.eval_policy_all.func is sim_eval.eval_policy_all
        assert module.make_env.func is sim_eval.make_env
    assert lerobot_eval.run_one.func is sim_eval.run_one
    assert lerobot_train.eval_policy_all.args == lerobot_eval.eval_policy_all.args


def test_checkpoint_command_follows_the_saved_run(tmp_path):
    from vla_libero.eval_checkpoints import Config, checkpoints, command

    model = tmp_path / "run/checkpoints/005000/pretrained_model"
    model.mkdir(parents=True)
    (model / "train_config.json").write_text(
        json.dumps(
            {"seed": 7, "env": {"observation_height": 128, "observation_width": 128}}
        )
    )
    assert checkpoints(tmp_path / "run") == {5000: model}
    args = command(Config(text=False, envs=4), model, tmp_path / "out")
    assert Path(args[0]).name == "lerobot-eval"
    assert "--env.task=split:checkpoint" in args and "--seed=7" in args
    assert "--eval.n_episodes=3" in args and "--eval.batch_size=3" in args
    assert "--env.observation_height=128" in args and "--policy.eval_text=false" in args
    assert f"--policy.path={model}" in args


def test_other_policies_get_lerobots_eval(monkeypatch):
    monkeypatch.setitem(sim_eval._state, "preset", None)
    policy = Policy()
    policy.config.type = "act"
    seen = []
    info = sim_eval.eval_policy_all(
        lambda *a, policy, **k: seen.append(k) or {"overall": {}},
        policy=policy,
        max_episodes_rendered=10,
    )
    assert seen == [{"max_episodes_rendered": 10}] and "vla" not in info


def test_a_recording_failure_does_not_stop_the_eval(tmp_path, monkeypatch):
    monkeypatch.setitem(sim_eval._state, "preset", "probe")
    monkeypatch.setattr(sim_eval, "record", lambda *a: 1 / 0)
    evaluate, _ = stock_eval({("seen/libero_goal", 4): [True]})
    info = sim_eval.eval_policy_all(evaluate, policy=Policy(), start_seed=0)
    assert info["vla"]["preset"] == "probe"
