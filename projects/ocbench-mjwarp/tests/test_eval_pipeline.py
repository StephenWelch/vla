from types import SimpleNamespace

import av
import numpy as np
import pytest
from ocbench_mjwarp.evaluation.eval_video import RolloutRecorder, record_environment
from ocbench_mjwarp.evaluation.rollout import resolve_backend


@pytest.mark.gpu
def test_failed_frame_consumer_drains_gpu_before_releasing_slots():
    import torch
    from ocbench_mjwarp.evaluation.eval_profile import EvaluationProfile
    from ocbench_mjwarp.evaluation.rollout_frames import RolloutFrames
    from ocbench_mjwarp.sim.environment import Simulation

    completed = torch.cuda.Event()

    class FailingRecorder:
        selected = True

        def append(self, images, active):
            torch.cuda._sleep(10_000_000)
            completed.record()
            raise RuntimeError("injected frame consumer failure")

    sim = Simulation([83002], audit=False, image_size=(240, 320))
    frames = RolloutFrames(sim, 1, None, "pyav", FailingRecorder(), EvaluationProfile())
    try:
        with pytest.raises(RuntimeError, match="injected frame consumer"):
            frames.capture([True], decision=True)
        assert completed.query()
        with pytest.raises(RuntimeError, match="injected frame consumer"):
            frames.close()
        assert not frames.slots
        assert frames.renderer.closed
        assert sim.render()["front"].shape == (1, 240, 320, 3)
    finally:
        sim.close()


def test_streaming_video_order_reset_and_bounded_queue(tmp_path):
    recorder = RolloutRecorder(tmp_path, 3)
    images = {k: np.zeros((2, 16, 16, 3), np.uint8) for k in ("front", "wrist")}
    try:
        recorder.reset(2)
        for t in range(2501):
            images["front"][:] = t % 200
            images["wrist"][:] = 230
            recorder.append(images, [True, t < 7])
        recorder.reset(1)
        recorder.append(images, [True])
    finally:
        recorder.close()
    recorder.close()
    assert recorder.peak_queue_frames <= 4
    assert recorder.counts == [2501, 7, 1]
    for path, count in zip(recorder.paths, recorder.counts, strict=True):
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            assert stream.average_rate == 50
            frames = list(container.decode(stream))
        assert len(frames) == count
        assert [float(f.pts * f.time_base) for f in frames] == pytest.approx(
            np.arange(count) / 50
        )
        rgb = frames[0].to_ndarray(format="rgb24")
        assert rgb.shape == (16, 32, 3)
        assert rgb[:, 16:].mean() == pytest.approx(230, abs=3)


def test_video_worker_error_is_propagated(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("injected disk failure")

    monkeypatch.setattr(av, "open", fail)
    recorder = RolloutRecorder(tmp_path, 1)
    recorder.reset(1)
    images = {k: np.zeros((1, 16, 16, 3), np.uint8) for k in ("front", "wrist")}
    recorder.append(images, [True])
    with pytest.raises(OSError, match="disk failure"):
        recorder.close()


def test_native_video_wrapper_includes_initial_and_terminal_frames(tmp_path):
    class Env:
        num_envs = 1
        done = np.zeros(1, bool)

        def reset(self, **kwargs):
            self.done[:] = False
            return {"pixels": images}, {}

        def step(self, action):
            self.done[:] = True
            return {"pixels": images}, np.ones(1), self.done.copy(), ~self.done, {}

    images = {k: np.zeros((1, 16, 16, 3), np.uint8) for k in ("front", "wrist")}
    env = Env()
    recorder = RolloutRecorder(tmp_path, 1)
    record_environment(env, recorder)
    try:
        env.reset()
        env.step(None)
        env.step(None)
    finally:
        recorder.close()
    assert recorder.counts == [2]


@pytest.mark.parametrize(
    "kind,ensemble,device,expected",
    [
        ("act", None, "cuda", "chunked"),
        ("act", None, "cpu", "lerobot"),
        ("act", 0.1, "cuda", "lerobot"),
        ("smolvla", None, "cuda", "lerobot"),
    ],
)
def test_backend_selection(kind, ensemble, device, expected):
    policy = SimpleNamespace(
        config=SimpleNamespace(type=kind, temporal_ensemble_coeff=ensemble),
        parameters=lambda: iter([SimpleNamespace(device=SimpleNamespace(type=device))]),
    )
    assert resolve_backend("auto", policy) == expected
    assert resolve_backend("lerobot", policy) == "lerobot"
    if expected == "chunked":
        assert resolve_backend("chunked", policy) == "chunked"
    else:
        with pytest.raises(ValueError, match="CUDA open-loop ACT"):
            resolve_backend("chunked", policy)
    with pytest.raises(ValueError, match="Unknown rollout backend"):
        resolve_backend("invalid", policy)


@pytest.mark.parametrize("execution_steps", [1, 2, 3])
@pytest.mark.parametrize("post_mode", ["callable", "pipeline", "hook"])
def test_chunk_loop_processes_once_per_decision_and_masks_finished_worlds(
    monkeypatch, execution_steps, post_mode
):
    from contextlib import nullcontext

    import torch
    from ocbench_mjwarp.evaluation import rollout_frames
    from ocbench_mjwarp.evaluation.rollout import chunked_evaluate

    calls, actions_seen, captures = [], [], []

    class Env:
        num_envs = 2
        config = SimpleNamespace(encoding=None, rendering=None)

        def reset(self, seed):
            self.sim = self
            self.tick = 0
            self.done = np.zeros(2, bool)
            self.native, self.valid = np.ones(2, bool), np.ones(2, bool)

        def state(self):
            return np.full((2, 18), self.tick, np.float32)

        def call(self, name):
            return ("stack", "stack")

        def advance(self, action):
            assert action.is_contiguous()
            actions_seen.append(action.numpy())
            self.tick += 1
            self.done |= self.tick >= np.array([2, 5])
            return self.done.astype(float), self.done, ~self.done

    class Frames:
        def __init__(self, *args):
            pass

        def reset(self):
            pass

        def capture(self, active, decision=False):
            captures.append(active.copy())
            return {k: np.zeros((2, 16, 16, 3), np.uint8) for k in ("front", "wrist")}

        def close(self):
            pass

    class Policy:
        config = SimpleNamespace(n_action_steps=execution_steps)
        training = True

        def eval(self):
            self.training = False

        def train(self, value):
            self.training = value

        def reset(self):
            pass

        def predict_action_chunk(self, observation):
            anchor = observation["observation.state"][0, 0]
            return (anchor + torch.arange(3)[None, :, None]).expand(2, -1, 7)

    def preprocess(observation):
        calls.append(observation["observation.state"][0, 0].item())
        return observation

    monkeypatch.setattr(rollout_frames, "RolloutFrames", Frames)
    config = SimpleNamespace(
        episodes=3, seed=100, render_batch_frames=1, observation_decoder="pyav"
    )
    profile = SimpleNamespace(stage=lambda name: nullcontext())
    policy = Policy()
    post_calls = []
    post = lambda action: action * 3
    if post_mode != "callable":
        from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
        from lerobot.processor import DataProcessorPipeline, UnnormalizerProcessorStep
        from lerobot.processor.converters import (
            policy_action_to_transition,
            transition_to_policy_action,
        )

        post = DataProcessorPipeline(
            steps=[
                UnnormalizerProcessorStep(
                    features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
                    norm_map={FeatureType.ACTION: NormalizationMode.MEAN_STD},
                    stats={
                        "action": {"mean": torch.zeros(7), "std": torch.full((7,), 3.0)}
                    },
                    eps=0,
                )
            ],
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        )
        if post_mode == "hook":
            post.before_step_hooks.append(lambda *args: post_calls.append(args))
    result = chunked_evaluate(
        config,
        Env(),
        policy,
        lambda x: x,
        lambda x: x,
        preprocess,
        post,
        None,
        profile,
    )
    assert calls == list(range(0, 5, execution_steps)) * 2
    if post_mode == "hook":
        assert len(post_calls) == 10  # Preserve per-step hook semantics.
    assert [a[0, 0] for a in actions_seen] == list(np.arange(5) * 3) * 2
    assert [row["sum_reward"] for row in result["per_episode"]] == [1, 1, 1]
    assert [row["seed"] for row in result["per_episode"]] == [100, 101, 102]
    assert captures[3].tolist() == [False, True]
    assert policy.training


@pytest.mark.gpu
def test_policy_observation_matches_for_cpu_and_gpu_pixels():
    import torch
    from ocbench_mjwarp.evaluation.rollout import policy_observation

    env = SimpleNamespace(
        state=lambda: np.zeros((1, 18), np.float32),
        call=lambda name: ("stack",),
    )
    pixels = np.arange(256, dtype=np.uint8).reshape(1, 16, 16, 1).repeat(3, axis=-1)
    images = {name: pixels for name in ("front", "wrist")}
    reference = policy_observation(env, images)
    candidate = policy_observation(
        env, {name: torch.from_numpy(pixels).cuda() for name in images}
    )
    for key, expected in reference.items():
        if torch.is_tensor(expected):
            torch.testing.assert_close(candidate[key].cpu(), expected, rtol=0, atol=0)
        else:
            assert candidate[key] == expected


@pytest.mark.gpu
def test_packed_state_is_exact_without_physics_or_rendering():
    import torch
    import warp as wp
    from ocbench_mjwarp.sim.device_env import DeviceEnvironment
    from ocbench_mjwarp.sim.environment import Simulation

    rng = np.random.default_rng(42)
    data = SimpleNamespace(
        **{
            name: wp.array(
                rng.uniform(-0.8, 0.8, shape).astype(np.float32), device="cuda"
            )
            for name, shape in {
                "qpos": (1024, 7),
                "qvel": (1024, 7),
                "site_xpos": (1024, 1, 3),
                "site_xmat": (1024, 1, 9),
            }.items()
        }
    )
    sim = SimpleNamespace(
        data=data,
        torch_stream=wp.stream_to_torch(wp.get_stream("cuda")),
        env=SimpleNamespace(
            _arm_qpos_ids=np.arange(6),
            _arm_dof_ids=np.arange(6),
            _pinch_site_id=0,
            _gripper_opening_joint_id=6,
        ),
    )
    env = SimpleNamespace(
        sim=sim,
        views={k: wp.to_torch(getattr(data, k)) for k in ("qpos", "qvel")},
    )
    wp.synchronize()
    with torch.inference_mode():
        np.testing.assert_array_equal(
            DeviceEnvironment.state(env), Simulation.state(sim)
        )


@pytest.mark.gpu
def test_device_steps_resets_and_history(monkeypatch):
    import torch
    from ocbench_mjwarp.collect import attempts as collect
    from ocbench_mjwarp.sim.device_env import DeviceEnvironment
    from ocbench_mjwarp.sim.lerobot_env import OCBenchEnvConfig

    # Independent physics trajectories are not reproducible, even between two
    # reference runs. Check bookkeeping against this run's physical states;
    # benchmark-eval separately reports independent trajectory differences.
    env = DeviceEnvironment(OCBenchEnvConfig(max_steps=55), 2)
    histories = []
    stable_stack = collect.stable_stack

    def capture_history(sim, episode):
        histories.append(episode["sim/qpos"].copy())
        return stable_stack(sim, episode)

    monkeypatch.setattr(collect, "stable_stack", capture_history)
    try:
        for _ in range(2):
            env.reset(seed=[83002, 83003])
            assert env.tick == 0
            assert not env.done.any()
            np.testing.assert_array_equal(env.steps, 0)
            np.testing.assert_array_equal(env.gpu_peak.cpu().numpy(), 0)
            env.done[0] = True
            frozen = env.sim.snapshot()
            states = [frozen["qpos"][1].copy()]
            count = len(histories)
            for tick in range(55):
                action = torch.full((2, 7), 0.01 * (tick % 3 - 1), device="cuda")
                reward, term, trunc = env.advance(action)
                states.append(env.sim.data.qpos.numpy()[1].copy())
                assert not term.any()
                np.testing.assert_array_equal(trunc, [False, tick == 54])
                np.testing.assert_array_equal(reward, 0)
                np.testing.assert_array_equal(env.steps, [0, tick + 1])
                for key, value in env.sim.snapshot().items():
                    np.testing.assert_array_equal(value[0], frozen[key][0])
                np.testing.assert_array_equal(env.state(), env.sim.state())
                # Assert the entire ordered ring after wrapping, not just its size.
                length = min(tick + 2, 51)
                indices = [(env.tick - length + 1 + i) % 51 for i in range(length)]
                np.testing.assert_array_equal(
                    env.history_gpu[indices, 1].cpu().numpy(), states[-length:]
                )
            assert len(histories) == count + 1
            np.testing.assert_array_equal(histories[-1], states[-51:])
            record = env.records[-1]
            assert record["seed"] == 83003
            assert record["steps"] == 55
            assert record["truncated"]
            stable = stable_stack(env.sim, {"sim/qpos": np.asarray(states[-51:])})
            assert record["stable_stack"] == stable["valid"]
            assert record["stable_stack_failures"] == stable["failures"]
    finally:
        env.close()


@pytest.mark.gpu
@pytest.mark.parametrize("batch", [1, 2, 4])
@pytest.mark.parametrize("compressed", [False, True], ids=["raw", "compressed"])
def test_temporal_frames_are_pixel_exact_for_identical_states(batch, compressed):
    import torch
    from ocbench.mjwarp.rendering import BatchRenderer
    from ocbench_mjwarp.evaluation.eval_profile import EvaluationProfile
    from ocbench_mjwarp.evaluation.rollout_frames import RolloutFrames
    from ocbench_mjwarp.export.video_codec import LiveVideoCodec, encoder_options
    from ocbench_mjwarp.sim.environment import Simulation

    sim = Simulation([83002], audit=False)
    sim.env._use_cuda_graph = (
        False  # This test restores states without stepping physics.
    )
    sim.renderer = BatchRenderer(sim.env, stream=sim.stream)
    reference = (
        LiveVideoCodec(1, sim.torch_stream, encoder_options()) if compressed else None
    )
    profile = EvaluationProfile()
    recorded = []
    recorder = SimpleNamespace(
        selected={0: 0}, append=lambda images, active: recorded.append(images)
    )
    frames = RolloutFrames(
        sim, batch, encoder_options() if compressed else None, "pyav", recorder, profile
    )
    states = sim.snapshot()
    try:
        for episode in range(2):
            if episode:
                if reference:
                    reference.close()
                    reference = LiveVideoCodec(1, sim.torch_stream, encoder_options())
                frames.reset()
            expected = []
            recorded.clear()
            for tick in range(10):
                current = {k: v.copy() for k, v in states.items()}
                current["qpos"][:, 0] += tick * 0.01
                sim.restore(current, forward=False)
                import mujoco_warp as mjw

                mjw.step(sim.model, sim.data)
                expected.append(
                    reference(sim.renderer.render(device=True))
                    if reference
                    else sim.renderer.render()
                )
                frames.capture([True], decision=tick in (0, 5, 9))
            assert len(recorded) == len(expected)
            for actual, saved in zip(recorded, expected, strict=True):
                for camera in ("front", "wrist"):
                    pixels = actual[camera]
                    if torch.is_tensor(pixels):
                        pixels = pixels.cpu().numpy()
                    np.testing.assert_array_equal(pixels, saved[camera])
    finally:
        frames.close()
        if reference:
            reference.close()
        profile.close()
        sim.close()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "absolute,per_timestep",
    [(False, False), (True, False), (False, True), (True, True)],
)
@pytest.mark.parametrize("image_size", [(480, 640), (240, 320)])
def test_real_act_chunk_execution_on_shared_decision_inputs(
    tmp_path, absolute, per_timestep, image_size
):
    import json

    import torch
    from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from ocbench_mjwarp.config import ABSOLUTE_ACTION, ACTION
    from ocbench_mjwarp.evaluation.evaluate import EvalConfig, evaluate_task
    from ocbench_mjwarp.sim.environment import Simulation
    from ocbench_mjwarp.sim.lerobot_env import OCBenchEnvConfig
    from vla_tools.preprocessing import (
        configure_chunk_normalization,
        resize_preprocessor,
    )

    torch.manual_seed(42)
    sim = Simulation([83002], audit=False)
    center = torch.tensor(sim.state()[0, :6])
    sim.close()
    cameras = ("observation.images.front", "observation.images.wrist")
    cfg = ACTConfig(
        device="cuda",
        chunk_size=25,
        n_action_steps=25,
        dim_model=32,
        n_heads=4,
        dim_feedforward=64,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_vae_encoder_layers=1,
        pretrained_backbone_weights=None,
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (18,)),
            **{k: PolicyFeature(FeatureType.VISUAL, (3, 32, 32)) for k in cameras},
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        normalization_mapping={
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.QUANTILES,
            "ACTION": NormalizationMode.QUANTILES,
        },
    )
    low, high = torch.full((7,), -0.01), torch.full((7,), 0.01)
    if absolute:
        low[:6], high[:6] = center - 0.01, center + 0.01
        low[6], high[6] = 0, 1
    if per_timestep:
        low = low[None].repeat(25, 1) + torch.linspace(0, 0.001, 25)[:, None]
        high = high[None].repeat(25, 1) + torch.linspace(0, 0.001, 25)[:, None]
    stats = {
        "action": {"q01": low, "q99": high},
        "observation.state": {
            "q01": torch.full((18,), -5),
            "q99": torch.full((18,), 5),
        },
        **{
            k: {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)}
            for k in cameras
        },
    }
    policy = ACTPolicy(cfg).cuda().eval()
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
    resize_preprocessor(pre, (32, 32))
    configure_chunk_normalization(policy, pre, post)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "video_materialization": "async-gpu-v1",
                "encoding": {"backend": "async", "gop": 2},
                "episodes": [],
            }
        )
    )
    env = OCBenchEnvConfig(
        action_profile=ABSOLUTE_ACTION if absolute else ACTION,
        max_steps=27,
        image_size=image_size,
    )
    traces, metrics, decision_inputs = [], [], []
    predict = policy.predict_action_chunk
    for trial, backend in enumerate(("lerobot", "lerobot", "chunked")):
        decision_index = 0

        def shared_predict(observation, trial=trial):
            nonlocal decision_index
            if trial == 0:
                decision_inputs.append(
                    {
                        key: value.clone() if torch.is_tensor(value) else value
                        for key, value in observation.items()
                    }
                )
            elif decision_index:
                # Test queue/chunk execution on the same decision input. Feeding
                # independent physics drift back into ACT tests simulator
                # repeatability instead, even with a loose action tolerance.
                observation = decision_inputs[decision_index]
            decision_index += 1
            return predict(observation)

        policy.predict_action_chunk = shared_predict
        trace = []
        config = EvalConfig(
            protocol="dataset",
            checkpoint=tmp_path,
            output=tmp_path / str(trial),
            dataset=tmp_path,
            episodes=1,
            batch_size=1,
            max_steps=27,
            videos=1,
            seed=83002,
            rollout_backend=backend,
            render_batch_frames=4 if backend == "chunked" else 1,
        )
        metrics.append(evaluate_task(config, env, policy, pre, post, 2, trace=trace))
        assert decision_index == 2
        traces.append(trace)
    policy.predict_action_chunk = predict
    assert all(len(trace) == 27 for trace in traces)
    reference, repeat, actual = [
        np.stack([r["action"] for r in trace]) for trace in traces
    ]
    # First chunks still use each backend's live reset observation. Subsequent
    # chunks use recorded inputs, with strict action checks at every offset.
    np.testing.assert_allclose(repeat, reference, atol=1e-7, rtol=0)
    np.testing.assert_allclose(actual, reference, atol=1e-7, rtol=0)
    for a, b in zip(traces[0], traces[2], strict=True):
        np.testing.assert_array_equal(a["done"], b["done"])
    for name in (
        "success",
        "steps",
        "task_success",
        "contact_valid",
        "physics_valid",
        "stable_stack",
    ):
        assert metrics[0]["per_episode"][0][name] == metrics[2]["per_episode"][0][name]
    for result in metrics:
        with av.open(result["video_paths"][0]) as video:
            assert video.streams.video[0].frames == 28
        assert result["performance"]["video_queue_peak"] <= 4
    assert metrics[2]["performance"]["stage_calls"]["inference"] == 2
    assert post.steps[-1].device == "cpu"  # Evaluation did not mutate saved processors.


@pytest.mark.gpu
@pytest.mark.parametrize("image_size", [(240, 320), (480, 640)], ids=["320", "640"])
def test_four_world_compressed_temporal_observations_match_reference(image_size):
    """Eight NVENC sessions, chunk boundaries, world order, and codec resets."""
    import torch
    import warp as wp
    from ocbench.mjwarp.rendering import RENDER_FIELDS, BatchRenderer
    from ocbench_mjwarp.evaluation.eval_profile import EvaluationProfile
    from ocbench_mjwarp.evaluation.rollout_frames import RolloutFrames
    from ocbench_mjwarp.export.video_codec import LiveVideoCodec, encoder_options
    from ocbench_mjwarp.sim.environment import Simulation

    sim = Simulation([83000, 83002, 83003, 83004], audit=False, image_size=image_size)
    sim.env._use_cuda_graph = False
    sim.renderer = BatchRenderer(sim.env, stream=sim.stream)
    profile = EvaluationProfile()
    snapshots, expected = [], []
    codec, frames = None, None
    recorded = []
    recorder = SimpleNamespace(
        selected={0: 0},
        append=lambda images, active: (
            recorded.append(images) if recorder.selected else None
        ),
    )
    try:
        # Reference and candidate codecs run serially: four worlds already use
        # all eight encoder sessions. Preserve exact transforms, not just qpos.
        codec = LiveVideoCodec(
            4, sim.torch_stream, encoder_options(), image_size=sim.image_size
        )
        for tick in range(28):
            sim.env.step_joint_actions_gpu(
                wp.array(
                    np.full((4, 7), 0.01 * (tick % 3 - 1), np.float32),
                    device=sim.warp_device,
                ),
                wp.zeros(4, dtype=wp.int32, device=sim.warp_device),
            )
            snapshots.append(
                {k: getattr(sim.data, k).numpy().copy() for k in RENDER_FIELDS}
            )
            expected.append(codec(sim.renderer.render(device=True)))
        codec.close()
        codec = None
        frames = RolloutFrames(sim, 4, encoder_options(), "pyav", recorder, profile)
        for episode in range(3):
            # After recorded batches, the same worker must also return current
            # decision images when intermediate RGB conversion is disabled.
            if episode == 2:
                recorder.selected = {}
            if episode:
                frames.reset()
            recorded.clear()
            for tick, state in enumerate(snapshots):
                for key, value in state.items():
                    target = getattr(sim.data, key)
                    wp.copy(
                        target,
                        wp.array(value, dtype=target.dtype, device=sim.warp_device),
                    )
                images = frames.capture(np.ones(4, bool), decision=tick in (0, 25, 27))
                assert (images is not None) == (tick in (0, 25, 27))
                if images is not None:
                    for camera in ("front", "wrist"):
                        np.testing.assert_array_equal(
                            images[camera], expected[tick][camera]
                        )
            if episode == 2:
                assert recorded == []
                assert not frames.pending
                assert not frames.codec.pending
                continue
            assert len(recorded) == len(expected)
            for actual, reference in zip(recorded, expected, strict=True):
                for camera in ("front", "wrist"):
                    np.testing.assert_array_equal(actual[camera], reference[camera])
        torch.cuda.synchronize()
    finally:
        if frames:
            frames.close()
        if codec:
            codec.close()
        profile.close()
        sim.close()


@pytest.mark.gpu
def test_device_contact_thresholds_match_reference(monkeypatch):
    """Float32 contact depths must use the reference's float64 audit limits."""
    import torch
    import warp as wp
    from ocbench_mjwarp.sim.device_env import DeviceEnvironment
    from ocbench_mjwarp.sim.lerobot_env import OCBenchEnvConfig, OCBenchVectorEnv

    limits = np.array([0.001, 0.003], dtype=np.float32)
    depths = np.array(
        [
            [0, 0],
            [np.nextafter(limits[0], np.float32(0)), 0],
            [limits[0], 0],
            [0, np.nextafter(limits[1], np.float32(0))],
            [0, limits[1]],
            [np.nan, 0],
            [0, np.inf],
        ],
        dtype=np.float32,
    )
    expected = (depths.astype(np.float64) <= [0.001, 0.003]).all(1)
    action = np.zeros((len(depths), 7), np.float32)
    config = OCBenchEnvConfig(max_steps=5)
    outcomes = []
    for cls in (OCBenchVectorEnv, DeviceEnvironment):
        env = cls(config, len(depths))
        env.defer_observations = True
        monkeypatch.setattr(env, "observation", lambda: None)
        try:
            env.reset(seed=list(range(83000, 83000 + len(depths))))

            env.sim.env.set_joint_action_control_gpu(
                wp.array(action, dtype=float, device=env.sim.warp_device)
            )

            def fixed_contacts(action, done, *, arm_mode, gripper_mode, env=env):
                assert arm_mode == gripper_mode == "delta"
                wp.copy(env.sim.depth, wp.array(depths, device=env.sim.warp_device))
                env.sim.env._gpu_healthy.fill_(1)
                env.sim.env._gpu_success.zero_()
                env.sim.data.overflow.zero_()

            monkeypatch.setattr(env.sim.env, "step_joint_actions_gpu", fixed_contacts)
            if cls is DeviceEnvironment:
                env.advance(torch.from_numpy(action).cuda())
            else:
                env.step(action)
            outcomes.append(env.valid.copy())
            np.testing.assert_array_equal(env.valid, expected, err_msg=cls.__name__)
        finally:
            env.close()
    np.testing.assert_array_equal(*outcomes)
