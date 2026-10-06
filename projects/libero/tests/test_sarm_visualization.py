import numpy as np
import pytest
from vla_libero.sarm_length_analysis import episode_metrics
from vla_libero.visualize_sarm import render_frame, validate_rows


def test_video_alignment_rejects_missing_duplicate_or_foreign_frames():
    rows = [
        {
            "episode_index": 772,
            "frame_index": i,
            "prediction": 0.1 * i,
            "target": 0.2 * i,
        }
        for i in range(3)
    ]
    assert validate_rows(list(reversed(rows)), {772: 3})[772] == rows
    for bad in (rows[:-1], rows + [rows[0]], rows + [dict(rows[0], episode_index=0)]):
        with pytest.raises(ValueError):
            validate_rows(bad, {772: 3})


def test_length_metrics_use_episode_duration_and_signed_errors():
    rows = [
        {"episode_index": 1, "frame_index": i, "prediction": p, "target": t}
        for i, (p, t) in enumerate([(0.1, 0), (0.8, 1)])
    ]
    row = episode_metrics(rows, fps=10)[0]
    assert row["duration_s"] == 0.2
    assert row["mae"] == pytest.approx(0.15)
    assert row["bias"] == pytest.approx(-0.05)
    assert row["rmse"] == pytest.approx(np.sqrt(0.025))


def test_dashboard_is_rgb_video_sized_at_both_endpoints():
    rows = [{"prediction": 0.0, "target": 0.0}, {"prediction": 0.9, "target": 0.999}]
    for frame in (0, 1):
        rgb = render_frame(
            np.zeros((256, 256, 3), dtype=np.uint8), rows, frame, 10, 772
        )
        assert rgb.shape == (720, 1280, 3)
        assert rgb.dtype == np.uint8
