"""Frame-weighted progress metrics; labels are time proxies, not success labels."""


def summarize_predictions(rows):
    import numpy as np

    if not rows:
        raise ValueError("No held-out predictions")
    pred = np.array([r["prediction"] for r in rows])
    target = np.array([r["target"] for r in rows])
    if not np.isfinite(pred).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite validation predictions or targets")
    return {
        "frames": len(rows),
        "episodes": len({r["episode_index"] for r in rows}),
        "mae": float(np.abs(pred - target).mean()),
        "mse": float(np.square(pred - target).mean()),
        "constant_half_mse": float(np.square(0.5 - target).mean()),
    }
