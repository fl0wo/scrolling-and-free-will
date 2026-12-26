"""Shared helpers: intervals that resample people (not rows), and one place where results are saved."""
import json
import pathlib

import numpy as np


def ratio(num, den, seed, reps=2000):
    """Pooled ratio sum(num)/sum(den) with a 95% interval. num and den hold one value per person; people are resampled."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    pick = np.random.default_rng(seed).integers(0, len(num), (reps, len(num)))
    lo, hi = np.percentile(num[pick].sum(1) / den[pick].sum(1), [2.5, 97.5])
    return {"est": num.sum() / den.sum(), "lo": lo, "hi": hi, "people": len(num)}


def save(out, name, results):
    """Write results as JSON. numpy numbers become plain numbers."""
    path = pathlib.Path(out) / f"{name}.json"
    path.write_text(json.dumps(results, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x)))
    print(f"wrote {path}")


def check(label, got, published, tolerance):
    """Stop if we cannot reproduce a figure the data's own authors published."""
    ok = abs(got - published) <= tolerance
    print(f"{'ok ' if ok else 'NO '} {label}: ours {got:.4g}, published {published:.4g}")
    if not ok:
        raise SystemExit(f"could not reproduce: {label}")
