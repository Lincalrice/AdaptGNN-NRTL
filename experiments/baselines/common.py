"""Read observations in the order recorded in a fixed fold."""
import json
from pathlib import Path

import pandas as pd

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "baselines"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_partition(data, split, partition):
    assignment = pd.read_parquet(split, filters=[("split", "=", partition)])
    ids = assignment.sort_values("position", kind="stable").sample_id
    frame = pd.read_parquet(data, filters=[("sample_id", "in", ids.tolist())])
    frame = frame.set_index("sample_id", drop=False).loc[ids].reset_index(drop=True)
    if "observation_type" in frame:
        frame = frame.loc[frame.observation_type.eq("idac")]
    return frame.reset_index(drop=True)


def prediction_frame(frame, values):
    result = frame[["sample_id", "system_key", "temperature_K", "observation_type", "ln_gamma"]].copy()
    result = result.rename(columns={"ln_gamma": "target_ln_gamma"})
    result["pred_ln_gamma"] = values
    return result
