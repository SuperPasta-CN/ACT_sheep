"""Read archival Parquet rows and ACT forecasts. No robot or camera access.
Run after evaluate_final.py, inside the original project tree.
Outputs contain aggregated errors and gripper positions, no images or user paths.
"""
from pathlib import Path
import csv
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "datasets"


def frames(folder):
    d = pq.read_table(folder / "data").to_pandas().sort_values(["episode_index", "frame_index"])
    assert len(d) == json.loads((folder / "meta/info.json").read_text(encoding="utf-8"))["total_frames"]
    return d


def build_windows():
    latest = pd.read_csv(HERE / "final_windows.csv")
    matched = pd.read_csv(HERE / "checkpoint_comparison.csv")
    subset = matched[matched.step == 50000]
    keys = ["dataset", "episode", "frame"]
    assert len(subset) == 42 and len(matched) == 126
    assert (latest.step == 50000).all()
    assert not latest.duplicated(keys).any() and not matched.duplicated(keys+["step"]).any()
    assert all(set(t.step)=={15000,35000,50000} for _,t in matched.groupby(keys))
    full = latest.set_index(keys)
    sub = subset.set_index(keys)
    for h in [10, 100]:
        for field in ["joint_mae_deg", "gripper_mae"]:
            col = f"{field}_{h}"
            assert np.allclose(full.loc[sub.index, col], sub[col], atol=1e-3)
    static = []
    demo = []
    for dataset in ("sheep_v1", "sheep_test", "sheep_test1"):
        d = frames(DATA / dataset)
        for ep, r in d.groupby("episode_index"):
            assert np.array_equal(r.frame_index.values, np.arange(len(r)))
            state, action = np.stack(r["observation.state"]), np.stack(r.action)
            demo.append(dict(dataset=dataset, episode=ep, frames=len(r),
                             wrist_flex_deg_at_frame_15=state[15,3]))
            for start in range(0, min(500,len(r))-99, 100):
                item = dict(dataset=dataset, episode=ep, frame=start)
                err = np.abs(action[start:start+100] - state[start])
                for h in (10,100):
                    item[f"hold_arm_{h}"] = err[:h,:5].mean()
                    item[f"hold_grip_{h}"] = err[:h,5].mean()
                static.append(item)
    pd.DataFrame(demo).to_csv(HERE/"demonstrations.csv",index=False)
    static = pd.DataFrame(static)
    assert set(static.set_index(keys).index)==set(full.index)
    scores = pd.concat([matched[matched.step!=50000],latest]).merge(static,on=keys,validate='many_to_one')
    scores = scores.drop(columns=["inference_s","norm_mae_10","norm_mae_100"])
    scores.sort_values(keys+["step"]).to_csv(HERE/"window_scores.csv",index=False,float_format="%.7f")


def build_rollouts():
    curves = {}
    for i in range(6):
        f = DATA / ("rollout" + (str(i) if i else ""))
        r = frames(f)
        x = np.stack(r["observation.state"])[:,5]
        assert np.array_equal(r.frame_index.values,np.arange(len(x)))
        curves[f"r{i}"] = pd.Series(x)
    df = pd.DataFrame(curves)
    df.index.name = "frame"
    df.to_csv(HERE/"grippers.csv",float_format="%.6f")


if __name__=="__main__":
    build_windows()
    build_rollouts()
