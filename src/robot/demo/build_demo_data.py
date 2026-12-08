"""Build demo/data.js for demo/index.html from the lab's own code and result files.

Run from src/robot:  python demo/build_demo_data.py
Needs results.json and results/ground_choice.json (python run_all.py all, then the ground choice).
"""
import base64
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROBOT = HERE.parent
sys.path.insert(0, str(ROBOT))
from perc3d import camera, data, lidar, metrics, predict, stereo  # noqa: E402
from run_all import IOU_THRESHOLD, MAX_RANGE, MIN_TRUTH_POINTS, SWEEP_EPS, SWEEP_THRESHOLDS  # noqa: E402

LIDAR_SEED = 5          # first held-out seed
CAMERA_SEED = 0
W, H = 320, 240
# colour stops for depth / error images (dark blue -> sky -> pale -> pink)
STOPS = np.array([[10, 37, 64], [31, 96, 160], [143, 211, 255], [240, 244, 250], [255, 92, 138]], float)


def b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode()


def png(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def colour(values, lo, hi, missing=(20, 24, 32)):
    t = np.clip((np.nan_to_num(values, nan=lo) - lo) / (hi - lo), 0, 1) * (len(STOPS) - 1)
    i = np.minimum(t.astype(int), len(STOPS) - 2)
    f = (t - i)[..., None]
    rgb = STOPS[i] * (1 - f) + STOPS[i + 1] * f
    rgb[~np.isfinite(values)] = missing
    return rgb.astype(np.uint8)


def camera_part():
    rgb, depth = camera.render(camera.indoor_scene(CAMERA_SEED), W, H)
    K = camera.intrinsics(W, H)
    pts = camera.backproject(depth, K)                       # TODO 1
    cols = rgb[np.isfinite(depth)]
    keep = np.arange(0, len(pts), 3)
    pts, cols = pts[keep], cols[keep]
    rel = predict.relative(depth, CAMERA_SEED)
    med = 1 / np.clip(rel, 1e-6, None)
    med = med * np.nanmedian(depth) / np.nanmedian(med[np.isfinite(depth)])
    lsq, _, _ = metrics.fit_scale_shift(rel, depth, "disparity")  # TODO 4
    err = lambda p: np.where(np.isfinite(depth), np.abs(p - depth) / depth, np.nan)
    lo, hi = float(np.nanmin(depth)), float(np.nanmax(depth))
    images = {"rgb": png(rgb), "depth": png(colour(depth, lo, hi)),
              "err_median": png(colour(err(med), 0, 0.3)), "err_lsq": png(colour(err(lsq), 0, 0.3))}
    # stereo, held-out seed, chosen SGBM setting
    st = json.loads((ROBOT / "results.json").read_text())["stereo"]["best_on_tuning_seeds"]
    for name, tex in (("sgbm_tex", True), ("sgbm_flat", False)):
        scene = camera.indoor_scene(5)
        left, d = camera.render(scene, W, H, texture=tex)
        right, _ = camera.render(scene, W, H, baseline=stereo.BASELINE, texture=tex)
        z = stereo.disparity_to_depth(stereo.sgbm(left, right, st["num_disparities"], st["block_size"]), K[0, 0])
        images[name] = png(colour(np.where(np.isfinite(d), z, np.nan), lo, hi))
        if tex:
            images["left_tex"] = png(left)
    return {"images": images, "range": [lo, hi], "n": len(pts),
            "xyz": b64(np.round(pts * 1000).astype(np.int16)), "rgb": b64(cols.astype(np.uint8)),
            "fullPoints": int(np.isfinite(depth).sum())}


def lidar_part():
    frame = data.synthetic_frame(LIDAR_SEED)
    pts = frame["points"]
    keep = np.nonzero(np.hypot(pts[:, 0], pts[:, 1]) <= MAX_RANGE)[0]
    cropped, labels = pts[keep], frame["labels"][keep]
    truth = [b for b in frame["boxes"] if math.hypot(b[0], b[1]) <= MAX_RANGE
             and data.points_in_box(cropped, b).sum() >= MIN_TRUTH_POINTS]
    masks, configs = {}, []
    for thr in SWEEP_THRESHOLDS:
        for eps in SWEEP_EPS:
            res = lidar.detect(pts, seed=LIDAR_SEED, threshold=thr, eps=eps, max_range=MAX_RANGE)
            masks[str(thr)] = res["ground"]
            ev = lidar.evaluate_boxes(res["boxes"], truth, IOU_THRESHOLD)   # TODO 7
            scores = np.array([[lidar.bev_iou(t, p) for p in res["boxes"]] for t in truth]).reshape(len(truth), -1)
            pairs = lidar.match(scores, IOU_THRESHOLD)
            tp_pred = {j for _, j in pairs}
            low = labels == data.LOW
            configs.append({"threshold": thr, "eps": eps,
                            "boxes": [[round(v, 3) for v in b[:5]] + [int(j in tp_pred)] for j, b in enumerate(res["boxes"])],
                            "tp": ev["tp"], "fp": ev["fp"], "fn": ev["fn"],
                            "precision": ev["precision"], "recall": ev["recall"], "mean_iou": ev["mean_iou"],
                            "low_lost": float(res["ground"][low].mean()),
                            "obj_lost": float(res["ground"][labels != data.GROUND].mean())})
    sub = np.arange(0, len(cropped), max(1, len(cropped) // 30000))
    return {"seed": LIDAR_SEED, "n": len(sub), "total": len(cropped),
            "xy": b64(np.round(cropped[sub, :2] * 50).astype(np.int16)),
            "z": b64(np.round(cropped[sub, 2] * 100).astype(np.int16)),
            "label": b64(labels[sub].astype(np.uint8)),
            "ground": {k: b64(np.packbits(v[sub])) for k, v in masks.items()},
            "truth": [[round(v, 3) for v in b[:5]] + [round(b[6], 4)] for b in truth],
            "classes": [c for b, c in zip(frame["boxes"], frame["classes"]) if any(b is t for t in truth)],
            "configs": configs}


def main():
    res = json.loads((ROBOT / "results.json").read_text(encoding="utf-8"))
    choice = json.loads((ROBOT / "results" / "ground_choice.json").read_text(encoding="utf-8"))
    out = {"camera": camera_part(), "lidar": lidar_part(),
           "results": {"depth": {p: v["rows"] for p, v in res["depth"]["predictors"].items()},
                       "xyz": {p: v["xyz_after_lsq"] for p, v in res["depth"]["predictors"].items()},
                       "sweep": res["sweep"]["table"], "sparse": res["sparse_align"]["table"],
                       "stereo": {k: v for k, v in res["stereo"].items() if k != "rows"},
                       "tum": res["tum"]["table"],
                       "heldout": {"default": res["ground_default_heldout"]["summary"],
                                   "tuned": res["ground_tuned_heldout"]["summary"],
                                   "choice": choice["summary"]}}}
    path = HERE / "data.js"
    path.write_text("window.DEMO=" + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB), lidar points {out['lidar']['n']}/{out['lidar']['total']}")


if __name__ == "__main__":
    main()
