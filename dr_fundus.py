#!/usr/bin/env python3
"""
dr_fundus.py - Retinal fundus analysis for diabetic retinopathy (DR) screening support.

Pipeline
  1. Pre-processing   : border crop, FOV mask, illumination correction, CLAHE
  2. Vessel segment.  : multi-scale Frangi ridge filter + hysteresis threshold + clean-up
  3. Optic disc       : bright-blob localisation (excluded from lesion search)
  4. Lesion detection : dark (microaneurysms / haemorrhages) and bright (exudates)
  5. Features + triage: vessel / lesion statistics, heuristic risk flag,
                        optional RandomForest trained on APTOS 2019 grades
  6. Evaluation       : DRIVE vessel metrics (Dice, Sens, Spec, Acc, AUC)

Sub-commands
  analyze      single image  -> overlay panel, masks, features.json
  batch        folder of images -> features.csv (+ panels)
  eval-drive   evaluate vessel segmentation against DRIVE ground truth
  train-aptos  extract features from APTOS images, cross-validate, save model
  demo         run everything on a synthetic image (smoke test, no data needed)

RESEARCH / EDUCATIONAL USE ONLY - not a certified medical device.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold, frangi
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif")


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def disk(r):
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def odd(n):
    n = max(3, int(round(n)))
    return n if n % 2 else n + 1


def erode(mask, r):
    """Binary erosion that also erodes from the image border."""
    return cv2.erode(mask.astype(np.uint8), disk(r), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0


def largest_component(mask):
    lab = label(mask)
    if lab.max() == 0:
        return mask
    cnt = np.bincount(lab.ravel())
    cnt[0] = 0
    return lab == cnt.argmax()


def remove_small(mask, min_area):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[lab]


def masked_blur(img, mask, sigma):
    """Gaussian blur that only averages pixels inside `mask` (normalised convolution)."""
    m = mask.astype(np.float32)
    num = cv2.GaussianBlur(img * m, (0, 0), sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigma)
    return num / np.maximum(den, 1e-4)


def robust_threshold(x, k):
    """median + k * robust-sigma (MAD) of x."""
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    return med + k * max(mad, 1e-3)


# ----------------------------------------------------------------------------
# 1. Pre-processing
# ----------------------------------------------------------------------------
def crop_black_border(rgb, thr=15):
    ys, xs = np.where(rgb.max(2) > thr)
    if len(ys) == 0:
        return rgb
    return rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def resize_long_side(rgb, size):
    h, w = rgb.shape[:2]
    f = size / max(h, w)
    interp = cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC
    return cv2.resize(rgb, (round(w * f), round(h * f)), interpolation=interp)


def compute_fov(rgb, s, thr=20):
    """Field-of-view (retina) mask, slightly eroded to avoid the bright rim."""
    gray = cv2.GaussianBlur(rgb.max(2), (0, 0), 2 * s)
    m = ndi.binary_fill_holes(gray > thr)
    m = largest_component(m)
    return erode(m, 5 * s)


def enhance(rgb, fov, s):
    """Green-channel shade correction + CLAHE (for segmentation) and CLAHE colour (for display)."""
    g = rgb[..., 1].astype(np.float32)
    g = np.where(fov, g, masked_blur(g, fov, 10 * s))          # suppress FOV-edge artefacts
    bg = cv2.medianBlur(np.clip(g, 0, 255).astype(np.uint8), odd(41 * s)).astype(np.float32)
    c = g - cv2.GaussianBlur(bg, (0, 0), 8 * s)                 # remove uneven illumination (vessel-robust)
    lo, hi = np.percentile(c[fov], [0.5, 99.5])
    u8 = np.clip((c - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8)
    u8[~fov] = int(np.median(u8[fov]))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g_enh = clahe.apply(u8)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = clahe.apply(lab[..., 0])
    color = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    color[~fov] = 0
    return g_enh, color


# ----------------------------------------------------------------------------
# 2. Vessel segmentation
# ----------------------------------------------------------------------------
def segment_vessels(g_enh, fov, s, vessel_fraction=0.10):
    """
    Multi-scale Frangi (vessels are dark in the green channel) + hysteresis.
    Thresholds are percentiles of the response inside the FOV, assuming vessels cover
    roughly `vessel_fraction` of the retina (typically 8-12 %). Tune for your dataset.
    Returns (binary mask, normalised response in [0,1]).
    """
    img = g_enh.astype(np.float32) / 255.0
    sigmas = np.clip(np.array([1.5, 2.0, 3.0, 4.0]) * s, 1.0, None)
    r = frangi(img, sigmas=sigmas, black_ridges=True, beta=0.5)
    r = r.astype(np.float32)
    r[~fov] = 0
    r /= max(np.percentile(r[fov], 99.8), 1e-8)
    r = np.clip(r, 0, 1)

    vals = r[fov]
    hi = np.percentile(vals, 100 * (1 - 0.6 * vessel_fraction))
    lo = np.percentile(vals, 100 * (1 - 1.3 * vessel_fraction))
    mask = apply_hysteresis_threshold(r, lo, hi)
    mask = remove_small(mask, int(80 * s * s))
    lab = label(mask)                                   # vessels are elongated; drop compact blobs
    for p in regionprops(lab):
        if p.axis_major_length < 30 * s:
            mask[lab == p.label] = False
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, disk(1)) > 0
    return mask & fov, r


# ----------------------------------------------------------------------------
# 3. Optic disc
# ----------------------------------------------------------------------------
def detect_optic_disc(rgb, fov, s):
    h, w = fov.shape
    gray = rgb.astype(np.float32).mean(2)
    sm = masked_blur(gray, fov, 10 * s)
    cand = (sm >= np.percentile(sm[fov], 98.5)) & fov
    cand = largest_component(cand)
    cy, cx = ndi.center_of_mass(cand)
    radius = max(0.055 * max(h, w), 1.5 * np.sqrt(cand.sum() / np.pi))
    yy, xx = np.ogrid[:h, :w]
    od = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
    return od, (float(cx), float(cy), float(radius))


# ----------------------------------------------------------------------------
# 4. Lesions
# ----------------------------------------------------------------------------
def detect_dark_lesions(g_enh, fov, vessels, od, s, k=4.0):
    """Microaneurysms (small, round) and haemorrhages (larger blobs) via black top-hat."""
    g = cv2.GaussianBlur(g_enh, (0, 0), 1.0 * s).astype(np.float32)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(31 * s), odd(31 * s)))
    th = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, se)

    ves_d = cv2.dilate(vessels.astype(np.uint8), disk(3 * s)) > 0
    od_d = cv2.dilate(od.astype(np.uint8), disk(5 * s)) > 0
    inner = erode(fov, 8 * s)
    allowed = inner & ~ves_d & ~od_d

    thr = max(robust_threshold(th[allowed], k), 12.0)
    cand = remove_small(allowed & (th > thr), max(3, int(3 * s * s)))

    ma = np.zeros_like(cand)
    he = np.zeros_like(cand)
    lab = label(cand)
    for p in regionprops(lab):
        if p.axis_minor_length < 1.8 * s:      # thin remnants of vessels
            continue
        if p.area < 120 * s * s and p.solidity > 0.7:
            ma[lab == p.label] = True
        elif p.solidity > 0.5:
            he[lab == p.label] = True
    return ma, he


def detect_bright_lesions(g_enh, fov, vessels, od, s, k=4.0):
    """Hard exudates via white top-hat on the enhanced green channel."""
    g = cv2.GaussianBlur(g_enh, (0, 0), 1.0 * s).astype(np.float32)
    # fill vessels (and their flanks) with local background so gaps between vessels are not "bright"
    ves_fill = cv2.dilate(vessels.astype(np.uint8), disk(4 * s)) > 0
    g = np.where(ves_fill, masked_blur(g, fov & ~ves_fill, 10 * s), g)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(51 * s), odd(51 * s)))
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, se)

    od_d = cv2.dilate(od.astype(np.uint8), disk(15 * s)) > 0
    inner = erode(fov, 10 * s)
    allowed = inner & ~od_d & ~ves_fill

    thr = max(robust_threshold(th[allowed], k), 15.0)
    cand = remove_small(allowed & (th > thr), max(6, int(8 * s * s)))

    ex = np.zeros_like(cand)
    lab = label(cand)
    ves_d = cv2.dilate(vessels.astype(np.uint8), disk(1)) > 0
    for p in regionprops(lab):
        reg = lab == p.label
        if p.axis_minor_length < 2.0 * s:
            continue
        if (reg & ves_d).sum() / p.area > 0.5:      # mostly vessel reflex
            continue
        ex |= reg
    return ex


# ----------------------------------------------------------------------------
# 5. Full analysis, features, triage
# ----------------------------------------------------------------------------
def analyze(rgb, size=768, crop=True, fov=None, vessel_fraction=0.10):
    """Run the whole pipeline on an RGB uint8 image. size=None keeps native resolution."""
    if crop:
        rgb = crop_black_border(rgb)
    if size:
        rgb = resize_long_side(rgb, size)
    h, w = rgb.shape[:2]
    s = max(h, w) / 768.0

    fov = compute_fov(rgb, s) if fov is None else fov.astype(bool)
    g_enh, color = enhance(rgb, fov, s)
    vessels, resp = segment_vessels(g_enh, fov, s, vessel_fraction)
    od, od_info = detect_optic_disc(rgb, fov, s)
    ma, he = detect_dark_lesions(g_enh, fov, vessels, od, s)
    ex = detect_bright_lesions(g_enh, fov, vessels, od, s)

    res = dict(rgb=rgb, fov=fov, g_enh=g_enh, color=color, vessels=vessels, response=resp,
               od=od, od_info=od_info, ma=ma, he=he, ex=ex, scale=s)
    res["features"] = extract_features(res)
    return res


def extract_features(res):
    fov = res["fov"]
    area = float(fov.sum())
    s = res["scale"]
    skel = skeletonize(res["vessels"])
    n_ma = int(label(res["ma"]).max())
    n_he = int(label(res["he"]).max())
    n_ex = int(label(res["ex"]).max())
    rgb = res["rgb"].astype(np.float32)
    f = {
        "vessel_density": res["vessels"].sum() / area,
        "vessel_skeleton_density": skel.sum() / area * s,
        "mean_vessel_width_px": res["vessels"].sum() / max(skel.sum(), 1) / s,
        "n_microaneurysms": n_ma,
        "n_hemorrhages": n_he,
        "n_exudates": n_ex,
        "ma_density": n_ma / area * 1e5,
        "he_area_frac": res["he"].sum() / area,
        "ex_area_frac": res["ex"].sum() / area,
        "dark_lesion_area_frac": (res["ma"].sum() + res["he"].sum()) / area,
        "mean_R": rgb[..., 0][fov].mean(), "mean_G": rgb[..., 1][fov].mean(),
        "mean_B": rgb[..., 2][fov].mean(), "std_G_enh": float(res["g_enh"][fov].std()),
    }
    return {k: float(v) for k, v in f.items()}


def triage(f):
    """
    Heuristic, UNCALIBRATED lesion-burden score. Replace with the trained model
    (train-aptos) or calibrate on labelled data before drawing any conclusions.
    """
    score = (min(f["n_microaneurysms"] / 20, 1.0) * 1.0
             + min(f["he_area_frac"] / 0.002, 1.0) * 1.5
             + min(f["ex_area_frac"] / 0.002, 1.0) * 1.5)
    if score < 0.5:
        label_ = "No / minimal lesions detected"
    elif score < 2.0:
        label_ = "Possible mild-moderate signs - clinical review advised"
    else:
        label_ = "High lesion burden - possible referable DR, refer for review"
    return round(float(score), 2), label_


# ----------------------------------------------------------------------------
# Visualisation
# ----------------------------------------------------------------------------
def overlay(res):
    img = res["rgb"].copy()
    vis = img.copy()
    vis[res["vessels"]] = (255, 40, 40)
    vis = cv2.addWeighted(img, 0.45, vis, 0.55, 0)

    les = img.copy()
    dil = lambda m: cv2.dilate(m.astype(np.uint8), disk(2)) > 0  # noqa: E731
    les[dil(res["ma"])] = (255, 255, 0)      # yellow : microaneurysms
    les[dil(res["he"])] = (0, 120, 255)      # blue   : haemorrhages
    les[dil(res["ex"])] = (0, 255, 0)        # green  : exudates
    cx, cy, r = res["od_info"]
    cv2.circle(les, (int(cx), int(cy)), int(r), (255, 255, 255), 1)
    return vis, les


def save_panel(res, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vis, les = overlay(res)
    score, verdict = triage(res["features"])
    fig, ax = plt.subplots(2, 3, figsize=(15, 10))
    items = [(res["rgb"], "Original"), (res["g_enh"], "Enhanced green (shade-corr. + CLAHE)"),
             (res["color"], "Enhanced colour (CLAHE-L)"), (res["response"], "Vessel response (Frangi)"),
             (vis, "Vessel segmentation"),
             (les, "Lesions: MA yellow / HE blue / EX green")]
    for a, (im, t) in zip(ax.ravel(), items):
        a.imshow(im, cmap="gray" if im.ndim == 2 else None)
        a.set_title(t, fontsize=11)
        a.axis("off")
    f = res["features"]
    fig.suptitle(f"{title}  |  MA={int(f['n_microaneurysms'])}  HE={int(f['n_hemorrhages'])}  "
                 f"EX={int(f['n_exudates'])}  vessel density={f['vessel_density']:.3f}  "
                 f"score={score} -> {verdict}", fontsize=11)
    plt.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Evaluation (DRIVE)
# ----------------------------------------------------------------------------
def seg_metrics(pred, gt, fov, score=None):
    p, g = pred[fov], gt[fov]
    tp, tn = int((p & g).sum()), int((~p & ~g).sum())
    fp, fn = int((p & ~g).sum()), int((~p & g).sum())
    out = dict(accuracy=(tp + tn) / max(tp + tn + fp + fn, 1),
               sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
               dice=2 * tp / max(2 * tp + fp + fn, 1))
    if score is not None:
        from sklearn.metrics import roc_auc_score
        out["auc"] = float(roc_auc_score(g, score[fov]))
    return out


def _find(folder, idx):
    hits = [p for p in glob.glob(os.path.join(folder, f"{idx}*")) if p.lower().endswith(IMG_EXT)]
    return hits[0] if hits else None


def cmd_eval_drive(a):
    paths = sorted(p for p in glob.glob(os.path.join(a.images, "*")) if p.lower().endswith(IMG_EXT))
    rows = []
    for p in paths:
        m = re.match(r"(\d+)", os.path.basename(p))
        if not m:
            continue
        idx = m.group(1)
        gt_p = _find(a.gt, idx)
        if gt_p is None:
            print(f"[skip] no ground truth for {p}")
            continue
        gt = np.array(Image.open(gt_p).convert("L")) > 127
        fov = None
        if a.masks and _find(a.masks, idx):
            fov = np.array(Image.open(_find(a.masks, idx)).convert("L")) > 127
        res = analyze(load_rgb(p), size=None, crop=False, fov=fov, vessel_fraction=a.vessel_fraction)
        met = seg_metrics(res["vessels"], gt, res["fov"], res["response"])
        rows.append(met)
        print(idx, {k: round(v, 4) for k, v in met.items()})
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            Image.fromarray((res["vessels"] * 255).astype(np.uint8)).save(os.path.join(a.out, f"{idx}_vessels.png"))
    if rows:
        print("\nMEAN over", len(rows), "images:")
        for k in rows[0]:
            print(f"  {k:12s} {np.mean([r[k] for r in rows]):.4f}")
    else:
        print("No image/ground-truth pairs found - check --images / --gt paths.")


# ----------------------------------------------------------------------------
# APTOS training
# ----------------------------------------------------------------------------
def _feat_for_path(path, size):
    try:
        return extract_features_from_path(path, size)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] {path}: {e}")
        return None


def extract_features_from_path(path, size):
    return analyze(load_rgb(path), size=size)["features"]


def cmd_train(a):
    import joblib
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, cohen_kappa_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    df = pd.read_csv(a.csv)
    if a.n and a.n < len(df):
        df = df.groupby("diagnosis", group_keys=False).apply(
            lambda x: x.sample(min(len(x), max(1, a.n * len(x) // len(df))), random_state=0))
    paths = [os.path.join(a.images, f"{i}.png") for i in df["id_code"]]
    feats = joblib.Parallel(n_jobs=a.jobs)(joblib.delayed(_feat_for_path)(p, a.size) for p in paths)
    ok = [i for i, f in enumerate(feats) if f is not None]
    X = pd.DataFrame([feats[i] for i in ok])
    y = df["diagnosis"].values[ok]

    rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced",
                                random_state=0, n_jobs=-1)
    proba = cross_val_predict(rf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                              method="predict_proba")
    classes = np.unique(y)
    pred = classes[proba.argmax(1)]
    ref_true = (y >= 2).astype(int)
    ref_score = proba[:, classes >= 2].sum(1)
    print(f"5-fold CV on {len(y)} images")
    print(f"  accuracy (5-class)          : {accuracy_score(y, pred):.3f}")
    print(f"  quadratic weighted kappa    : {cohen_kappa_score(y, pred, weights='quadratic'):.3f}")
    print(f"  referable (grade>=2) AUC    : {roc_auc_score(ref_true, ref_score):.3f}")
    rf.fit(X, y)
    joblib.dump({"model": rf, "columns": list(X.columns)}, a.model_out)
    print("saved", a.model_out)


def predict_grade(features, model_path):
    import joblib
    import pandas as pd
    bundle = joblib.load(model_path)
    X = pd.DataFrame([features])[bundle["columns"]]
    p = bundle["model"].predict_proba(X)[0]
    return {int(c): round(float(v), 3) for c, v in zip(bundle["model"].classes_, p)}


# ----------------------------------------------------------------------------
# CLI commands
# ----------------------------------------------------------------------------
def cmd_analyze(a):
    res = analyze(load_rgb(a.image), size=a.size, vessel_fraction=a.vessel_fraction)
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.image))[0]
    save_panel(res, os.path.join(a.out, f"{stem}_panel.png"), stem)
    for name in ("vessels", "ma", "he", "ex"):
        Image.fromarray((res[name] * 255).astype(np.uint8)).save(os.path.join(a.out, f"{stem}_{name}.png"))
    Image.fromarray(res["color"]).save(os.path.join(a.out, f"{stem}_enhanced.png"))
    score, verdict = triage(res["features"])
    report = {"features": res["features"], "heuristic_score": score, "heuristic_verdict": verdict}
    if a.model:
        report["model_grade_probabilities"] = predict_grade(res["features"], a.model)
    with open(os.path.join(a.out, f"{stem}_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


def cmd_batch(a):
    import pandas as pd
    paths = sorted(p for p in glob.glob(os.path.join(a.folder, "*")) if p.lower().endswith(IMG_EXT))
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for p in paths:
        try:
            res = analyze(load_rgb(p), size=a.size, vessel_fraction=a.vessel_fraction)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] {p}: {e}")
            continue
        stem = os.path.splitext(os.path.basename(p))[0]
        score, verdict = triage(res["features"])
        rows.append({"image": stem, **res["features"], "heuristic_score": score, "verdict": verdict})
        if a.panels:
            save_panel(res, os.path.join(a.out, f"{stem}_panel.png"), stem)
        print(stem, score, verdict)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "features.csv"), index=False)


def synthetic_fundus(size=640, seed=0):
    """Crude synthetic fundus (vessel tree, OD, MAs, haemorrhages, exudates) for smoke tests."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.float32)
    yy, xx = np.mgrid[:size, :size]
    c = size / 2
    rr = np.hypot(yy - c, xx - c) / (size * 0.47)
    fov = rr < 1
    base = np.stack([200 - 60 * rr ** 2, 90 - 30 * rr ** 2, 40 - 10 * rr ** 2], -1)
    img[fov] = base[fov]
    img = np.ascontiguousarray(img.astype(np.uint8))
    od_c = (int(c + 0.28 * size), int(c))
    cv2.circle(img, od_c, int(size * 0.05), (250, 220, 150), -1)
    for ang in np.linspace(-1.2, 1.2, 7):                      # vessel tree from OD
        pts, x, y, a = [od_c], float(od_c[0]), float(od_c[1]), np.pi + ang
        for _ in range(40):
            a += rng.normal(0, 0.08)
            x += 8 * np.cos(a)
            y += 8 * np.sin(a)
            pts.append((int(x), int(y)))
        th = int(rng.integers(3, 6))
        cv2.polylines(img, [np.array(pts, np.int32)], False, (120, 35, 25), th, cv2.LINE_AA)
    for _ in range(12):
        x, y = rng.integers(int(size * .25), int(size * .6), 2)
        cv2.circle(img, (int(x), int(y)), 2, (90, 20, 15), -1)
    for _ in range(3):
        x, y = rng.integers(int(size * .3), int(size * .6), 2)
        cv2.circle(img, (int(x), int(y)), 8, (95, 25, 20), -1)
    for _ in range(5):
        x, y = rng.integers(int(size * .3), int(size * .6), 2)
        cv2.circle(img, (int(x), int(y)), 4, (240, 215, 120), -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.2).astype(np.float32)
    img += rng.normal(0, 3, img.shape)
    img[~fov] = 0
    return np.clip(img, 0, 255).astype(np.uint8)


def cmd_demo(a):
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, "synthetic.png")
    Image.fromarray(synthetic_fundus()).save(p)
    a2 = argparse.Namespace(image=p, out=a.out, size=640, vessel_fraction=0.10, model=None)
    cmd_analyze(a2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("analyze")
    s.add_argument("image"); s.add_argument("--out", default="out")
    s.add_argument("--size", type=int, default=768)
    s.add_argument("--vessel-fraction", type=float, default=0.10)
    s.add_argument("--model", help="joblib model from train-aptos")
    s.set_defaults(f=cmd_analyze)

    s = sub.add_parser("batch")
    s.add_argument("folder"); s.add_argument("--out", default="out_batch")
    s.add_argument("--size", type=int, default=768)
    s.add_argument("--vessel-fraction", type=float, default=0.10)
    s.add_argument("--panels", action="store_true")
    s.set_defaults(f=cmd_batch)

    s = sub.add_parser("eval-drive")
    s.add_argument("--images", required=True, help="DRIVE test/images")
    s.add_argument("--gt", required=True, help="DRIVE test/1st_manual")
    s.add_argument("--masks", help="DRIVE test/mask (FOV masks)")
    s.add_argument("--out", help="save predicted vessel masks here")
    s.add_argument("--vessel-fraction", type=float, default=0.10)
    s.set_defaults(f=cmd_eval_drive)

    s = sub.add_parser("train-aptos")
    s.add_argument("--csv", required=True, help="APTOS train.csv (id_code, diagnosis)")
    s.add_argument("--images", required=True, help="folder with <id_code>.png")
    s.add_argument("--n", type=int, default=0, help="subsample size (0 = all)")
    s.add_argument("--size", type=int, default=512)
    s.add_argument("--jobs", type=int, default=-1)
    s.add_argument("--model-out", default="dr_model.joblib")
    s.set_defaults(f=cmd_train)

    s = sub.add_parser("demo")
    s.add_argument("--out", default="out_demo")
    s.set_defaults(f=cmd_demo)

    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    sys.exit(main())
