"""Calibrate synthetic chessboard images and compare with the known camera.

Reads the images and ground_truth.json written by synth_chessboard.py, then
1. detects the corners and measures their error against the true corners
   (a check on the renderer and the corner detector). As in the repo's
   scripts (utils.CornerDetector), cv2.findChessboardCorners is tried first,
   and cv2.findChessboardCornersSB (CALIB_CB_EXHAUSTIVE) when it fails; either
   way the corners are then refined with cv2.cornerSubPix (window 11 x 11), and
2. calibrates with the solver for the camera model in ground_truth.json and
   prints true vs estimated parameters:
     pinhole        cv2.calibrateCamera
     fisheye        cv2.fisheye.calibrate, with the flags the repo uses (utils.FISHEYE_CALIBRATION_FLAGS)
                    from the repo's grid of 11 starting focal lengths, keeping the lowest RMS
                    (utils.fisheye_calibrate: f0 = max(w, h) / pi * 2^(k/4), k = -4..6)
     double sphere  utils.DoubleSphereModel.calibrate

The RMS error is the root mean square reprojection distance per corner, in px,
for every model (the value cv2.calibrateCamera returns). Views whose own RMS is
above HIGH_RMS px (wrong corners, or a board pose the solver got wrong) are listed, with the RMS
of the other views.

Example:
    uv run --frozen python verify_synthetic.py --data synthetic_data
"""

import argparse
import json
import os

import cv2
import numpy as np

from utils import FISHEYE_CALIBRATION_FLAGS, DoubleSphereModel, fisheye_calibrate

HIGH_RMS = 1.0   # px: views above this are listed after the RMS line


def calibrate_pinhole(obj_pts, img_pts, size):
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    names = ["k1", "k2", "p1", "p2", "k3"]
    err = [cv2.projectPoints(o, r, t, K, dist)[0].reshape(-1, 2) - i.reshape(-1, 2)
           for o, i, r, t in zip(obj_pts, img_pts, rvecs, tvecs)]
    return rms, K, dict(zip(names, dist.ravel()[:5])), err


def calibrate_fisheye(obj_pts, img_pts, size):
    # one (1, N, 3) / (1, N, 2) float64 array per view, as cv2.fisheye.calibrate needs on OpenCV 5
    opts = [o.reshape(1, -1, 3).astype(np.float64) for o in obj_pts]
    ipts = [i.reshape(1, -1, 2).astype(np.float64) for i in img_pts]
    # the repo's grid of starts (utils.fisheye_calibrate); none uses ground truth
    _, K, D, rvecs, tvecs, f0 = fisheye_calibrate(opts, ipts, size, FISHEYE_CALIBRATION_FLAGS)
    print(f"fisheye calibration: lowest RMS from the start f0 = {f0:.1f} px")
    err = [cv2.fisheye.projectPoints(o, r, t, K, D)[0].reshape(-1, 2) - i.reshape(-1, 2)
           for o, i, r, t in zip(opts, ipts, rvecs, tvecs)]
    return rms_of(err), K, dict(zip(["k1", "k2", "k3", "k4"], D.ravel())), err


def calibrate_double_sphere(obj_pts, img_pts, size):
    opts = [o.reshape(-1, 1, 3).astype(np.float64) for o in obj_pts]
    _, K, D, rvecs, tvecs = DoubleSphereModel.calibrate(opts, img_pts, size)
    model = DoubleSphereModel(K[0, 0], K[1, 1], K[0, 2], K[1, 2], D[0, 0], D[1, 0])
    err = [model.projectPoints(o, r, t) - i.reshape(-1, 2) for o, i, r, t in zip(opts, img_pts, rvecs, tvecs)]
    return rms_of(err), K, dict(xi=D[0, 0], alpha=D[1, 0]), err


def rms_of(err):
    e = np.concatenate(err)
    return float(np.sqrt(np.mean(np.sum(e ** 2, axis=1))))


CALIBRATORS = {"pinhole": (calibrate_pinhole, ["k1", "k2", "p1", "p2", "k3"]),
               "fisheye": (calibrate_fisheye, ["k1", "k2", "k3", "k4"]),
               "double_sphere": (calibrate_double_sphere, ["xi", "alpha"])}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="synthetic_data", help="folder written by synth_chessboard.py")
    args = p.parse_args()

    with open(os.path.join(args.data, "ground_truth.json")) as fp:
        truth = json.load(fp)
    model = truth.get("model", "pinhole")       # files written before multi-model support are pinhole
    calibrate, dist_names = CALIBRATORS[model]
    cols, rows, square = truth["board"]["cols"], truth["board"]["rows"], truth["board"]["square"]
    board = np.zeros((rows * cols, 3), np.float32)
    board[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square

    obj_pts, img_pts, errs, n_sb, files = [], [], [], 0, []
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for view in truth["views"]:
        gray = cv2.imread(os.path.join(args.data, view["file"]), cv2.IMREAD_GRAYSCALE)
        found, corners = cv2.findChessboardCorners(gray, (cols, rows))
        if not found:                            # fallback, as in utils.CornerDetector.getCorners
            found, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags=cv2.CALIB_CB_EXHAUSTIVE)
            if not found:
                print(f"  {view['file']}: board not found, skipped")
                continue
            print(f"  {view['file']}: board found by findChessboardCornersSB")
            n_sb += 1
            corners = corners.reshape(-1, 1, 2).astype(np.float32)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), stop)
        true = np.array(view["corners"])
        det = corners.reshape(-1, 2)
        if np.linalg.norm(det[0] - true[0]) > np.linalg.norm(det[0] - true[-1]):
            det = det[::-1]                      # detector may list corners from the other end
        errs.append(np.linalg.norm(det - true, axis=1))
        obj_pts.append(board)
        files.append(view["file"])
        img_pts.append(det.reshape(-1, 1, 2).astype(np.float32))
    if not img_pts:
        raise SystemExit("no board detected in any image")

    e = np.concatenate(errs)
    print(f"camera model: {model}")
    sb = f" ({n_sb} found by findChessboardCornersSB)" if n_sb else ""
    print(f"corner detection vs truth over {len(img_pts)} views{sb}: "
          f"mean {e.mean():.4f} px, max {e.max():.4f} px")

    rms, K, dist, view_err = calibrate(obj_pts, img_pts, tuple(truth["image_size"]))
    Kt, dt = np.array(truth["K"]), np.array(truth["dist"])
    f, a = K[1, 1], K[0, 0] / K[1, 1]           # skew is fixed at 0 (theta = 90 degrees)
    rows_out = [("f (= fy)", truth["f"], f), ("a (= fx / fy)", truth["a"], a),
                ("u0", Kt[0, 2], K[0, 2]), ("v0", Kt[1, 2], K[1, 2])]
    rows_out += [(n, dt[i], dist[n]) for i, n in enumerate(dist_names)]
    print(f"\n{'quantity':<14}{'true':>12}{'estimate':>12}{'error':>12}")
    for name, tv, ev in rows_out:
        print(f"{name:<14}{tv:>12.4f}{ev:>12.4f}{ev - tv:>12.4f}")
    print(f"{'RMS error':<14}{'':>12}{rms:>12.4f}  px")
    view_rms = [rms_of([e]) for e in view_err]
    high = [i for i, r in enumerate(view_rms) if r > HIGH_RMS]
    if high:
        print(f"\nviews with RMS above {HIGH_RMS:g} px (wrong corners or a wrongly fitted board pose):")
        for i in high:
            print(f"  {files[i]}: {view_rms[i]:.4f} px")
        rest = [e for i, e in enumerate(view_err) if i not in high]
        if rest:
            print(f"RMS error of the other {len(rest)} views: {rms_of(rest):.4f} px")


if __name__ == "__main__":
    main()
