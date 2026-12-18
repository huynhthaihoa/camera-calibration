"""Render synthetic chessboard images from a known camera.

Supported camera models (same numbering as the repo's other scripts):
  0  pinhole + OpenCV distortion (k1 k2 p1 p2 k3)
  1  fisheye, OpenCV's cv2.fisheye model (k1 k2 k3 k4)
  2  double sphere (xi, alpha), as in utils.DoubleSphereModel

Every output pixel is traced back to a 3D ray through the camera model, and
the ray is intersected with the board plane. Each pixel averages ss x ss
sub-samples, so square edges are anti-aliased. Pixel centers sit at integer
coordinates, as in OpenCV.

Optional effects, all off by default (each view draws its own random direction):
  --light-gradient   brightness falls linearly across the board (moves with it)
  --vignette         the image darkens toward its corners
  --motion           camera shake during the exposure: the board is rendered at
                     several camera rotations and the renders are averaged
  --shadow           a straight shadow edge across the board (moves with it)
  --glare            a bright spot on the board (moves with it)
  --exposure         brightness gain; above 1, bright areas clip at 255
  --blur, --noise    Gaussian blur and Gaussian noise
The true corners are always those of the mid-exposure pose.

Writes <out>/view_XX.png and <out>/ground_truth.json (camera, board, poses and
the true corner positions from the model's own projection function). Check
the result with verify_synthetic.py.

Examples:
    uv run --frozen python synth_chessboard.py --out synthetic_data
    uv run --frozen python synth_chessboard.py --model 1 --out synthetic_data_fisheye
    uv run --frozen python synth_chessboard.py --model 2 --out synthetic_data_ds
"""

import argparse
import json
import os

import cv2
import numpy as np

from utils import DoubleSphereModel

MODEL_NAMES = {0: "pinhole", 1: "fisheye", 2: "double_sphere"}

# Defaults per model. The pinhole camera is the one in the 3D-vision note on the
# camera matrix; the fisheye and double-sphere cameras are made-up, plausible values.
DEFAULTS = {
    0: dict(width=1920, height=1080, f=1150.0, a=1.0435, u0=960.0, v0=540.0, distance=[0.35, 0.8]),
    1: dict(width=1280, height=960, f=350.0, a=1.0, u0=640.0, v0=480.0, distance=[0.12, 0.3]),
    2: dict(width=1280, height=960, f=350.0, a=1.0, u0=640.0, v0=480.0, distance=[0.12, 0.3]),
}
CRIT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=int, default=0, choices=[0, 1, 2],
                   help="0: pinhole, 1: fisheye, 2: double sphere")
    p.add_argument("--out", default="synthetic_data", help="output folder")
    p.add_argument("--width", type=int, help="image width, px (default depends on --model)")
    p.add_argument("--height", type=int, help="image height, px (default depends on --model)")
    p.add_argument("--f", type=float, help="focal length in pixel heights, fy (default depends on --model)")
    p.add_argument("--a", type=float, help="pixel aspect ratio, fx / fy (default depends on --model)")
    p.add_argument("--u0", type=float, help="principal point x, px (default depends on --model)")
    p.add_argument("--v0", type=float, help="principal point y, px (default depends on --model)")
    p.add_argument("--dist", type=float, nargs=5, default=[-0.2, 0.0, 0.0, 0.0, 0.0],
                   metavar=("K1", "K2", "P1", "P2", "K3"), help="pinhole: OpenCV distortion coefficients")
    p.add_argument("--fisheye-k", type=float, nargs=4, default=[0.05, -0.01, 0.002, -0.0005],
                   metavar=("K1", "K2", "K3", "K4"), help="fisheye: cv2.fisheye coefficients")
    p.add_argument("--xi", type=float, default=-0.2, help="double sphere: xi")
    p.add_argument("--alpha", type=float, default=0.6, help="double sphere: alpha")
    p.add_argument("--cols", type=int, default=9, help="inner corners per row")
    p.add_argument("--rows", type=int, default=6, help="inner corners per column")
    p.add_argument("--square", type=float, default=0.025, help="square side in meters")
    p.add_argument("--views", type=int, default=15)
    p.add_argument("--tilt", type=float, nargs=2, default=[15.0, 45.0], metavar=("MIN", "MAX"),
                   help="board tilt range in degrees")
    p.add_argument("--distance", type=float, nargs=2, metavar=("MIN", "MAX"),
                   help="depth (camera z) range of the board center, meters (default depends on --model)")
    p.add_argument("--margin", type=float, default=30.0, help="min distance of every corner from the image border, px")
    p.add_argument("--min-spacing", type=float, default=24.0,
                   help="min image distance between neighboring corners, px; keep it above the full width of the "
                        "cornerSubPix window (23 px for winSize (11, 11)), or refinement mixes in neighboring corners")
    p.add_argument("--ss", type=int, default=4, help="sub-samples per pixel side")
    p.add_argument("--blur", type=float, default=0.0, help="Gaussian blur sigma in px (0 = off)")
    p.add_argument("--noise", type=float, default=0.0, help="Gaussian noise sigma in gray levels (0 = off)")
    p.add_argument("--light-gradient", type=float, default=0.0,
                   help="fraction (0-1) by which board brightness falls from one side of the board to the other, "
                        "in a random direction per view (0 = off)")
    p.add_argument("--vignette", type=float, default=0.0,
                   help="fraction (0-1) by which brightness falls at the image corners, radially (0 = off)")
    p.add_argument("--shadow", type=float, default=0.0,
                   help="fraction (0-1) by which the shadowed side of a straight shadow edge is darker; the edge "
                        "crosses the board at a random angle and position per view (0 = off)")
    p.add_argument("--shadow-soft", type=float, default=0.002,
                   help="width of the shadow edge's soft transition, meters (0 = hard edge)")
    p.add_argument("--glare", type=float, default=0.0,
                   help="gray levels added at the center of a bright spot at a random board position (0 = off)")
    p.add_argument("--glare-radius", type=float, default=0.03,
                   help="glare radius, meters: the added brightness falls to 1/e at this distance from the center")
    p.add_argument("--exposure", type=float, default=1.0,
                   help="brightness gain applied after blur, before noise; above 1, bright areas clip at 255")
    p.add_argument("--motion", type=float, default=0.0,
                   help="camera rotation during the exposure, degrees, about a random axis per view (0 = off)")
    p.add_argument("--motion-steps", type=int, default=0,
                   help="renders averaged per view for --motion (0 = auto: corner steps of at most 0.5 px)")
    p.add_argument("--coverage", action="store_true",
                   help="spread the boards over a 3 x 3 grid of image cells, image corners first, "
                        "instead of aiming them at the middle of the image")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    for key, value in DEFAULTS[args.model].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


# ---------------------------------------------------------------- camera models
#
# Each model provides
#   unproject(pix)          (N, 2) pixels -> (N, 3) ray directions, NaN where no ray exists
#   project_board(obj, R, t) true pixel positions of board points, using the model's reference code
#   points_valid(cam)       True if all camera-frame points lie where the model is valid
#   aim(u, v)               a ray direction used to place the board center at pixel (u, v)
#   no_ray_value            gray level for pixels with no ray


class Pinhole:
    name, no_ray_value = "pinhole", 128.0

    def __init__(self, K, dist):
        self.K, self.dist = K, np.asarray(dist, float)

    def unproject(self, pix):
        norm = cv2.undistortPoints(pix.reshape(-1, 1, 2), self.K, self.dist, R=None, P=None,
                                   criteria=CRIT).reshape(-1, 2)
        # keep only rays that map back onto their own sub-sample
        back, _ = cv2.projectPoints(np.hstack([norm, np.ones((len(norm), 1))]), np.zeros(3), np.zeros(3),
                                    self.K, self.dist)
        bad = np.linalg.norm(back.reshape(-1, 2) - pix.reshape(-1, 2), axis=1) > 1e-3
        norm[bad] = np.nan
        return np.hstack([norm, np.ones((len(norm), 1))])

    def project_board(self, obj, R, t):
        img, _ = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, self.K, self.dist)
        return img.reshape(-1, 2)

    def points_valid(self, cam):
        if np.any(cam[:, 2] <= 0):
            return False
        r_max = np.linalg.norm(cam[:, :2] / cam[:, 2:], axis=1).max()
        k1, k2, _, _, k3 = self.dist
        r = np.linspace(0, 1.05 * r_max, 2000)
        return bool(np.all(np.diff(r * (1 + k1 * r**2 + k2 * r**4 + k3 * r**6)) > 0))

    def aim(self, u, v):
        return np.linalg.inv(self.K) @ np.array([u, v, 1.0])

    def truth(self):
        return dict(dist=self.dist.tolist())


class Fisheye:
    """OpenCV fisheye: theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)."""
    name, no_ray_value = "fisheye", 0.0
    # cv2.fisheye.undistortPoints caps theta_d at 90 degrees, and cv2.fisheye.calibrate and solvePnP
    # build board poses from undistorted points; keep corners 2 degrees below that cap
    THETA_D_LIMIT = np.radians(88.0)

    def __init__(self, K, k):
        self.K, self.k = K, np.asarray(k, float)
        # theta_d must increase with theta; beyond the first maximum (or pi) there is no ray
        th = np.linspace(0, np.pi, 100001)
        dth = np.diff(self._theta_d(th))
        stop = np.argmax(dth <= 0) if np.any(dth <= 0) else len(dth)
        self.theta_max = th[stop]
        self.theta_d_max = self._theta_d(self.theta_max)

    def _theta_d(self, th):
        k1, k2, k3, k4 = self.k
        t2 = th * th
        return th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def _project_rays(self, d):
        """Pixel of 3D directions, any angle (theta from atan2, equal to OpenCV's for z > 0)."""
        rho = np.hypot(d[:, 0], d[:, 1])
        th = np.arctan2(rho, d[:, 2])
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(rho > 0, self._theta_d(th) / rho, 1.0 / np.maximum(d[:, 2], 1e-300))
        return np.stack([self.K[0, 0] * d[:, 0] * s + self.K[0, 2], self.K[1, 1] * d[:, 1] * s + self.K[1, 2]], 1)

    def unproject(self, pix):
        xd = (pix[:, 0] - self.K[0, 2]) / self.K[0, 0]
        yd = (pix[:, 1] - self.K[1, 2]) / self.K[1, 1]
        thd = np.hypot(xd, yd)
        k1, k2, k3, k4 = self.k
        th = np.minimum(thd, self.theta_max)
        for _ in range(30):                                  # Newton on theta_d(theta) = thd
            t2 = th * th
            g = self._theta_d(th) - thd
            dg = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
            th = np.clip(th - g / dg, 0, self.theta_max)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(thd > 0, np.sin(th) / thd, 1.0)
        d = np.stack([xd * s, yd * s, np.cos(th)], 1)
        bad = (thd > self.theta_d_max) | (np.linalg.norm(self._project_rays(d) - pix, axis=1) > 1e-3)
        d[bad] = np.nan
        return d

    def project_board(self, obj, R, t):
        img, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), cv2.Rodrigues(R)[0], t.reshape(3, 1),
                                           self.K, self.k)
        return img.reshape(-1, 2)

    def points_valid(self, cam):
        # cv2.fisheye uses theta = atan(r), which needs z > 0
        if np.any(cam[:, 2] <= 0):
            return False
        th = np.arctan2(np.hypot(cam[:, 0], cam[:, 1]), cam[:, 2])
        return bool(th.max() < 0.95 * self.theta_max and self._theta_d(th).max() < self.THETA_D_LIMIT)

    def aim(self, u, v):
        return self.unproject(np.array([[u, v]], float))[0]

    def truth(self):
        return dict(dist=self.k.tolist(), theta_max_deg=float(np.degrees(self.theta_max)))


class DoubleSphere:
    """Double sphere model (Usenko et al., 3DV 2018); projection from utils.DoubleSphereModel."""
    name, no_ray_value = "double_sphere", 0.0

    def __init__(self, K, xi, alpha):
        self.K, self.xi, self.alpha = K, float(xi), float(alpha)
        self.model = DoubleSphereModel(K[0, 0], K[1, 1], K[0, 2], K[1, 2], xi, alpha)
        a = self.alpha
        w1 = a / (1 - a) if a <= 0.5 else (1 - a) / a
        self.w2 = (w1 + xi) / np.sqrt(2 * w1 * xi + xi * xi + 1)   # projection valid for z > -w2 * |p|

    def unproject(self, pix):
        xi, a = self.xi, self.alpha
        mx = (pix[:, 0] - self.K[0, 2]) / self.K[0, 0]
        my = (pix[:, 1] - self.K[1, 2]) / self.K[1, 1]
        r2 = mx * mx + my * my
        with np.errstate(invalid="ignore", divide="ignore"):
            mz = (1 - a * a * r2) / (a * np.sqrt(1 - (2 * a - 1) * r2) + 1 - a)
            s = (mz * xi + np.sqrt(mz * mz + (1 - xi * xi) * r2)) / (mz * mz + r2)
        d = np.stack([s * mx, s * my, s * mz - xi], 1)
        bad = ~np.all(np.isfinite(d), axis=1)
        if a > 0.5:
            bad |= r2 > 1 / (2 * a - 1)
        with np.errstate(invalid="ignore"):
            bad |= d[:, 2] <= -self.w2 * np.linalg.norm(d, axis=1)
            u, v = self.model.project(d[:, 0], d[:, 1], d[:, 2])
            bad |= ~(np.hypot(u - pix[:, 0], v - pix[:, 1]) <= 1e-3)
        d[bad] = np.nan
        return d

    def project_board(self, obj, R, t):
        return self.model.projectPoints(obj, cv2.Rodrigues(R)[0], t)

    def points_valid(self, cam):
        # also require z > 0: utils.DoubleSphereModel.calibrate starts from a pinhole solvePnP
        return bool(np.all(cam[:, 2] > 0) and np.all(cam[:, 2] > -self.w2 * np.linalg.norm(cam, axis=1)))

    def aim(self, u, v):
        return self.unproject(np.array([[u, v]], float))[0]

    def truth(self):
        return dict(dist=[self.xi, self.alpha])


def make_camera(args):
    K = np.array([[args.a * args.f, 0, args.u0], [0, args.f, args.v0], [0, 0, 1]])
    if args.model == 0:
        return Pinhole(K, args.dist)
    if args.model == 1:
        return Fisheye(K, args.fisheye_k)
    return DoubleSphere(K, args.xi, args.alpha)


# ---------------------------------------------------------------- rendering

def pixel_rays(cam, width, height, ss, chunk_rows=64):
    """Ray direction (x, y, z) for every sub-sample; NaN where no ray exists."""
    offs = (np.arange(ss) + 0.5) / ss - 0.5
    xs = (np.arange(width)[:, None] + offs).ravel()
    rays = np.empty((height * ss, width * ss, 3), np.float32)
    for r0 in range(0, height * ss, chunk_rows * ss):
        ys = (np.arange(height)[:, None] + offs).ravel()[r0:r0 + chunk_rows * ss]
        gx, gy = np.meshgrid(xs, ys)
        d = cam.unproject(np.stack([gx.ravel(), gy.ravel()], 1))
        rays[r0:r0 + len(ys)] = d.reshape(len(ys), width * ss, 3)
    return rays


def rotation(axis, angle):
    rvec = np.asarray(axis, float) / np.linalg.norm(axis) * angle
    return cv2.Rodrigues(rvec)[0]


def pose_corners(args, cam, obj_pts, R, t):
    """True corner pixels if the pose passes every check (valid range, corner spacing, margin), else None."""
    if not cam.points_valid(obj_pts @ R.T + t):
        return None
    img = cam.project_board(obj_pts, R, t)
    grid = img.reshape(args.rows, args.cols, 2)
    spacing = min(np.linalg.norm(np.diff(grid, axis=1), axis=2).min(),
                  np.linalg.norm(np.diff(grid, axis=0), axis=2).min())
    if spacing < args.min_spacing:
        return None
    m = args.margin
    if (img[:, 0].min() < m or img[:, 1].min() < m or
            img[:, 0].max() > args.width - 1 - m or img[:, 1].max() > args.height - 1 - m):
        return None
    return img


# --coverage: cells (column, row) of a 3 x 3 image grid, the four image corners first, then the edges, then the center
COVERAGE_CELLS = [(0, 0), (2, 0), (0, 2), (2, 2), (1, 0), (0, 1), (2, 1), (1, 2), (1, 1)]


def sample_pose(rng, args, cam, obj_pts, cell=None):
    """Random board pose with every corner well inside the image and the model's valid range.

    By default the board center is aimed at the middle 80 % of the image; with cell = (column, row), anywhere
    inside that cell of a 3 x 3 grid over the whole image."""
    (u_lo, u_hi), (v_lo, v_hi) = ((0.1, 0.9), (0.1, 0.9)) if cell is None else \
        ((cell[0] / 3, (cell[0] + 1) / 3), (cell[1] / 3, (cell[1] + 1) / 3))
    center_w = np.array([(args.cols - 1) / 2 * args.square, (args.rows - 1) / 2 * args.square, 0.0])
    for _ in range(10000):
        tilt = np.radians(rng.uniform(*args.tilt))
        phi = rng.uniform(0, 2 * np.pi)                     # direction of the tilt axis in the board plane
        spin = rng.uniform(-np.pi / 6, np.pi / 6)           # rotation of the board in its own plane
        R = rotation([np.cos(phi), np.sin(phi), 0], tilt) @ rotation([0, 0, 1], spin)
        # board center at a random image position and depth
        d = cam.aim(rng.uniform(u_lo, u_hi) * args.width, rng.uniform(v_lo, v_hi) * args.height)
        depth = rng.uniform(*args.distance)
        if not np.all(np.isfinite(d)) or d[2] <= 0.1 * np.linalg.norm(d):
            continue
        center_c = d / d[2] * depth
        t = center_c - R @ center_w
        img = pose_corners(args, cam, obj_pts, R, t)
        if img is not None:
            return R, t, np.degrees(tilt), img
    raise RuntimeError("no valid pose found; widen --distance or --tilt, or lower --margin or --min-spacing")


def render(rays, R, t, args, no_ray_value, light_dir=None, harsh=None, chunk_rows=64):
    """Gray image of the board seen along the given rays, processed in strips of rows.

    light_dir: board-plane unit vector; board brightness then falls by args.light_gradient along it.
    harsh: dict with "shadow" = (nx, ny, offset) and/or "glare" = (x, y), all in board coordinates (meters)."""
    H, W, ss, sq = args.height, args.width, args.ss, args.square
    n = R[:, 2]                                      # board normal in the camera frame
    img = np.empty((H, W))
    for r0 in range(0, H, chunk_rows):
        r1 = min(r0 + chunk_rows, H)
        x = rays[r0 * ss:r1 * ss, :, 0].astype(np.float64)
        y = rays[r0 * ss:r1 * ss, :, 1].astype(np.float64)
        z = rays[r0 * ss:r1 * ss, :, 2].astype(np.float64)
        no_ray = np.isnan(x)
        with np.errstate(invalid="ignore", divide="ignore"):
            lam = (n @ t) / (n[0] * x + n[1] * y + n[2] * z)   # ray-plane intersection, X_c = lam * (x, y, z)
            cx, cy, cz = lam * x - t[0], lam * y - t[1], lam * z - t[2]
            X = R[0, 0] * cx + R[1, 0] * cy + R[2, 0] * cz      # board coordinates R^T (X_c - t)
            Y = R[0, 1] * cx + R[1, 1] * cy + R[2, 1] * cz
            valid = np.isfinite(lam) & (lam > 0)
            # squares span [-sq, cols*sq] x [-sq, rows*sq]; origin at the first inner corner, as in OpenCV
            on_squares = valid & (X >= -sq) & (X <= args.cols * sq) & (Y >= -sq) & (Y <= args.rows * sq)
            on_board = (valid & (X >= -2 * sq) & (X <= (args.cols + 1) * sq)
                        & (Y >= -2 * sq) & (Y <= (args.rows + 1) * sq))
            black = (np.floor(X / sq) + np.floor(Y / sq)) % 2 == 0
        sub = np.full(x.shape, 128.0)                # background
        sub[on_board] = 235.0                        # white border
        sub[on_squares & black] = 20.0
        if light_dir is not None:
            # s runs from 0 to 1 across the board (white border included) along light_dir
            cx0, cy0 = (args.cols - 1) / 2 * sq, (args.rows - 1) / 2 * sq
            half = abs(light_dir[0]) * (args.cols + 3) * sq / 2 + abs(light_dir[1]) * (args.rows + 3) * sq / 2
            s = ((X - cx0) * light_dir[0] + (Y - cy0) * light_dir[1]) / (2 * half) + 0.5
            sub[on_board] *= 1 - args.light_gradient * s[on_board]
        if harsh and "shadow" in harsh:
            # signed distance to the shadow line; the shadow ramps in over args.shadow_soft meters
            nx, ny, off = harsh["shadow"]
            ramp = np.clip((X * nx + Y * ny - off) / max(args.shadow_soft, 1e-12) + 0.5, 0, 1)   # 0 = hard edge
            sub[on_board] *= 1 - args.shadow * ramp[on_board]
        if harsh and "glare" in harsh:
            gx, gy = harsh["glare"]
            r2 = ((X - gx) ** 2 + (Y - gy) ** 2) / args.glare_radius ** 2
            sub[on_board] += args.glare * np.exp(-r2[on_board])
        sub[no_ray] = no_ray_value
        img[r0:r1] = sub.reshape(r1 - r0, ss, W, ss).mean(axis=(1, 3))
    return img


def vignette_gain(width, height, strength):
    """Radial falloff: 1 at the image center, 1 - strength at the image corners."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    r2 = ((xx - (width - 1) / 2) ** 2 + (yy - (height - 1) / 2) ** 2) / (((width - 1) / 2) ** 2 + ((height - 1) / 2) ** 2)
    return 1 - strength * r2


def shake(axis, angle_deg, s):
    """Camera rotation at exposure time s in [-0.5, 0.5] (0 = mid-exposure)."""
    return rotation(axis, np.radians(angle_deg) * s)


def motion_steps(args, cam, obj_pts, R, t, axis):
    """Renders needed so that no corner moves more than 0.5 px between two of them; also the smear, px."""
    a = cam.project_board(obj_pts, shake(axis, args.motion, -0.5) @ R, shake(axis, args.motion, -0.5) @ t)
    b = cam.project_board(obj_pts, shake(axis, args.motion, 0.5) @ R, shake(axis, args.motion, 0.5) @ t)
    smear = float(np.linalg.norm(a - b, axis=1).max())
    return (args.motion_steps or int(np.ceil(smear / 0.5)) + 1), smear


def motion_pose_ok(args, cam, obj_pts, R, t, axis):
    """Every corner stays valid and inside the margin at both ends of the exposure."""
    m = args.margin
    for s in (-0.5, 0.5):
        Rs, ts = shake(axis, args.motion, s) @ R, shake(axis, args.motion, s) @ t
        if not cam.points_valid(obj_pts @ Rs.T + ts):
            return False
        img = cam.project_board(obj_pts, Rs, ts)
        if (img[:, 0].min() < m or img[:, 1].min() < m or
                img[:, 0].max() > args.width - 1 - m or img[:, 1].max() > args.height - 1 - m):
            return False
    return True


ANCHOR_REACH = 100.0     # px: anchor targets lie within this distance of the margin, along each image edge
ANCHOR_SCALES = np.arange(1.0, 0.29, -0.02)   # target pulled toward the principal point by these factors, in turn
ANCHOR_TRIES = 300       # random poses tried at each scale


def facing(d):
    """Rotation that turns the camera's z axis onto the unit ray d (so a board at R = I faces along d)."""
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z, d)
    if np.linalg.norm(axis) < 1e-12:
        return np.eye(3)
    return rotation(axis, np.arccos(np.clip(z @ d, -1, 1)))


def sample_anchored_pose(rng, args, cam, obj_pts, cell):
    """--coverage, corner cells: put the board corner that faces the image corner close to that image corner.

    The target pixel starts within ANCHOR_REACH px of the margin at the image corner. If no pose passes the checks
    there, the target is pulled toward the principal point step by step (ANCHOR_SCALES), so the board lands as far
    out as the camera model allows (fisheye and double sphere cannot reach beyond 90 degrees, see README 3.4).
    The board faces the camera along the ray to its anchor corner, then gets the usual random tilt and spin.
    Returns (R, t, tilt_deg, corners, scale), or None if no scale works."""
    sx, sy = (-1 if cell[0] == 0 else 1), (-1 if cell[1] == 0 else 1)      # image-corner direction
    qx = 0.0 if sx < 0 else args.width - 1.0
    qy = 0.0 if sy < 0 else args.height - 1.0
    pp = cam.K[:2, 2]
    c = args.cols - 1, args.rows - 1
    outer = [0, c[0], c[1] * args.cols, c[1] * args.cols + c[0]]           # indices of the 4 outer board corners
    center_w = np.array([c[0] / 2 * args.square, c[1] / 2 * args.square, 0.0])
    for scale in ANCHOR_SCALES:
        for _ in range(ANCHOR_TRIES):
            far = np.array([qx - sx * (args.margin + 1 + rng.uniform(0, ANCHOR_REACH)),
                            qy - sy * (args.margin + 1 + rng.uniform(0, ANCHOR_REACH))])
            target = pp + scale * (far - pp)
            d = cam.unproject(target.reshape(1, 2))[0]
            if not np.all(np.isfinite(d)) or d[2] <= 0:
                continue
            d = d / np.linalg.norm(d)
            tilt = np.radians(rng.uniform(*args.tilt))
            phi = rng.uniform(0, 2 * np.pi)
            spin = rng.uniform(-np.pi / 6, np.pi / 6)
            R = facing(d) @ rotation([np.cos(phi), np.sin(phi), 0], tilt) @ rotation([0, 0, 1], spin)
            # anchor the outer board corner that points most toward the image corner (in the camera's x-y)
            v = (obj_pts[outer] - center_w) @ R.T
            k = outer[int(np.argmax(sx * v[:, 0] + sy * v[:, 1]))]
            t = d * rng.uniform(*args.distance) - R @ obj_pts[k]
            img = pose_corners(args, cam, obj_pts, R, t)
            if img is not None:
                return R, t, np.degrees(tilt), img, float(scale)
    return None


def pose_in_cell(rng, args, cam, obj_pts, cell, name):
    """Pose for a --coverage cell (anchored for corner cells), else the default sampler.

    Returns (R, t, tilt_deg, corners, info); info is recorded in ground_truth.json."""
    if cell is not None:
        if cell[0] != 1 and cell[1] != 1:
            got = sample_anchored_pose(rng, args, cam, obj_pts, cell)
            if got is not None:
                return (*got[:4], dict(cell=list(cell), anchor_scale=got[4]))
            print(f"  {name}: no valid anchored pose for image cell {cell}, using the cell sampler")
        try:
            return (*sample_pose(rng, args, cam, obj_pts, cell), dict(cell=list(cell)))
        except RuntimeError:
            print(f"  {name}: no valid pose in image cell {cell}, using the default sampler")
    return (*sample_pose(rng, args, cam, obj_pts), {})


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    cam = make_camera(args)
    obj_pts = np.zeros((args.rows * args.cols, 3))
    obj_pts[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square

    os.makedirs(args.out, exist_ok=True)
    print(f"camera model: {cam.name}")
    print("tracing pixel rays ...")
    rays = pixel_rays(cam, args.width, args.height, args.ss)
    no_ray = np.isnan(rays[..., 0]).mean()
    if no_ray:
        print(f"  {100 * no_ray:.2f}% of sub-samples have no ray (outside the model's valid range)")

    # Effects draw from their own generator, so turning one on does not change the poses.
    fx_rng = np.random.default_rng([args.seed, 1])
    # Harsh lighting has a generator of its own too, so the effects above keep their directions.
    harsh_rng = np.random.default_rng([args.seed, 2])
    grid_w, grid_h = (args.cols - 1) * args.square, (args.rows - 1) * args.square
    vig = vignette_gain(args.width, args.height, args.vignette) if args.vignette > 0 else None

    views = []
    for i in range(args.views):
        light_angle = fx_rng.uniform(0, 2 * np.pi)
        axis = fx_rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        name = f"view_{i:02d}.png"
        cell = COVERAGE_CELLS[i % len(COVERAGE_CELLS)] if args.coverage else None
        R, t, tilt, corners, cell_info = pose_in_cell(rng, args, cam, obj_pts, cell, name)
        if args.motion > 0:
            for _ in range(1000):
                if motion_pose_ok(args, cam, obj_pts, R, t, axis):
                    break
                R, t, tilt, corners, cell_info = pose_in_cell(rng, args, cam, obj_pts, cell, name)
            else:
                raise RuntimeError("no pose keeps the board inside the image during --motion; lower it")
        light_dir = (np.cos(light_angle), np.sin(light_angle)) if args.light_gradient > 0 else None
        # shadow line through a random point of the corner grid, glare centered on a random point of it
        shadow_angle = harsh_rng.uniform(0, 2 * np.pi)
        shadow_pt = harsh_rng.uniform(0, 1, 2) * (grid_w, grid_h)
        glare_pt = harsh_rng.uniform(0, 1, 2) * (grid_w, grid_h)
        harsh, extra = {}, dict(cell_info)
        if args.shadow > 0:
            n = np.array([np.cos(shadow_angle), np.sin(shadow_angle)])
            harsh["shadow"] = (n[0], n[1], float(n @ shadow_pt))
            extra.update(shadow_angle_deg=float(np.degrees(shadow_angle)), shadow_point=shadow_pt.tolist())
        if args.glare > 0:
            harsh["glare"] = tuple(glare_pt)
            extra["glare_center"] = glare_pt.tolist()
        if args.light_gradient > 0:
            extra["light_angle_deg"] = float(np.degrees(light_angle))
        if args.motion > 0:
            steps, smear = motion_steps(args, cam, obj_pts, R, t, axis)
            img = np.zeros((args.height, args.width))
            for s in (np.arange(steps) + 0.5) / steps - 0.5:
                Rd = shake(axis, args.motion, s)
                img += render(rays, Rd @ R, Rd @ t, args, cam.no_ray_value, light_dir, harsh)
            img /= steps
            extra.update(motion_axis=axis.tolist(), motion_steps=steps, motion_smear_px=smear)
        else:
            img = render(rays, R, t, args, cam.no_ray_value, light_dir, harsh)
        if vig is not None:
            img = img * vig
        if args.blur > 0:
            img = cv2.GaussianBlur(img, (0, 0), args.blur)
        if args.exposure != 1:
            img = img * args.exposure
        if args.noise > 0:
            img = img + rng.normal(0, args.noise, img.shape)
        cv2.imwrite(os.path.join(args.out, name), np.clip(np.rint(img), 0, 255).astype(np.uint8))
        views.append(dict(file=name, rvec=cv2.Rodrigues(R)[0].ravel().tolist(), tvec=t.tolist(),
                          tilt_deg=float(tilt), corners=corners.tolist(), **extra))
        depth = (R @ [(args.cols - 1) / 2 * args.square, (args.rows - 1) / 2 * args.square, 0] + t)[2]
        msg = f"  {name}: tilt {tilt:4.1f} deg, board-center depth {depth:.3f} m"
        if cell is not None:
            msg += f", image cell {cell}"
            if "anchor_scale" in extra:
                msg += f" (anchored, target scale {extra['anchor_scale']:.2f})"
        if args.motion > 0:
            msg += f", motion smear {extra['motion_smear_px']:.1f} px in {extra['motion_steps']} renders"
        print(msg)

    truth = dict(model=cam.name, image_size=[args.width, args.height], K=cam.K.tolist(), **cam.truth(),
                 f=args.f, a=args.a, board=dict(cols=args.cols, rows=args.rows, square=args.square),
                 blur=args.blur, noise=args.noise, light_gradient=args.light_gradient, vignette=args.vignette,
                 motion_deg=args.motion, shadow=args.shadow, shadow_soft=args.shadow_soft, glare=args.glare,
                 glare_radius=args.glare_radius, exposure=args.exposure, coverage=args.coverage, seed=args.seed, supersampling=args.ss, views=views)
    with open(os.path.join(args.out, "ground_truth.json"), "w") as fp:
        json.dump(truth, fp, indent=1)
    print(f"wrote {args.views} images and ground_truth.json to {args.out}/")


if __name__ == "__main__":
    main()
