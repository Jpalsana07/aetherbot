"""Perception: FastSAM segmentation -> labeled objects with bearing/distance.

Pipeline per frame:
  1. FastSAM proposes segment masks (class-agnostic "everything" mode).
  2. Each mask is classified by dominant HSV hue (red/yellow/green/blue);
     unsaturated segments (floor, walls) are rejected.
  3. Shape from mask geometry: circularity -> ball, tall bbox -> cylinder,
     else cube.
  4. Ground-plane geometry turns pixels into robot-frame polar coordinates:
     bearing from the horizontal pixel offset, distance by intersecting the
     ray through the mask's bottom pixel with the floor (camera height is
     known) — the standard monocular trick for objects resting on the ground.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights" / "FastSAM-s.pt"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-s.pt"

# OpenCV hue ranges (0..179). Red wraps around 0.
COLOR_BINS = {
    "red": ((0, 10), (165, 179)),
    "yellow": ((18, 34),),
    "green": ((38, 85),),
    "blue": ((95, 135),),
}
DRAW_BGR = {
    "red": (60, 60, 230),
    "yellow": (50, 200, 230),
    "green": (80, 200, 90),
    "blue": (230, 140, 60),
}


@dataclass
class Detection:
    label: str            # e.g. "red_cube"
    color: str
    shape: str
    bearing_deg: float    # + left of robot nose, - right
    distance_m: float     # along the floor, camera to object base
    bbox: tuple           # x0, y0, x1, y1 pixels
    area_frac: float
    mask: np.ndarray = field(repr=False)

    def __str__(self):
        return f"{self.label}: {self.distance_m:.1f}m, bearing {self.bearing_deg:+.0f}°"


class Perceiver:
    def __init__(self, device="cpu", imgsz=416, conf=0.4,
                 fovy_deg=45.0, cam_height=0.19):
        from ultralytics import FastSAM  # deferred: torch import is slow

        WEIGHTS.parent.mkdir(exist_ok=True)
        if not WEIGHTS.exists():
            print(f"downloading FastSAM-s weights -> {WEIGHTS} ...")
            urlretrieve(WEIGHTS_URL, WEIGHTS)
        self.model = FastSAM(str(WEIGHTS))
        self.device = device
        self.imgsz = imgsz
        self.conf = conf
        self.fovy = np.radians(fovy_deg)
        self.cam_height = cam_height
        self.last_ms = 0.0

    def perceive(self, frame_rgb):
        """RGB frame -> list of Detection, sorted nearest first."""
        t0 = time.perf_counter()
        res = self.model(frame_rgb[:, :, ::-1], device=self.device,  # BGR in
                         imgsz=self.imgsz, conf=self.conf, iou=0.9,
                         retina_masks=True, verbose=False)[0]

        h, w = frame_rgb.shape[:2]
        f = (h / 2) / np.tan(self.fovy / 2)   # focal length in pixels
        cx, cy = w / 2, h / 2
        hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)

        dets = []
        if res.masks is not None:
            masks = res.masks.data.cpu().numpy().astype(bool)
            # Largest first, so duplicate suppression keeps the full object.
            for m in sorted(masks, key=lambda m: m.sum(), reverse=True):
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.uint8), (w, h)).astype(bool)
                area = int(m.sum())
                frac = area / (h * w)
                # Lower bound rejects specks. Upper bound is generous (0.6):
                # a nearby object legitimately fills much of the frame, and
                # grey floor/walls are already rejected by saturation.
                if not (0.0008 < frac < 0.6):
                    continue
                color = self._color_of(hsv, m)
                if color is None:
                    continue
                if any((m & d.mask).sum() > 0.5 * min(area, d.mask.sum())
                       for d in dets):             # duplicate segment
                    continue

                ys, xs = np.nonzero(m)
                x0, x1 = int(xs.min()), int(xs.max())
                y0, y1 = int(ys.min()), int(ys.max())
                bearing = -np.degrees(np.arctan2((x0 + x1) / 2 - cx, f))
                drop = y1 - cy                     # px below horizon
                dist = self.cam_height * f / drop if drop > 2 else float("inf")
                shape = self._shape_of(m, x1 - x0 + 1, y1 - y0 + 1)
                dets.append(Detection(f"{color}_{shape}", color, shape,
                                      float(bearing), float(dist),
                                      (x0, y0, x1, y1), frac, m))

        dets.sort(key=lambda d: d.distance_m)
        self.last_ms = (time.perf_counter() - t0) * 1000
        return dets

    @staticmethod
    def _color_of(hsv, mask):
        px = hsv[mask]
        if len(px) > 4000:                        # sample for speed
            px = px[:: len(px) // 4000]
        if np.median(px[:, 1]) < 70 or np.median(px[:, 2]) < 40:
            return None                           # grey/dark: floor, walls
        hues = px[:, 0]
        best, best_n = None, 0
        for color, ranges in COLOR_BINS.items():
            n = sum(int(((hues >= lo) & (hues <= hi)).sum()) for lo, hi in ranges)
            if n > best_n:
                best, best_n = color, n
        return best if best_n > 0.4 * len(hues) else None

    @staticmethod
    def _shape_of(mask, bw, bh):
        cnts, _ = cv2.findContours(mask.astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        a, p = cv2.contourArea(c), cv2.arcLength(c, True)
        circularity = 4 * np.pi * a / (p * p) if p > 0 else 0
        if circularity > 0.82:
            return "ball"
        if bh / max(bw, 1) > 1.15:
            return "cylinder"
        return "cube"

    @staticmethod
    def annotate(frame_bgr, dets):
        """Draw contours + labels on a BGR frame (in place) and return it."""
        for d in dets:
            bgr = DRAW_BGR[d.color]
            cnts, _ = cv2.findContours(d.mask.astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(frame_bgr, cnts, -1, bgr, 2)
            x0, y0 = d.bbox[0], d.bbox[1]
            cv2.putText(frame_bgr, f"{d.label} {d.distance_m:.1f}m {d.bearing_deg:+.0f}",
                        (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, bgr, 1, cv2.LINE_AA)
        return frame_bgr
