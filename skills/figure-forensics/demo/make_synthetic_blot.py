"""Draw demo/synthetic_blot.png: six synthetic lanes; lane 2 copied to lane 5, lane 3 mirrored into lane 6.

Rerun only to change the demo: python skills/figure-forensics/demo/make_synthetic_blot.py
"""
from pathlib import Path

import numpy as np
from PIL import Image

rng = np.random.default_rng(7)
H, W, LANE = 140, 420, 70
y, x = np.mgrid[0:H, 0:W]
img = np.full((H, W), 200.0)  # under page white (>= 250), which the scan skips
for i in range(6):
    cx, cy = LANE * i + 35, 70 + rng.integers(-6, 7)
    depth, width = rng.uniform(80, 170), rng.uniform(14, 20)
    img -= depth * np.exp(-((x - cx) / width) ** 4 - ((y - cy) / 7) ** 2)
img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)

lane = lambda i: (slice(40, 100), slice(LANE * i + 10, LANE * i + 60))  # noqa: E731
img[lane(4)] = img[lane(1)]
img[lane(5)] = img[lane(2)][:, ::-1]
Image.fromarray(img).save(Path(__file__).resolve().parent / "synthetic_blot.png")
