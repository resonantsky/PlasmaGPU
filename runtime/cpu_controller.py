from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    import mpmath as mp
    _HAS_MPMATH = True
except ImportError:
    _HAS_MPMATH = False


@dataclass
class CameraState:
    """Viewport state in complex coordinates (center + zoom scale)."""

    center_re: float = -0.5
    center_im: float = 0.0
    scale: float = 3.0  # Full viewport width in complex plane units
    aspect_ratio: float = 16.0 / 9.0
    max_iterations: int = 512

    # Smooth motion tracking for predictive prefetching
    vel_center_re: float = 0.0
    vel_center_im: float = 0.0
    zoom_rate: float = 0.0  # Multiplicative zoom per second (e.g. 0.5 = zoom in)
    last_update_ts: float = field(default_factory=time.perf_counter)

    def bounds(self) -> Tuple[float, float, float, float]:
        """Return (x_min, x_max, y_min, y_max) for current viewport."""
        half_w = 0.5 * self.scale
        half_h = half_w / max(self.aspect_ratio, 1e-9)
        return (
            self.center_re - half_w,
            self.center_re + half_w,
            self.center_im - half_h,
            self.center_im + half_h,
        )

    def update_motion(self, new_center_re: float, new_center_im: float, new_scale: float) -> None:
        now = time.perf_counter()
        dt = max(now - self.last_update_ts, 1e-6)

        self.vel_center_re = (new_center_re - self.center_re) / dt
        self.vel_center_im = (new_center_im - self.center_im) / dt
        if self.scale > 0.0 and new_scale > 0.0:
            self.zoom_rate = math.log(new_scale / self.scale) / dt

        self.center_re = new_center_re
        self.center_im = new_center_im
        self.scale = new_scale
        self.last_update_ts = now

    def predict_camera(self, lookahead_sec: float = 0.15) -> "CameraState":
        """Predict near-future camera pose for background prefetching."""
        pred_re = self.center_re + self.vel_center_re * lookahead_sec
        pred_im = self.center_im + self.vel_center_im * lookahead_sec
        pred_scale = self.scale * math.exp(self.zoom_rate * lookahead_sec)
        return CameraState(
            center_re=pred_re,
            center_im=pred_im,
            scale=pred_scale,
            aspect_ratio=self.aspect_ratio,
            max_iterations=self.max_iterations,
        )


@dataclass
class ReferenceOrbit:
    """High-precision reference orbit Z_0 .. Z_{N-1} plus per-pixel delta_c."""

    anchor_re: float
    anchor_im: float
    max_iterations: int
    dps: int
    z_re: np.ndarray        # shape (N,), float64 for GPU upload
    z_im: np.ndarray        # shape (N,), float64 for GPU upload
    delta_c_re: np.ndarray  # shape (H, W), float64 relative to anchor
    delta_c_im: np.ndarray  # shape (H, W), float64 relative to anchor
    compute_time_ms: float = 0.0


@dataclass
class LayerPlan:
    """Coarse-to-fine scheduling plan for a frame."""

    coarse_width: int
    coarse_height: int
    coarse_max_iter: int
    full_max_iter: int
    active_mask: Optional[np.ndarray] = None   # shape (H, W), uint8: 1=refine, 0=skip
    glitch_mask: Optional[np.ndarray] = None   # shape (H, W), uint8: 1=needs rebase


class CPUOrchestrator:
    """
    CPU-side coordinator for deep-zoom perturbation, coarse-to-fine layering,
    glitch rebasing, and predictive camera prefetching.
    """

    def __init__(
        self,
        width: int,
        height: int,
        base_dps: int = 40,
        coarse_divisor: int = 4,
        coarse_iter_ratio: float = 0.25,
    ):
        self.width = int(width)
        self.height = int(height)
        self.base_dps = int(base_dps)
        self.coarse_divisor = max(1, int(coarse_divisor))
        self.coarse_iter_ratio = float(coarse_iter_ratio)

        self._orbit_cache: Dict[Tuple[float, float, int], ReferenceOrbit] = {}
        self._max_cache_entries = 8

    def resize(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self._orbit_cache.clear()

    @staticmethod
    def recommended_dps(scale: float, base_dps: int = 40) -> int:
        """Choose decimal precision digits based on zoom depth."""
        if scale <= 0.0 or scale >= 1.0:
            return base_dps
        zoom_depth = -math.log10(scale)
        # Keep ~24 guard digits beyond current zoom depth
        return max(base_dps, int(math.ceil(zoom_depth)) + 24)

    def compute_delta_c_grid(
        self,
        camera: CameraState,
        anchor_re: float,
        anchor_im: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute pixel offsets delta_c = c_pixel - anchor in high precision
        when mpmath is available, then cast deltas to float64 for the GPU.
        """
        x_min, x_max, y_min, y_max = camera.bounds()
        w, h = self.width, self.height

        if not _HAS_MPMATH:
            xs = np.linspace(x_min, x_max, w, dtype=np.float64) - np.float64(anchor_re)
            ys = np.linspace(y_min, y_max, h, dtype=np.float64) - np.float64(anchor_im)
            d_re, d_im = np.meshgrid(xs, ys, indexing="xy")
            return d_re.astype(np.float64), d_im.astype(np.float64)

        dps = self.recommended_dps(camera.scale, self.base_dps)
        mp.mp.dps = dps

        anc_r = mp.mpf(repr(anchor_re))
        anc_i = mp.mpf(repr(anchor_im))
        xmin_mp = mp.mpf(repr(x_min))
        xmax_mp = mp.mpf(repr(x_max))
        ymin_mp = mp.mpf(repr(y_min))
        ymax_mp = mp.mpf(repr(y_max))

        dx = (xmax_mp - xmin_mp) / max(w - 1, 1)
        dy = (ymax_mp - ymin_mp) / max(h - 1, 1)

        row_deltas = np.empty(h, dtype=np.float64)
        for j in range(h):
            y_val = ymin_mp + j * dy
            row_deltas[j] = float(y_val - anc_i)

        col_deltas = np.empty(w, dtype=np.float64)
        for i in range(w):
            x_val = xmin_mp + i * dx
            col_deltas[i] = float(x_val - anc_r)

        d_re, d_im = np.meshgrid(col_deltas, row_deltas, indexing="xy")
        return d_re, d_im

    def build_reference_orbit(
        self,
        camera: CameraState,
        anchor_re: Optional[float] = None,
        anchor_im: Optional[float] = None,
        escape_radius2: float = 1e6,
    ) -> ReferenceOrbit:
        """
        Compute a high-precision Mandelbrot reference orbit Z_{n+1} = Z_n^2 + C_ref.
        Larger escape_radius2 helps keep reference orbits valid longer before escaping.
        """
        t0 = time.perf_counter()
        c_re = camera.center_re if anchor_re is None else anchor_re
        c_im = camera.center_im if anchor_im is None else anchor_im
        max_iter = max(1, int(camera.max_iterations))

        dps = self.recommended_dps(camera.scale, self.base_dps)
        cache_key = (round(c_re, 15), round(c_im, 15), max_iter)
        if cache_key in self._orbit_cache and self._orbit_cache[cache_key].dps >= dps:
            cached = self._orbit_cache[cache_key]
            d_re, d_im = self.compute_delta_c_grid(camera, cached.anchor_re, cached.anchor_im)
            return ReferenceOrbit(
                anchor_re=cached.anchor_re,
                anchor_im=cached.anchor_im,
                max_iterations=cached.max_iterations,
                dps=cached.dps,
                z_re=cached.z_re,
                z_im=cached.z_im,
                delta_c_re=d_re,
                delta_c_im=d_im,
                compute_time_ms=0.0,
            )

        z_re_arr = np.zeros(max_iter, dtype=np.float64)
        z_im_arr = np.zeros(max_iter, dtype=np.float64)

        if _HAS_MPMATH:
            mp.mp.dps = dps
            cr = mp.mpf(repr(c_re))
            ci = mp.mpf(repr(c_im))
            zr = mp.mpf(0)
            zi = mp.mpf(0)
            esc2 = mp.mpf(escape_radius2)

            for n in range(max_iter):
                z_re_arr[n] = float(zr)
                z_im_arr[n] = float(zi)
                zr2 = zr * zr
                zi2 = zi * zi
                if zr2 + zi2 > esc2:
                    # Fill remaining slots with last value to avoid uninitialized tail
                    if n + 1 < max_iter:
                        z_re_arr[n + 1 :] = float(zr)
                        z_im_arr[n + 1 :] = float(zi)
                    break
                new_zr = zr2 - zi2 + cr
                new_zi = mp.mpf(2) * zr * zi + ci
                zr, zi = new_zr, new_zi
        else:
            zr = 0.0
            zi = 0.0
            for n in range(max_iter):
                z_re_arr[n] = zr
                z_im_arr[n] = zi
                zr2 = zr * zr
                zi2 = zi * zi
                if zr2 + zi2 > escape_radius2:
                    if n + 1 < max_iter:
                        z_re_arr[n + 1 :] = zr
                        z_im_arr[n + 1 :] = zi
                    break
                new_zr = zr2 - zi2 + c_re
                new_zi = 2.0 * zr * zi + c_im
                zr, zi = new_zr, new_zi

        d_re, d_im = self.compute_delta_c_grid(camera, c_re, c_im)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        orbit = ReferenceOrbit(
            anchor_re=c_re,
            anchor_im=c_im,
            max_iterations=max_iter,
            dps=dps,
            z_re=z_re_arr,
            z_im=z_im_arr,
            delta_c_re=d_re,
            delta_c_im=d_im,
            compute_time_ms=elapsed_ms,
        )

        if len(self._orbit_cache) >= self._max_cache_entries:
            oldest_key = next(iter(self._orbit_cache))
            del self._orbit_cache[oldest_key]
        self._orbit_cache[cache_key] = orbit
        return orbit

    def plan_coarse_to_fine_layers(self, camera: CameraState) -> LayerPlan:
        """Create coarse probe dimensions and iteration budget for layered rendering."""
        cw = max(1, self.width // self.coarse_divisor)
        ch = max(1, self.height // self.coarse_divisor)
        coarse_iters = max(16, int(camera.max_iterations * self.coarse_iter_ratio))
        return LayerPlan(
            coarse_width=cw,
            coarse_height=ch,
            coarse_max_iter=min(coarse_iters, camera.max_iterations),
            full_max_iter=camera.max_iterations,
        )

    def build_active_mask_from_coarse(
        self,
        coarse_escape: np.ndarray,
        gradient_threshold: float = 0.02,
        dilate_px: int = 2,
    ) -> np.ndarray:
        """
        Upsample a coarse escape map (shape coarse_H x coarse_W) to full resolution
        and mark boundary/high-gradient regions as active (1), skipping flat tiles (0).
        """
        # Nearest-neighbor upsample to full resolution
        scale_y = math.ceil(self.height / coarse_escape.shape[0])
        scale_x = math.ceil(self.width / coarse_escape.shape[1])
        up = np.repeat(np.repeat(coarse_escape, scale_y, axis=0), scale_x, axis=1)
        up = up[: self.height, : self.width].astype(np.float32)

        gy, gx = np.gradient(up)
        grad_mag = np.hypot(gx, gy)
        mask = (grad_mag >= gradient_threshold).astype(np.uint8)

        if dilate_px > 0 and np.any(mask):
            # Simple box dilation via max pooling over shifted slices
            dilated = mask.copy()
            for dy in range(-dilate_px, dilate_px + 1):
                for dx in range(-dilate_px, dilate_px + 1):
                    if dy == 0 and dx == 0:
                        continue
                    y0_src = max(0, -dy)
                    y1_src = min(self.height, self.height - dy)
                    x0_src = max(0, -dx)
                    x1_src = min(self.width, self.width - dx)

                    y0_dst = max(0, dy)
                    y1_dst = min(self.height, self.height + dy)
                    x0_dst = max(0, dx)
                    x1_dst = min(self.width, self.width + dx)

                    dilated[y0_dst:y1_dst, x0_dst:x1_dst] = np.maximum(
                        dilated[y0_dst:y1_dst, x0_dst:x1_dst],
                        mask[y0_src:y1_src, x0_src:x1_src],
                    )
            mask = dilated

        return mask

    def find_secondary_anchor(
        self,
        camera: CameraState,
        glitch_mask: np.ndarray,
    ) -> Optional[Tuple[float, float]]:
        """
        Pick the centroid of glitched pixels as a secondary reference anchor
        for a targeted rebasing pass.
        """
        ys, xs = np.nonzero(glitch_mask)
        if len(xs) == 0:
            return None

        mean_x = float(np.mean(xs)) / max(self.width - 1, 1)
        mean_y = float(np.mean(ys)) / max(self.height - 1, 1)

        x_min, x_max, y_min, y_max = camera.bounds()
        anchor_re = x_min + mean_x * (x_max - x_min)
        anchor_im = y_min + mean_y * (y_max - y_min)
        return anchor_re, anchor_im

    def prefetch_ahead(
        self,
        camera: CameraState,
        lookahead_sec: float = 0.15,
        on_ready: Optional[Callable[[ReferenceOrbit], None]] = None,
    ) -> ReferenceOrbit:
        """
        Compute a predicted future reference orbit into cache.
        Hook this into a worker thread or background queue when animating zoom/pan.
        """
        pred_cam = camera.predict_camera(lookahead_sec=lookahead_sec)
        orbit = self.build_reference_orbit(pred_cam)
        if on_ready is not None:
            on_ready(orbit)
        return orbit