"""
Random packing of equal-area fibers with circular, elliptical or dumbbell
cross-sections.

Every shape is defined by its *equivalent radius* r: whatever the shape, each
fiber has cross-section area pi*r^2. Packings made with the same `fiber_radius`,
`target_phi` and `domain_size` therefore have the same area per fiber, the same
number of fibers and the same volume fraction; only the geometry differs.

Strategy (same idea as fiber_generator.py, plus fiber rotation)
---------------------------------------------------------------
1. The number of fibers is fixed by the requested area and volume fraction.
2. RSA seeds that many shrunken fibers at random positions and angles.
3. Fibers grow in small steps up to their final size. After each step,
   overlapping fibers are translated and rotated apart.

The domain is always periodic.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _axis(theta):
    return np.stack([np.cos(theta), np.sin(theta)], axis=-1)


# ---------------------------------------------------------------------- #
# Shapes. All dimensions are for unit equivalent radius (area = pi).
#
# contacts(r, ti, tj, s, gap) takes M candidate pairs, where r = c_j - c_i, ti/tj
# are the fiber angles, s is the equivalent radius and gap is the minimum allowed
# distance between surfaces. It returns, per pair of surfaces closer than gap:
#   k            index of the pair (a pair may have several contacts)
#   depth        gap minus surface distance (> 0; exceeds gap if overlapping)
#   n            unit normal pointing from i to j
#   arm_i, arm_j contact point relative to each fiber center
# ---------------------------------------------------------------------- #
class Ellipse:
    """Ellipse with the given aspect ratio (major / minor axis)."""

    name = "ellipse"

    def __init__(self, aspect_ratio: float = 2.0):
        if aspect_ratio < 1:
            raise ValueError("aspect_ratio must be >= 1")
        self.a = np.sqrt(aspect_ratio)  # semi-major; a * b = 1
        self.b = 1.0 / self.a           # semi-minor
        self.bounding_radius = self.a

    def outline(self, n: int = 100) -> np.ndarray:
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return np.column_stack([self.a * np.cos(t), self.b * np.sin(t)])

    def _matrix(self, theta, s):
        """Independent entries (xx, xy, yy) of R diag(a^2, b^2) R^T."""
        c, d = np.cos(theta), np.sin(theta)
        a2, b2 = (self.a * s) ** 2, (self.b * s) ** 2
        return np.stack([a2 * c * c + b2 * d * d, (a2 - b2) * c * d,
                         a2 * d * d + b2 * c * c], axis=-1)

    @staticmethod
    def _apply(m, v):
        return np.stack([m[:, 0] * v[:, 0] + m[:, 1] * v[:, 1],
                         m[:, 1] * v[:, 0] + m[:, 2] * v[:, 1]], axis=-1)

    @staticmethod
    def _solve(m, v):
        det = m[:, 0] * m[:, 2] - m[:, 1] ** 2
        return np.stack([m[:, 2] * v[:, 0] - m[:, 1] * v[:, 1],
                         m[:, 0] * v[:, 1] - m[:, 1] * v[:, 0]], axis=-1) / det[:, None]

    def contacts(self, r, ti, tj, s, gap=0.0):
        # Perram-Wertheim contact function: mu is the factor by which both
        # ellipses must be scaled to be exactly tangent (mu < 1 <=> overlap).
        A, B = self._matrix(ti, s), self._matrix(tj, s)
        lo, hi = np.zeros(len(r)), np.ones(len(r))
        for _ in range(28):  # bisect the derivative, which decreases with lam
            lam = 0.5 * (lo + hi)
            g = self._solve((1 - lam)[:, None] * A + lam[:, None] * B, r)
            slope = ((1 - lam) ** 2 * np.sum(g * self._apply(A, g), axis=1)
                     - lam ** 2 * np.sum(g * self._apply(B, g), axis=1))
            lo, hi = np.where(slope > 0, lam, lo), np.where(slope > 0, hi, lam)
        lam = 0.5 * (lo + hi)
        g = self._solve((1 - lam)[:, None] * A + lam[:, None] * B, r)
        mu = np.sqrt(lam * (1 - lam) * np.sum(r * g, axis=1))

        n = g / np.maximum(np.linalg.norm(g, axis=1), 1e-300)[:, None]
        depth = gap + (1 / np.maximum(mu, 1e-9) - 1) * np.sum(r * n, axis=1)
        arm_i = (1 - lam)[:, None] * self._apply(A, g)
        apart = np.flatnonzero(mu >= 1)
        if gap > 0 and len(apart):
            dist, n[apart], arm_i[apart] = self._distance(r[apart], A[apart], B[apart], n[apart])
            depth[apart] = gap - dist
            k = np.flatnonzero(depth > 0)
        else:
            k = np.flatnonzero(mu < 1)
        return k, depth[k], n[k], arm_i[k], arm_i[k] - r[k]

    def _distance(self, r, A, B, n):
        """Surface distance of separated ellipses, its direction, and the midpoint
        of the closest points. n must be the normal of a separating line.

        The distance is the largest width of an empty strip between the ellipses,
        maximized here by bisection over the strip's direction.
        """
        def strip(n):
            An, Bn = self._apply(A, n), self._apply(B, n)
            p = An / np.sqrt(np.sum(n * An, axis=1))[:, None]      # farthest point of i
            q = r - Bn / np.sqrt(np.sum(n * Bn, axis=1))[:, None]  # nearest point of j
            return p, q, np.sum(n * (q - p), axis=1), _cross(n, q - p)

        base = np.arctan2(n[:, 1], n[:, 0])
        sign = np.where(strip(n)[3] < 0, -1.0, 1.0)
        lo, hi = np.zeros(len(r)), np.full(len(r), np.pi / 2)
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            _, _, width, slope = strip(_axis(base + sign * mid))
            rising = (width > 0) & (sign * slope > 0)
            lo, hi = np.where(rising, mid, lo), np.where(rising, hi, mid)
        n = _axis(base + sign * lo)
        p, q, width, _ = strip(n)
        return width, n, (p + q) / 2


class Circle(Ellipse):
    name = "circle"

    def __init__(self):
        super().__init__(1.0)


class Dumbbell:
    """Two circular lobes blending smoothly into a narrower waist.

    Each side of the waist is a concave arc tangent to both lobes, as in the
    cross-section of dumbbell / dog-bone textile fibers.

    Parameters
    ----------
    separation : distance between lobe centers / lobe diameter
    neck : waist width / lobe diameter (0 < neck < 1)
    """

    name = "dumbbell"

    def __init__(self, separation: float = 1.1, neck: float = 0.6):
        if separation <= 0 or not 0 < neck < 1 or separation**2 + neck**2 <= 1:
            raise ValueError("need 0 < neck < 1 and separation^2 + neck^2 > 1")
        # For unit lobe radius: waist arcs have radius rho and centers (0, +-h).
        d, w = separation, neck
        rho = (d * d + w * w - 1) / (2 * (1 - w))
        h = w + rho
        # Rhombus through lobe and arc centers, minus the arc sectors, plus the
        # parts of the lobes outside the rhombus.
        area = (2 * d * h - 2 * rho**2 * np.arctan2(d, h)
                + 2 * (np.pi - np.arctan2(h, d)))
        self.R = np.sqrt(np.pi / area)  # lobe radius
        self.d = d * self.R             # lobe centers at x = -d, +d
        self.w = w * self.R             # half-width of the waist
        self.rho = rho * self.R         # radius of the concave waist arcs
        self.h = h * self.R             # arc centers at y = -h, +h
        self.bounding_radius = self.d + self.R

    def outline(self, n: int = 100) -> np.ndarray:
        beta, alpha = np.arctan2(self.h, self.d), np.arctan2(self.d, self.h)
        m = n // 4
        t = np.linspace(beta - np.pi, np.pi - beta, n // 2 - m)
        lobe = self.R * _axis(t) + [self.d, 0]
        t = np.linspace(alpha, -alpha, m + 2)[1:-1] - np.pi / 2
        waist = self.rho * _axis(t) + [0, self.h]
        half = np.vstack([lobe, waist])
        return np.vstack([half, -half])

    def _lobe_on_waist(self, q, u, s, gap):
        """Lobes centered at q against the waist of fibers at the origin with
        axis u. Returns pair index, depth and normal from the waist to the lobe.
        """
        v = np.stack([-u[:, 1], u[:, 0]], axis=-1)
        x, y = np.sum(q * u, axis=1), np.sum(q * v, axis=1)
        side = np.where(y < 0, -1.0, 1.0)
        to_arc = self.h * s - np.abs(y)  # distance from q to the arc center, in y
        dist = np.hypot(x, to_arc)
        depth = gap + self.R * s - (self.rho * s - dist)
        # The arc is the nearest boundary only between its two tangent points;
        # elsewhere the lobe-lobe test applies.
        k = np.flatnonzero((np.abs(x) * self.h < to_arc * self.d) & (depth > 0))
        n = (-x[k, None] * u[k] + (side * to_arc)[k, None] * v[k])
        return k, depth[k], n / np.maximum(dist[k], 1e-300)[:, None]

    def contacts(self, r, ti, tj, s, gap=0.0):
        # The waist is concave, so two dumbbells can only touch at a lobe:
        # lobe-lobe and lobe-waist contacts are sufficient.
        R, d = self.R * s, self.d * s
        ui, uj = _axis(ti), _axis(tj)
        out = []
        for a in (-d, d):
            lobe_i, lobe_j = a * ui, r + a * uj
            for b in (-d, d):
                v = r + b * uj - lobe_i
                dist = np.linalg.norm(v, axis=1)
                k = np.flatnonzero(dist < 2 * R + gap)
                n = v[k] / np.maximum(dist[k], 1e-300)[:, None]
                arm_i = lobe_i[k] + v[k] / 2
                out.append((k, 2 * R + gap - dist[k], n, arm_i, arm_i - r[k]))
            k, depth, n = self._lobe_on_waist(lobe_i - r, uj, s, gap)
            arm_i = lobe_i[k] - (R - (depth - gap) / 2)[:, None] * n
            out.append((k, depth, -n, arm_i, arm_i - r[k]))
            k, depth, n = self._lobe_on_waist(lobe_j, ui, s, gap)
            arm_i = lobe_j[k] - (R - (depth - gap) / 2)[:, None] * n
            out.append((k, depth, n, arm_i, arm_i - r[k]))

        # Crossed waists: with long fibers this can happen with no lobe
        # touching, so test explicitly.
        den = _cross(ui, uj)
        den = np.where(np.abs(den) < 1e-14, 1e-14, den)
        k = np.flatnonzero((np.abs(_cross(r, uj) / den) < d)
                           & (np.abs(_cross(r, ui) / den) < d))
        dist = np.linalg.norm(r[k], axis=1)
        n = np.where(dist[:, None] > 1e-12, r[k] / np.maximum(dist, 1e-12)[:, None], [1.0, 0.0])
        out.append((k, np.full(len(k), R + self.w * s + gap), n, r[k] / 2, -r[k] / 2))
        return tuple(np.concatenate(x) for x in zip(*out))


SHAPES = {"circle": Circle, "ellipse": Ellipse, "dumbbell": Dumbbell}


# ---------------------------------------------------------------------- #
# Packing
# ---------------------------------------------------------------------- #
@dataclass
class ShapedPacking:
    """Result container. `fiber_radius` is the equivalent radius."""

    shape: Ellipse | Dumbbell
    centers: np.ndarray      # (N, 2)
    angles: np.ndarray       # (N,) orientation of the long axis [rad]
    fiber_radius: float      # achieved equivalent radius
    domain_size: np.ndarray  # (2,)
    converged: bool          # reached the requested size without overlaps
    min_gap: float = 0.0     # enforced minimum distance between surfaces

    @property
    def fiber_area(self) -> float:
        return np.pi * self.fiber_radius**2

    @property
    def volume_fraction(self) -> float:
        return len(self.centers) * self.fiber_area / float(np.prod(self.domain_size))

    def outlines(self, n: int = 100) -> np.ndarray:
        """(N, n, 2) boundary points of every fiber, not wrapped at the edges."""
        p = self.shape.outline(n) * self.fiber_radius
        u = _axis(self.angles)
        v = np.stack([-u[:, 1], u[:, 0]], axis=-1)
        return (self.centers[:, None] + p[None, :, :1] * u[:, None]
                + p[None, :, 1:] * v[:, None])


class ShapedFiberGenerator:
    """
    Parameters
    ----------
    shape : Circle, Ellipse or Dumbbell instance, or its name for the defaults
    fiber_radius : final equivalent radius; every fiber has area pi*r^2
    domain_size, seed : as in FiberGenerator
    min_gap : minimum distance between the surfaces of any two fibers, in the
        same length units as fiber_radius (0 = fibers may touch)
    """

    def __init__(self, shape="circle", fiber_radius=0.02, domain_size=(1.0, 1.0), seed=None,
                 min_gap=0.0):
        self.shape = SHAPES[shape]() if isinstance(shape, str) else shape
        self.fiber_radius = float(fiber_radius)
        self.domain_size = np.asarray(domain_size, dtype=float)
        self.rng = np.random.default_rng(seed)
        self.min_gap = float(min_gap)
        if self.min_gap < 0:
            raise ValueError("min_gap must be >= 0")
        if 2 * self._reach(self.fiber_radius) > self.domain_size.min():
            raise ValueError("fibers are too large for this periodic domain")
        self.centers = np.empty((0, 2))
        self.angles = np.empty(0)
        # Squared radius of gyration sets how readily a fiber rotates.
        p = self.shape.outline(2000)
        q = np.roll(p, -1, axis=0)
        c = _cross(p, q)
        self._gyr2 = np.sum(c * np.sum(p * p + p * q + q * q, axis=1)) / (6 * np.sum(c))

    def _reach(self, s):
        """Center distance beyond which two fibers cannot interact."""
        return 2 * self.shape.bounding_radius * s + self.min_gap

    def _min_image(self, r):
        return r - self.domain_size * np.round(r / self.domain_size)

    def _seed(self, n, s, max_attempts):
        """RSA: place n non-overlapping fibers of equivalent radius s."""
        centers, angles = np.empty((n, 2)), np.empty(n)
        placed = 0
        for _ in range(max_attempts):
            if placed == n:
                break
            c, t = self.rng.uniform(0, self.domain_size), self.rng.uniform(0, np.pi)
            r = self._min_image(centers[:placed] - c)
            near = np.sum(r * r, axis=1) < self._reach(s) ** 2
            if near.any():
                tj = angles[:placed][near]
                if len(self.shape.contacts(r[near], np.full(len(tj), t), tj, s,
                                           self.min_gap)[0]):
                    continue
            centers[placed], angles[placed] = c, t
            placed += 1
        if placed < n:
            raise RuntimeError(f"RSA placed {placed}/{n} fibers; lower seed_phi or min_gap")
        self.centers, self.angles = centers, angles

    def _relax(self, s, max_iter, damping):
        """Translate and rotate fibers of radius s until all gaps are respected."""
        n = len(self.centers)
        reach = self._reach(s)
        skin = 0.5 * s
        gyr2 = self._gyr2 * s * s
        x_list = None
        for _ in range(max_iter):
            if x_list is None or np.max(np.sum((self.centers - x_list) ** 2, axis=1)) > (skin / 2) ** 2:
                self.centers = np.mod(self.centers, self.domain_size)
                x_list = self.centers.copy()
                r = self._min_image(x_list[None] - x_list[:, None])
                i, j = np.nonzero(np.triu(np.sum(r * r, axis=2) < (reach + skin) ** 2, k=1))
            r = self._min_image(self.centers[j] - self.centers[i])
            near = np.flatnonzero(np.sum(r * r, axis=1) < reach**2)
            k, depth, nrm, arm_i, arm_j = self.shape.contacts(
                r[near], self.angles[i[near]], self.angles[j[near]], s, self.min_gap)
            if len(k) == 0:
                return True
            ci, cj = i[near][k], j[near][k]
            # Split each correction between translation and rotation. The tiny
            # extra gap lets the loop finish with strictly zero overlap.
            ti, tj = _cross(arm_i, nrm), _cross(arm_j, nrm)
            push = damping * (depth + 1e-4 * s) / (2 + (ti**2 + tj**2) / gyr2)
            for axis in (0, 1):
                self.centers[:, axis] += (np.bincount(cj, push * nrm[:, axis], n)
                                          - np.bincount(ci, push * nrm[:, axis], n))
            self.angles += (np.bincount(cj, push * tj, n) - np.bincount(ci, push * ti, n)) / gyr2
        return False

    def pack(self, target_phi=0.70, seed_phi=0.30, growth=0.02, max_iter=4000,
             damping=0.5, min_growth=1e-4, max_attempts=300000, verbose=True) -> ShapedPacking:
        """Pack fibers of the requested area up to `target_phi`.

        The fiber count is rounded to an integer, so the achieved fraction can
        differ from target_phi by up to half a fiber. If the packing jams first,
        the result has smaller fibers and `converged=False`.
        """
        if not 0 < target_phi < 1:
            raise ValueError("target_phi must be between 0 and 1")
        area = np.pi * self.fiber_radius**2
        n = max(1, round(target_phi * float(np.prod(self.domain_size)) / area))
        s = self.fiber_radius * min(1.0, np.sqrt(seed_phi / target_phi))
        self._seed(n, s, max_attempts)

        while s < self.fiber_radius and growth >= min_growth:
            s_new = min(s * (1 + growth), self.fiber_radius)
            saved = self.centers.copy(), self.angles.copy()
            if self._relax(s_new, max_iter, damping):
                s = s_new
            else:  # jammed: go back to the last valid state, take smaller steps
                self.centers, self.angles = saved
                growth /= 2
        result = ShapedPacking(self.shape, np.mod(self.centers, self.domain_size),
                               np.mod(self.angles, np.pi), s, self.domain_size.copy(),
                               s == self.fiber_radius, self.min_gap)
        if verbose:
            print(f"{self.shape.name:9s} N={n}  fiber area={result.fiber_area:.6e}  "
                  f"V_f={result.volume_fraction:.4f}  converged={result.converged}")
        return result


def plot(packing: ShapedPacking, ax=None, title=None):
    """Plot a packing, repeating fibers that cross the periodic boundary."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    L = packing.domain_size
    colors = plt.cm.tab10(np.arange(len(packing.centers)) % 10)
    for pts, color in zip(packing.outlines(), colors):
        for dx in (-L[0], 0, L[0]):
            for dy in (-L[1], 0, L[1]):
                p = pts + [dx, dy]
                if np.all(p.max(axis=0) > 0) and np.all(p.min(axis=0) < L):
                    ax.fill(*p.T, facecolor=color, edgecolor="k", lw=0.4, alpha=0.85)
    ax.set(xlim=(0, L[0]), ylim=(0, L[1]), aspect="equal", xlabel="x", ylabel="y")
    ax.set_title(title or f"{packing.shape.name}: N={len(packing.centers)}, "
                          f"V_f={packing.volume_fraction:.4f}")
    return ax


def main():
    ap = argparse.ArgumentParser(description="Pack equal-area fibers of different shapes.")
    ap.add_argument("--shape", choices=[*SHAPES, "all"], default="all")
    ap.add_argument("--radius", type=float, default=0.02, help="equivalent radius (area = pi*r^2)")
    ap.add_argument("--phi", type=float, default=0.70, help="target volume fraction")
    ap.add_argument("--aspect", type=float, default=2.0, help="ellipse: major/minor axis")
    ap.add_argument("--separation", type=float, default=1.1,
                    help="dumbbell: lobe center distance / lobe diameter")
    ap.add_argument("--neck", type=float, default=0.6, help="dumbbell: waist width / lobe diameter")
    ap.add_argument("--gap", type=float, default=0.0,
                    help="minimum distance between fiber surfaces")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default="shaped_packing.png")
    args = ap.parse_args()

    shapes = {"circle": Circle(), "ellipse": Ellipse(args.aspect),
              "dumbbell": Dumbbell(args.separation, args.neck)}
    names = list(shapes) if args.shape == "all" else [args.shape]
    fig, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 6), squeeze=False)
    for name, ax in zip(names, axes[0]):
        gen = ShapedFiberGenerator(shapes[name], args.radius, seed=args.seed, min_gap=args.gap)
        plot(gen.pack(args.phi), ax=ax)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
