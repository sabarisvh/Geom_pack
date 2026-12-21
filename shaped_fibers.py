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
# contacts(r, ti, tj, s) takes M candidate pairs, where r = c_j - c_i, ti/tj are
# the fiber angles and s is the equivalent radius. It returns, per overlap:
#   k            index of the pair (a pair may have several contacts)
#   depth        penetration depth (> 0)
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

    def contacts(self, r, ti, tj, s):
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

        k = np.flatnonzero(mu < 1)
        r, g, lam, mu = r[k], g[k], lam[k], np.maximum(mu[k], 1e-9)
        n = g / np.maximum(np.linalg.norm(g, axis=1), 1e-300)[:, None]
        depth = (1 / mu - 1) * np.sum(r * n, axis=1)
        arm_i = (1 - lam)[:, None] * self._apply(A[k], g)
        return k, depth, n, arm_i, arm_i - r


class Circle(Ellipse):
    name = "circle"

    def __init__(self):
        super().__init__(1.0)


class Dumbbell:
    """Two circular lobes joined by a straight, thinner neck.

    Parameters
    ----------
    separation : distance between lobe centers / lobe diameter (>= 1)
    neck : neck width / lobe diameter (0 < neck < 1)
    """

    name = "dumbbell"

    def __init__(self, separation: float = 1.5, neck: float = 0.4):
        if separation < 1 or not 0 < neck < 1:
            raise ValueError("need separation >= 1 and 0 < neck < 1")
        # Area for unit lobe radius: two disks + the neck between them.
        inside = (neck * np.sqrt(1 - neck**2) + np.arcsin(neck)) / 2
        area = 2 * np.pi + 4 * (separation * neck - inside)
        self.R = np.sqrt(np.pi / area)  # lobe radius
        self.d = separation * self.R    # lobe centers at x = -d, +d
        self.w = neck * self.R          # half-width of the neck
        self.bounding_radius = self.d + self.R

    def outline(self, n: int = 100) -> np.ndarray:
        phi = np.arcsin(self.w / self.R)
        t = np.linspace(-(np.pi - phi), np.pi - phi, n // 2)
        lobe = self.R * _axis(t) + [self.d, 0]
        return np.vstack([lobe, -lobe])

    def contacts(self, r, ti, tj, s):
        R, d, w = self.R * s, self.d * s, self.w * s
        ui, uj = _axis(ti), _axis(tj)
        out = []

        def add(p, q, reach, r_p, valid=True):
            """Disk of radius r_p at p (on i) vs. disk at q (on j)."""
            v = q - p
            dist = np.linalg.norm(v, axis=1)
            k = np.flatnonzero((dist < reach) & valid)
            n = v[k] / np.maximum(dist[k], 1e-300)[:, None]
            depth = reach - dist[k]
            arm_i = p[k] + (r_p - depth / 2)[:, None] * n
            out.append((k, depth, n, arm_i, arm_i - r[k]))

        for a in (-d, d):
            lobe_i, lobe_j = a * ui, r + a * uj
            for b in (-d, d):
                add(lobe_i, r + b * uj, 2 * R, R)
            # Lobe against the straight part of the other fiber's neck
            t = np.sum((lobe_i - r) * uj, axis=1)
            add(lobe_i, r + t[:, None] * uj, R + w, R, np.abs(t) < d)
            t = np.sum(lobe_j * ui, axis=1)
            add(t[:, None] * ui, lobe_j, R + w, w, np.abs(t) < d)

        # Crossed necks: can happen with no lobe touching, so test explicitly.
        den = _cross(ui, uj)
        den = np.where(np.abs(den) < 1e-14, 1e-14, den)
        k = np.flatnonzero((np.abs(_cross(r, uj) / den) < d)
                           & (np.abs(_cross(r, ui) / den) < d))
        dist = np.linalg.norm(r[k], axis=1)
        n = np.where(dist[:, None] > 1e-12, r[k] / np.maximum(dist, 1e-12)[:, None], [1.0, 0.0])
        out.append((k, np.full(len(k), R + w), n, r[k] / 2, -r[k] / 2))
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
    """

    def __init__(self, shape="circle", fiber_radius=0.02, domain_size=(1.0, 1.0), seed=None):
        self.shape = SHAPES[shape]() if isinstance(shape, str) else shape
        self.fiber_radius = float(fiber_radius)
        self.domain_size = np.asarray(domain_size, dtype=float)
        self.rng = np.random.default_rng(seed)
        if 4 * self.shape.bounding_radius * self.fiber_radius > self.domain_size.min():
            raise ValueError("fibers are too large for this periodic domain")
        self.centers = np.empty((0, 2))
        self.angles = np.empty(0)
        # Squared radius of gyration sets how readily a fiber rotates.
        p = self.shape.outline(2000)
        q = np.roll(p, -1, axis=0)
        c = _cross(p, q)
        self._gyr2 = np.sum(c * np.sum(p * p + p * q + q * q, axis=1)) / (6 * np.sum(c))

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
            near = np.sum(r * r, axis=1) < (2 * self.shape.bounding_radius * s) ** 2
            if near.any():
                tj = angles[:placed][near]
                if len(self.shape.contacts(r[near], np.full(len(tj), t), tj, s)[0]):
                    continue
            centers[placed], angles[placed] = c, t
            placed += 1
        if placed < n:
            raise RuntimeError(f"RSA placed {placed}/{n} fibers; lower seed_phi")
        self.centers, self.angles = centers, angles

    def _relax(self, s, max_iter, damping):
        """Translate and rotate fibers of radius s until none overlap."""
        n = len(self.centers)
        reach = 2 * self.shape.bounding_radius * s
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
                r[near], self.angles[i[near]], self.angles[j[near]], s)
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
                               s == self.fiber_radius)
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
    ap.add_argument("--separation", type=float, default=1.5,
                    help="dumbbell: lobe center distance / lobe diameter")
    ap.add_argument("--neck", type=float, default=0.4, help="dumbbell: neck width / lobe diameter")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default="shaped_packing.png")
    args = ap.parse_args()

    shapes = {"circle": Circle(), "ellipse": Ellipse(args.aspect),
              "dumbbell": Dumbbell(args.separation, args.neck)}
    names = list(shapes) if args.shape == "all" else [args.shape]
    fig, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 6), squeeze=False)
    for name, ax in zip(names, axes[0]):
        gen = ShapedFiberGenerator(shapes[name], args.radius, seed=args.seed)
        plot(gen.pack(args.phi), ax=ax)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
