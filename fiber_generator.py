"""
Randomly distributed fiber generator capable of reaching high volume fractions.

Strategy
--------
1. Random Sequential Addition (RSA) places an initial population without overlaps.
   RSA alone jams at a low volume fraction (~0.55 for equal disks in 2D).
2. An iterative overlap-removal (force-based relaxation) pushes overlapping
   fibers apart, then all radii are slightly increased and the process repeats.
   This gentle "compression" mimics Lubachevsky-Stillinger packing and can reach
   volume fractions well beyond the RSA jamming limit (up to random close
   packing, ~0.84 for 2D disks).

Fibers are modeled as 2D circular cross-sections (disks). Extrude these along a
third axis to obtain 3D cylinders; the area fraction computed here equals the
volume fraction of the extruded composite.

Periodic boundary conditions (PBC) are used by default to suppress edge effects,
which helps reach higher volume fractions.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass


@dataclass
class FiberPacking:
    """Result container for a generated fiber packing."""

    centers: np.ndarray      # (N, 2) fiber center coordinates
    radii: np.ndarray        # (N,) fiber radii
    domain_size: np.ndarray  # (2,) [Lx, Ly]
    volume_fraction: float   # achieved area / volume fraction
    n_iterations: int        # total relaxation iterations performed
    converged: bool          # whether the final state is overlap-free


class FiberGenerator:
    def __init__(
        self,
        domain_size: tuple[float, float] = (1.0, 1.0),
        fiber_radius: float = 0.02,
        seed: int | None = None,
        periodic: bool = True,
    ):
        """
        Parameters
        ----------
        domain_size : (Lx, Ly)
            Size of the square/rectangular domain.
        fiber_radius : float
            Initial fiber radius (all fibers start with this radius).
        seed : int or None
            RNG seed for reproducibility.
        periodic : bool
            Use periodic boundary conditions (recommended for high V_f).
        """
        self.domain_size = np.asarray(domain_size, dtype=float)
        self.fiber_radius = float(fiber_radius)
        self.rng = np.random.default_rng(seed)
        self.periodic = bool(periodic)

        self.centers = np.empty((0, 2), dtype=float)
        self.radii = np.empty(0, dtype=float)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_random_fibers(self, n: int, radius: float | None = None) -> int:
        """Place `n` fibers at random positions (no overlap check).

        Returns the number of fibers actually added.
        """
        if radius is None:
            radius = self.fiber_radius
        if n <= 0:
            return 0
        centers = self.rng.uniform(0.0, self.domain_size, size=(n, 2))
        self.centers = np.vstack([self.centers, centers])
        self.radii = np.concatenate([self.radii, np.full(n, radius)])
        if self.periodic:
            self.centers = np.mod(self.centers, self.domain_size)
        return n

    def rsa_place(
        self,
        target_phi: float = 0.40,
        max_attempts: int = 200000,
        radius: float | None = None,
    ) -> float:
        """Random Sequential Addition: place fibers one at a time, rejecting
        any that overlap existing ones, until `target_phi` is reached or
        `max_attempts` is exhausted.

        Returns the achieved volume fraction after seeding.
        """
        if radius is None:
            radius = self.fiber_radius
        self.centers = np.empty((0, 2), dtype=float)
        self.radii = np.empty(0, dtype=float)

        attempts = 0
        placed = 0
        while attempts < max_attempts:
            attempts += 1
            phi = self.compute_phi()
            if phi >= target_phi:
                break
            # Trial position
            c = self.rng.uniform(0.0, self.domain_size, size=2)
            if self.periodic:
                c = np.mod(c, self.domain_size)
            if len(self.centers) == 0:
                self.centers = np.vstack([self.centers, c])
                self.radii = np.concatenate([self.radii, [radius]])
                placed += 1
                continue
            # Check overlap with all existing fibers
            diff = self.centers - c[None, :]
            if self.periodic:
                diff = diff - self.domain_size * np.round(diff / self.domain_size)
            dist = np.sqrt(np.sum(diff**2, axis=1))
            min_dist = self.radii + radius
            if np.all(dist >= min_dist - 1e-12):
                self.centers = np.vstack([self.centers, c])
                self.radii = np.concatenate([self.radii, [radius]])
                placed += 1

        return self.compute_phi()

    def compute_phi(self) -> float:
        """Area fraction (2D) == volume fraction of extruded 3D cylinders."""
        if len(self.centers) == 0:
            return 0.0
        fiber_area = np.pi * np.sum(self.radii**2)
        domain_area = float(np.prod(self.domain_size))
        return fiber_area / domain_area

    def _pairwise(self):
        """Minimum-image pairwise distances and direction vectors.

        Returns
        -------
        dist : (N, N)
        direction : (N, N, 2), direction[j->i] = (c_i - c_j)/dist
        min_dist : (N, N), r_i + r_j
        """
        diff = self.centers[:, None, :] - self.centers[None, :, :]  # c_i - c_j
        if self.periodic:
            diff = diff - self.domain_size * np.round(diff / self.domain_size)
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        min_dist = self.radii[:, None] + self.radii[None, :]
        # Exclude self-pairs: infinite distance means "never overlapping".
        # Leave min_dist diagonal as 2*r_i (from the outer product) so that
        # overlap diagonal = max(2*r_i - inf, 0) = 0 without inf-inf NaNs.
        np.fill_diagonal(dist, np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            direction = np.where(
                dist[..., None] > 0,
                diff / np.maximum(dist[..., None], 1e-12),
                0.0,
            )
        return dist, direction, min_dist

    def relax(
        self,
        max_iter: int = 3000,
        tol: float = 1e-8,
        damping: float = 0.5,
        verbose: bool = False,
    ) -> tuple[int, bool, int]:
        """Iteratively push overlapping fibers apart until overlap-free.

        Each overlapping pair separates by half the overlap amount (scaled by
        `damping` for numerical stability). Fibers that cross a domain boundary
        are wrapped back in (PBC).

        Returns
        -------
        n_iter : int
            Number of iterations performed.
        converged : bool
            True if no overlaps remain.
        n_overlap : int
            Number of overlapping pairs in the final state.
        """
        n = len(self.centers)
        if n == 0:
            return 0, True, 0

        for it in range(max_iter):
            dist, direction, min_dist = self._pairwise()
            overlap = np.maximum(min_dist - dist, 0.0)
            np.fill_diagonal(overlap, 0.0)  # a fiber does not overlap itself
            mask = overlap > tol
            n_overlap = int(np.count_nonzero(mask)) // 2  # symmetric matrix
            if n_overlap == 0:
                return it, True, 0

            # Displacement of fiber i = sum over neighbors j of
            #   (overlap_ij / 2) * damping * direction(j -> i)
            disp = np.sum(
                overlap[..., None] * 0.5 * damping * direction, axis=1
            )  # (N, 2)
            self.centers = self.centers + disp
            if self.periodic:
                self.centers = np.mod(self.centers, self.domain_size)

            if verbose and (it % 200 == 0 or it == max_iter - 1):
                print(f"  iter {it:5d}: {n_overlap} overlapping pairs")

        # Final overlap count
        dist, _, min_dist = self._pairwise()
        overlap = np.maximum(min_dist - dist, 0.0)
        np.fill_diagonal(overlap, 0.0)
        n_overlap = int(np.count_nonzero(overlap > tol)) // 2
        return max_iter, False, n_overlap

    def compress_to_target(
        self,
        target_phi: float,
        radius_growth: float = 0.02,
        max_cycles: int = 100,
        relax_iter_per_cycle: int = 3000,
        damping: float = 0.5,
        min_radius_growth: float = 1e-4,
        verbose: bool = True,
    ) -> FiberPacking:
        """Grow fibers and relax repeatedly to reach (or approach) `target_phi`.

        This is the core routine that enables high volume fractions. After each
        relaxation the fiber radii are increased slightly and the system is
        relaxed again. If a cycle jams (cannot remove overlaps), the growth step
        is reduced; growth stops when it falls below `min_radius_growth`.

        Returns a FiberPacking dataclass with the final result.
        """
        if len(self.centers) == 0:
            raise ValueError("No fibers placed. Call rsa_place() or add_random_fibers() first.")

        total_iter = 0
        current_growth = radius_growth
        last_phi = self.compute_phi()

        for cycle in range(max_cycles):
            phi = self.compute_phi()
            if verbose:
                print(
                    f"[cycle {cycle:3d}] phi={phi:.4f}  "
                    f"target={target_phi:.4f}  radius={self.radii[0]:.5f}"
                )
            if phi >= target_phi:
                break

            # Grow all radii slightly
            self.radii *= 1.0 + current_growth

            # Relax to remove overlaps introduced by growth
            n_iter, converged, n_overlap = self.relax(
                max_iter=relax_iter_per_cycle,
                damping=damping,
                verbose=False,
            )
            total_iter += n_iter

            new_phi = self.compute_phi()

            if not converged and n_overlap > 0:
                # Jammed: undo part of the growth and reduce the step
                # Revert radii to pre-cycle values and try a smaller step
                self.radii /= 1.0 + current_growth
                # Re-relax at the previous radii to get back to a clean state
                self.relax(max_iter=relax_iter_per_cycle, damping=damping)
                current_growth /= 2.0
                if verbose:
                    print(f"  jammed at phi={new_phi:.4f}; reducing growth to {current_growth:.6f}")
                if current_growth < min_radius_growth:
                    if verbose:
                        print("  minimum growth reached; stopping.")
                    break
                continue

            last_phi = new_phi

        # Final cleanup relaxation at the achieved radii
        n_iter, converged, _ = self.relax(max_iter=relax_iter_per_cycle, damping=damping)
        total_iter += n_iter
        final_phi = self.compute_phi()

        return FiberPacking(
            centers=self.centers.copy(),
            radii=self.radii.copy(),
            domain_size=self.domain_size.copy(),
            volume_fraction=final_phi,
            n_iterations=total_iter,
            converged=converged,
        )

    # ------------------------------------------------------------------ #
    # Visualization
    # ------------------------------------------------------------------ #
    @staticmethod
    def plot(
        packing: FiberPacking,
        ax: plt.Axes | None = None,
        show_ids: bool = False,
        title: str | None = None,
    ) -> plt.Axes:
        """Plot the fiber packing (2D cross-sections)."""
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 6))
        Lx, Ly = packing.domain_size
        # Domain border
        ax.add_patch(
            plt.Rectangle(
                (0, 0), Lx, Ly, fill=False, edgecolor="black", lw=1.5, ls="--"
            )
        )
        colors = plt.cm.tab10(np.arange(len(packing.centers)) % 10)
        for i, (c, r) in enumerate(zip(packing.centers, packing.radii)):
            circle = plt.Circle(c, r, facecolor=colors[i], edgecolor="k", lw=0.4, alpha=0.85)
            ax.add_patch(circle)
            if show_ids:
                ax.text(c[0], c[1], str(i), ha="center", va="center", fontsize=5, color="white")
        ax.set_aspect("equal")
        ax.set_xlim(-0.03 * Lx, 1.03 * Lx)
        ax.set_ylim(-0.03 * Ly, 1.03 * Ly)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        if title is None:
            title = f"Fiber packing: N={len(packing.centers)}, V_f={packing.volume_fraction:.4f}"
        ax.set_title(title)
        ax.grid(alpha=0.3)
        return ax


# ---------------------------------------------------------------------- #
# Example usage
# ---------------------------------------------------------------------- #
def main():
    np.set_printoptions(suppress=True)

    # Domain and fiber parameters
    domain_size = (1.0, 1.0)          # unit square
    base_radius = 0.015               # initial fiber radius
    target_phi = 0.70                 # desired volume fraction (70%)

    gen = FiberGenerator(
        domain_size=domain_size,
        fiber_radius=base_radius,
        seed=42,
        periodic=True,
    )

    # Step 1: seed with RSA up to ~0.40 (beyond this RSA jams)
    print("Step 1: Random Sequential Addition seeding...")
    phi_seed = gen.rsa_place(target_phi=0.40, max_attempts=300000)
    print(f"  Seeded {len(gen.centers)} fibers, phi = {phi_seed:.4f}\n")

    # Step 2: compress to the high target volume fraction
    print(f"Step 2: Compressing to target phi = {target_phi} ...")
    packing = gen.compress_to_target(
        target_phi=target_phi,
        radius_growth=0.025,        # 2.5% radius growth per cycle
        max_cycles=120,
        relax_iter_per_cycle=4000,
        damping=0.5,
        min_radius_growth=1e-5,
        verbose=True,
    )

    print("\n=== Result ===")
    print(f"Number of fibers : {len(packing.centers)}")
    print(f"Achieved V_f     : {packing.volume_fraction:.4f}")
    print(f"Target V_f       : {target_phi}")
    print(f"Relax iterations : {packing.n_iterations}")
    print(f"Converged        : {packing.converged}")

    # Plot
    fig, ax = plt.subplots(figsize=(6, 6))
    FiberGenerator.plot(packing, ax=ax)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
