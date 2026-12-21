# Random Fiber Generator

Generate randomly distributed fibers capable of reaching high volume fractions.

## Overview

Simple random placement (Random Sequential Addition) jams at a low volume fraction (~55% for 2D disks). This code uses two stages:

1. **RSA seeding** — place fibers one at a time without overlaps up to a seed fraction.
2. **Compression + relaxation** — repeatedly grow fiber radii and push overlapping fibers apart using periodic boundary conditions, reaching volume fractions well beyond the RSA jamming limit (up to random close packing, ~84% for 2D disks).

Fibers are modeled as 2D circular cross-sections (disks). Extruding along a third axis gives 3D cylinders; the area fraction equals the composite volume fraction.

## Example usage

```python
from fiber_generator import FiberGenerator

gen = FiberGenerator(domain_size=(1.0, 1.0), fiber_radius=0.015, seed=42, periodic=True)
gen.rsa_place(target_phi=0.40, max_attempts=300000)
packing = gen.compress_to_target(
    target_phi=0.75,
    radius_growth=0.02,
    max_cycles=150,
    relax_iter_per_cycle=4000,
    damping=0.5,
    verbose=True,
)

print(f"Achieved volume fraction: {packing.volume_fraction:.4f}")
```

## Requirements

- Python 3.8+
- NumPy
- Matplotlib (for visualization)

Install dependencies:

```bash
pip install numpy matplotlib
```

## Run

```bash
python fiber_generator.py
```

This generates a figure `fiber_packing.png` showing the final packing.

## License

MIT License — feel free to use and modify.
