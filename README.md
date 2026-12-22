# Random Fiber Generator

Generate randomly distributed fibers capable of reaching high volume fractions.

## Overview

Simple random placement (Random Sequential Addition) jams at a low volume fraction (~55% for 2D disks). This code uses two stages:

1. **RSA seeding** — place fibers one at a time without overlaps up to a seed fraction.
2. **Compression + relaxation** — repeatedly grow fiber radii and push overlapping fibers apart using periodic boundary conditions, reaching volume fractions well beyond the RSA jamming limit (up to random close packing, ~84% for 2D disks).

Fibers are modeled as 2D cross-sections. Extruding along a third axis gives 3D fibers; the area fraction equals the composite volume fraction.

| File | Shapes | Fiber size |
|---|---|---|
| `fiber_generator.py` | Circle | Grows from the starting radius until the target volume fraction is reached |
| `shaped_fibers.py` | Circle, ellipse, dumbbell | Fixed in advance; every shape has the same area |

## Circular fibers (`fiber_generator.py`)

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

Run the built-in example, which shows the final packing in a window:

```bash
python fiber_generator.py
```

## Equal-area shapes (`shaped_fibers.py`)

![Circle, ellipse and dumbbell packings](shaped_packing.png)

Every fiber has area `pi * r^2`, where `r` is the equivalent radius, whatever its shape. With the same radius, volume fraction and domain, all shapes therefore have the same area per fiber and the same number of fibers. Fibers start at random angles and can rotate as they are pushed apart. The domain is always periodic.

```bash
python shaped_fibers.py --shape all --radius 0.02 --phi 0.70 --gap 0.002
```

| Option | Default | Meaning |
|---|---|---|
| `--shape` | `all` | `circle`, `ellipse`, `dumbbell` or `all` |
| `--radius` | 0.02 | Equivalent radius |
| `--phi` | 0.70 | Target volume fraction |
| `--gap` | 0 | Minimum distance between fiber surfaces, in the same units as the radius |
| `--aspect` | 2.0 | Ellipse: length / width (at least 1) |
| `--separation` | 1.1 | Dumbbell: distance between lobe centers / lobe diameter |
| `--neck` | 0.6 | Dumbbell: waist width / lobe diameter (between 0 and 1) |
| `--seed` | 42 | Random seed |
| `--output` | `shaped_packing.png` | Figure file |

The dumbbell needs `separation^2 + neck^2 > 1`.

From Python, you can also set the domain size and the solver settings:

```python
from shaped_fibers import Dumbbell, ShapedFiberGenerator, plot

gen = ShapedFiberGenerator(
    Dumbbell(separation=1.1, neck=0.6),
    fiber_radius=0.02,
    domain_size=(1.0, 1.0),
    seed=1,
    min_gap=0.002,
)
packing = gen.pack(target_phi=0.70)

packing.centers          # (N, 2) fiber centers
packing.angles           # (N,) orientation of the long axis, in radians
packing.outlines()       # (N, 100, 2) boundary points of every fiber
packing.volume_fraction
packing.converged
plot(packing)
```

**Check `converged` before comparing shapes.** If a packing jams before reaching the target, the fibers are smaller than requested and `converged` is `False`. A larger gap lowers the volume fraction that can be reached. For example, at radius 0.02 all three shapes reached 0.70 with a gap of 0.002, but none did in a trial with a gap of 0.004.

## Requirements

- Python 3.8+
- NumPy
- Matplotlib (for visualization)

Install dependencies:

```bash
pip install numpy matplotlib
```

## License

MIT License — feel free to use and modify.
