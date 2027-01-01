"""
Speed of native vs pure Python implementations
==============================================

PyHank provides both a pure Python implementation and a compiled native Rust extension
(powered by ``hankrs``). Here we compare their speed on beam-propagation pipelines
(both slice-by-slice and vectorised in 2D) and on a large single-shot transform.

The compiled native extension is substantially faster than pure Python in three areas:

* **Transformer construction:** computing the Bessel roots and transform matrix is
  heavily parallelised in Rust.
* **Batched 2D/N-D transforms:** passing a full 2D or N-D array lets the Rust backend
  use dense matrix multiplications (Apple Accelerate BLAS on macOS, or multi-threaded
  Rayon GEMM on Linux/Windows) and single-pass complex kernels, rather than per-slice
  1D calls.
* **Cubic spline interpolation:** ``to_transform_r`` / ``to_original_r`` (and the
  ``k``-grid equivalents) use optimised Rust spline kernels across 1D and N-D arrays.

"""

import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from helper import gauss1d, imagesc

from pyhank import _pure_python

try:
    # Remove the Sphinx docs mock so we can import the real native extension
    sys.modules.pop("pyhank._pyhank_native", None)
    from pyhank import _pyhank_native

    native_available = True
except ImportError:
    native_available = False


# %%
# First, we'll test the object approach using the same beam-propagation
# example as :ref:`sphx_glr_auto_examples_speed_usage_example.py`.
# We increase the grid sizes slightly to make the runtime difference more visible.

nr = 1024  # Number of sample points
r_max = 5e-3  # Maximum radius (5mm)
Nz = 200  # Number of z positions
z_max = 0.1  # Maximum propagation distance

r = np.linspace(0, r_max, nr)
z = np.linspace(0, z_max, Nz)

Dr = 100e-6  # Beam radius (100um)
lambda_ = 488e-9  # wavelength 488nm
k0 = 2 * np.pi / lambda_  # Vacuum k vector

field = gauss1d(r, 0, Dr)  # Initial field


# %%
# We define two functions that propagate the beam — one looping slice-by-slice
# over :math:`z`, and one vectorised across :math:`z` in 2D — each accepting a
# flag to select the native or pure-Python backend.
def propagate_using_object_loop(r: np.ndarray, field: np.ndarray, native: bool) -> np.ndarray:
    backend = _pyhank_native if native else _pure_python
    transformer = backend.HankelTransform(order=0, radial_grid=r)  # type: ignore

    field_for_transform = transformer.to_transform_r(field)  # Resampled field
    hankel_transform = transformer.qdht(field_for_transform)

    propagated_field = np.zeros((nr, Nz), dtype=complex)
    kz = np.sqrt(k0**2 - transformer.kr**2)
    for n, z_loop in enumerate(z):
        phi_z = kz * z_loop  # Propagation phase
        hankel_transform_at_z = hankel_transform * np.exp(1j * phi_z)  # Apply propagation
        field_at_z_transform_grid = transformer.iqdht(hankel_transform_at_z)  # iQDHT
        propagated_field[:, n] = transformer.to_original_r(field_at_z_transform_grid)  # Interpolate output
    intensity = np.abs(propagated_field) ** 2
    return intensity


def propagate_using_object_vectorised(r: np.ndarray, field: np.ndarray, native: bool) -> np.ndarray:
    backend = _pyhank_native if native else _pure_python
    transformer = backend.HankelTransform(order=0, radial_grid=r)  # type: ignore

    field_for_transform = transformer.to_transform_r(field)  # Resampled field
    hankel_transform = transformer.qdht(field_for_transform)

    kz = np.sqrt(k0**2 - transformer.kr**2)
    phi_z = kz[:, np.newaxis] * z[np.newaxis, :]  # Propagation phase
    hankel_transform_at_z = hankel_transform[:, np.newaxis] * np.exp(1j * phi_z)  # Apply propagation
    field_at_z_transform_grid = transformer.iqdht(hankel_transform_at_z)  # Batched 2D iQDHT (axis=0)
    propagated_field = transformer.to_original_r(field_at_z_transform_grid)  # Batched 2D interpolation
    intensity = np.abs(propagated_field) ** 2
    return intensity


# %%
# Now run and time both the looped and vectorised propagations.

assert native_available, "Native code is not available"
assert _pyhank_native.is_release_build(), "Native code is not built in release mode"  # type: ignore


tic = time.time()
object_intensity_native_loop = propagate_using_object_loop(r, field, native=True)
t_native_loop = time.time() - tic
print(f"Native object propagation (loop) took {t_native_loop:.3f} s")

tic = time.time()
object_intensity_python_loop = propagate_using_object_loop(r, field, native=False)
t_python_loop = time.time() - tic
print(f"Python object propagation (loop) took {t_python_loop:.3f} s")

tic = time.time()
object_intensity_native_vec = propagate_using_object_vectorised(r, field, native=True)
t_native_vec = time.time() - tic
print(f"Native object propagation (vectorised 2D) took {t_native_vec:.3f} s")

tic = time.time()
object_intensity_python_vec = propagate_using_object_vectorised(r, field, native=False)
t_python_vec = time.time() - tic
print(f"Python object propagation (vectorised 2D) took {t_python_vec:.3f} s")

print(
    f"Vectorised 2D native speedup: {t_native_loop / t_native_vec:.1f}x faster than native loop, "
    f"{t_python_vec / t_native_vec:.1f}x faster than vectorised pure Python"
)

assert np.allclose(object_intensity_native_loop, object_intensity_native_vec)
assert np.allclose(object_intensity_native_vec, object_intensity_python_vec)


# %%
# Vectorising across :math:`z` in 2D provides a large speedup over looping
# slice-by-slice in Python (typically 15–30× faster when interpolation is
# included, and 5–8× faster for pure QDHT/IQDHT). Both ``(r, z)`` (``axis=0``)
# and ``(z, r)`` (``axis=1``) are well-optimised, with C-contiguous ``(r, z)``
# (``np.meshgrid(r, z, indexing="ij")``, ``axis=0``) ~20–30% faster than
# ``(z, r)`` (``axis=1``) for complex fields because real/imaginary pairs stay
# contiguous across :math:`z` for single-pass GEMM and spline kernels.
#
# Next, let's test a very large single transform using the functional interface.
# We will use a much larger grid so that a single forward and inverse transform takes
# a measurable amount of time, dominated by transformer construction.

nr_large = 4096  # Very large number of sample points
r_large = np.linspace(0, r_max, nr_large)
field_large = gauss1d(r_large, 0, Dr)


def large_single_transform(r: np.ndarray, field: np.ndarray, native: bool) -> np.ndarray:
    if native:
        kr, hankel_transform = _pyhank_native.qdht(r, field, order=0)  # type: ignore
        _, inverse_field = _pyhank_native.iqdht(kr, hankel_transform, order=0)  # type: ignore
    else:
        kr, hankel_transform = _pure_python.qdht(r, field, order=0)
        _, inverse_field = _pure_python.iqdht(kr, hankel_transform, order=0)
    return inverse_field


# %%
# Run and time the large single transform:

tic = time.time()
large_single_transform(r_large, field_large, native=True)
t_large_native = time.time() - tic
print(f"Native large single transform took {t_large_native:.3f} s")

tic = time.time()
large_single_transform(r_large, field_large, native=False)
t_large_python = time.time() - tic
print(f"Python large single transform took {t_large_python:.3f} s")
print(f"Native large single transform speedup: {t_large_python / t_large_native:.1f}x faster than pure Python")


# %%
# Here, where transformer creation dominates, the native Rust extension is
# orders of magnitude faster than pure Python.
#
# Finally, let's plot the object propagation results to verify they are identical:

plt.figure()
plt.subplot(2, 1, 1)
imagesc(z * 1e3, r * 1e3, object_intensity_native_vec)
plt.title("Native Propagation (vectorised 2D)")
plt.xlabel("Propagation distance ($z$) /mm")
plt.ylabel("Radial position ($r$) /mm")
plt.colorbar()
plt.ylim((0, 1))

plt.subplot(2, 1, 2)
imagesc(z * 1e3, r * 1e3, object_intensity_python_vec)
plt.title("Pure Python Propagation (vectorised 2D)")
plt.xlabel("Propagation distance ($z$) /mm")
plt.ylabel("Radial position ($r$) /mm")
plt.ylim((0, 1))
plt.colorbar()
plt.tight_layout()
