"""
Speed of single-shot vs reuse of a HankelTransform object
=========================================================

For a simple case (as in :ref:`sphx_glr_auto_examples_one_shot_example.py`)
there are two simple forward :func:`~.one_shot.qdht` and [inverse :func:`~.one_shot.iqdht`]
functions which can be used to calculate the [inverse] Hankel transform of a function sampled
at an arbitrary set of points in radius [wave-number] space.

Here we will use the same example application as :ref:`sphx_glr_auto_examples_usage_example.py`:
a beam-propagation method propagation of a radially-symmetric Gaussian beam.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
from helper import gauss1d, imagesc
from scipy import interpolate

from pyhank import HankelTransform, iqdht, qdht

# %%
# Initialise radius  and :math:`z` grids and beam parameters as in
# :ref:`sphx_glr_auto_examples_usage_example.py`.
nr = 1024  # Number of sample points
r_max = 5e-3  # Maximum radius (5mm)
Nz = 100  # Number of z positions
z_max = 0.1  # Maximum propagation distance

r = np.linspace(0, r_max, nr)
z = np.linspace(0, z_max, Nz)

Dr = 100e-6  # Beam radius (100um)
lambda_ = 488e-9  # wavelength 488nm
k0 = 2 * np.pi / lambda_  # Vacuum k vector

field = gauss1d(r, 0, Dr)  # Initial field


# %%
# Now we need three functions that propagate the beam in different ways (all giving the same
# answer):
#
# 1. Using the single-shot functions in a Python loop over :math:`z`
# 2. Reusing a single :class:`.HankelTransform` object in a Python loop over :math:`z`
# 3. Reusing a :class:`.HankelTransform` object and vectorising across :math:`z` in 2D
#
# Below we will run each of them in turn and compare the speed.
def propagate_using_object(r: np.ndarray, field: np.ndarray) -> np.ndarray:
    transformer = HankelTransform(order=0, radial_grid=r)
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


def propagate_using_object_vectorised(r: np.ndarray, field: np.ndarray) -> np.ndarray:
    transformer = HankelTransform(order=0, radial_grid=r)
    field_for_transform = transformer.to_transform_r(field)  # Resampled field
    hankel_transform = transformer.qdht(field_for_transform)

    kz = np.sqrt(k0**2 - transformer.kr**2)
    phi_z = kz[:, np.newaxis] * z[np.newaxis, :]  # Propagation phase
    hankel_transform_at_z = hankel_transform[:, np.newaxis] * np.exp(1j * phi_z)  # Apply propagation
    field_at_z_transform_grid = transformer.iqdht(hankel_transform_at_z)  # Batched 2D iQDHT (axis=0)
    propagated_field = transformer.to_original_r(field_at_z_transform_grid)  # Batched 2D interpolation
    intensity = np.abs(propagated_field) ** 2
    return intensity


def propagate_using_single_shot(r: np.ndarray, field: np.ndarray) -> np.ndarray:
    kr, hankel_transform = qdht(r, field)

    propagated_field = np.zeros((nr, Nz), dtype=complex)
    kz = np.sqrt(k0**2 - kr**2)
    for n, z_loop in enumerate(z):
        phi_z = kz * z_loop  # Propagation phase
        hankel_transform_at_z = hankel_transform * np.exp(1j * phi_z)  # Apply propagation
        r_transform, field_at_z_transform_grid = iqdht(kr, hankel_transform_at_z)  # iQDHT
        f = interpolate.interp1d(
            r_transform, field_at_z_transform_grid, axis=0, fill_value="extrapolate", kind="cubic"
        )
        propagated_field[:, n] = f(r)
    intensity = np.abs(propagated_field) ** 2
    return intensity


# %%
# Now run and time the three functions:
tic = time.time()
single_shot_intensity = propagate_using_single_shot(r, field)
t_single_shot = time.time() - tic
print(f"Single shot propagation took {t_single_shot:.3f} s")

tic = time.time()
object_intensity = propagate_using_object(r, field)
t_object = time.time() - tic
print(f"Object propagation (loop) took {t_object:.3f} s")

tic = time.time()
vectorised_intensity = propagate_using_object_vectorised(r, field)
t_vectorised = time.time() - tic
print(f"Object propagation (vectorised 2D) took {t_vectorised:.3f} s")

assert np.allclose(object_intensity, vectorised_intensity)


# %%
# The single-shot approach takes a *lot* longer because it reconstructs the
# transform matrix on every step. Reusing a :class:`.HankelTransform` object is
# dramatically faster, and vectorising across :math:`z` in 2D provides a further
# large speedup by replacing the Python loop with batched 2D matrix
# multiplication and spline interpolation (with C-contiguous ``(r, z)``,
# ``axis=0``, being the fastest layout for complex fields).
#
# Plot the results to check they are the same:

plt.figure(figsize=(6, 7))
plt.subplot(3, 1, 1)
imagesc(z * 1e3, r * 1e3, single_shot_intensity)
plt.title("Single-shot (loop)")
plt.xlabel("Propagation distance ($z$) /mm")
plt.ylabel("Radial position ($r$) /mm")
plt.colorbar()
plt.ylim((0, 1))

plt.subplot(3, 1, 2)
imagesc(z * 1e3, r * 1e3, object_intensity)
plt.title("HankelTransform object (loop)")
plt.xlabel("Propagation distance ($z$) /mm")
plt.ylabel("Radial position ($r$) /mm")
plt.ylim((0, 1))
plt.colorbar()

plt.subplot(3, 1, 3)
imagesc(z * 1e3, r * 1e3, vectorised_intensity)
plt.title("HankelTransform object (vectorised 2D)")
plt.xlabel("Propagation distance ($z$) /mm")
plt.ylabel("Radial position ($r$) /mm")
plt.ylim((0, 1))
plt.colorbar()
plt.tight_layout()
