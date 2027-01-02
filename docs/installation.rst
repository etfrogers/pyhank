Installation
------------

Installation can simply be done from ``pip``.
PyHank requires NumPy and SciPy, but these will be installed by ``pip`` if necessary.

``pip install pyhank``

Pre-compiled binary wheels (with high-performance Rust acceleration) are provided for 64-bit Linux, macOS (Apple Silicon and Intel), and 64-bit Windows. macOS wheels use Apple Accelerate BLAS, while Linux and Windows wheels use multi-threaded pure-Rust execution with no external BLAS system dependency. If no wheel matches your platform and a Rust toolchain is unavailable, PyHank automatically falls back to its pure-Python implementation.

---------------

For development and running the test suite, install with development dependencies:

``pip install -e . --group dev``

For building the documentation locally:

``pip install -e . --group docs``

