# Contributing to engrax

Create a virtual environment with Python 3.10 or newer, activate it and install the checkout with `python -m pip install -e '.[dev]'`.

Run these checks from the repository root before opening a pull request.

```sh
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python -m build --outdir artifacts/dist
```

Keep core operations JIT-compatible. Add a numerical reference test for changes to quantization, retrieval or attention. For performance claims include the device, JAX version, tensor shapes and synchronized timings. Keep checkpoints and generated artifacts out of commits.
