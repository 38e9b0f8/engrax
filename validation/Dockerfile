ARG BASE=python:3.12-slim-bookworm
FROM ${BASE}
WORKDIR /work
RUN if ! command -v python3 >/dev/null; then apt-get update && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates; fi
RUN python3 -m venv /env
ENV PATH="/env/bin:${PATH}" JAX_PLATFORMS=cpu
RUN pip install --no-cache-dir pytest jax jaxlib chex einops safetensors tabulate huggingface-hub hatchling
COPY pyproject.toml LICENSE README.md ./
COPY engrax engrax
RUN pip install --no-build-isolation '.[bench]' && pip check
WORKDIR /check
COPY tests tests
COPY benchmarks benchmarks
CMD ["sh", "-c", "cat /etc/os-release && python -c 'import platform,jax;print(platform.machine(),platform.python_version(),jax.__version__,jax.devices())' && python -m pytest -q && python -m benchmarks.hardware_profiler --format fp4 --capacities 4096 --ks 16 --export-stablehlo"]
