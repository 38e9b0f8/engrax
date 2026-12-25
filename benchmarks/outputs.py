"""Keep generated files together under the working directory."""

from pathlib import Path


def output_path(folder: str, filename: str) -> Path:
    """Create the output directory on demand and return a writable path."""
    directory = Path("artifacts") / folder
    directory.mkdir(parents=True, exist_ok=True)
    return directory / filename
