"""Download the Parakeet TDT 0.6B v3 files into models/, and optionally the benchmark data."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
BENCHMARK_DIR = ROOT / "data" / "earnings22"

# Pinned so that a new upstream export cannot change the published numbers.
SOURCES = {
    ("istupakov/parakeet-tdt-0.6b-v3-onnx", "14bad591109f9512ad41f964d38c55b3c5d4a67e"): (
        "decoder_joint-model.onnx",
        "encoder-model.int8.onnx",
        "nemo128.onnx",
        "vocab.txt",
    ),
    ("nvidia/parakeet-tdt-0.6b-v3", "541d1f99c6b0c3cd0b11a95167540bb8edefd82b"): (
        "tokenizer.json",
    ),
}

BENCHMARK_REPO = "argmaxinc/contextual-earnings22"
BENCHMARK_REVISION = "59d7f94771cc197984d8038e494c83abeff87282"
# The train file is left out, because it is a copy of the test file.
BENCHMARK_FILES = {
    "test": "data/test-00000-of-00001.parquet",
    "dev": "data/dev-00000-of-00001.parquet",
}


def download_models() -> list[Path]:
    """Download every model file that is not in models/ yet."""
    return [
        Path(hf_hub_download(repo, name, revision=revision, local_dir=MODELS_DIR))
        for (repo, revision), names in SOURCES.items()
        for name in names
    ]


def download_benchmark() -> list[Path]:
    """Download every benchmark file that is not in data/ yet."""
    return [
        Path(
            hf_hub_download(
                BENCHMARK_REPO,
                name,
                repo_type="dataset",
                revision=BENCHMARK_REVISION,
                local_dir=BENCHMARK_DIR,
            )
        )
        for name in BENCHMARK_FILES.values()
    ]


def main() -> None:
    """Download the models, and the benchmark data if asked."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark", action="store_true", help="also download 403 MB of real speech into data/"
    )
    args = parser.parse_args()
    report(download_models(), MODELS_DIR)
    if args.benchmark:
        report(download_benchmark(), BENCHMARK_DIR)


def report(paths: list[Path], folder: Path) -> None:
    """Print the size of the downloaded files."""
    print(f"{sum(p.stat().st_size for p in paths) / 1e6:.0f} MB in {folder}")


if __name__ == "__main__":
    main()
