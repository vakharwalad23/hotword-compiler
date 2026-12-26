"""Download the Parakeet TDT 0.6B v3 files into models/."""

from pathlib import Path

from huggingface_hub import hf_hub_download

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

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


def main() -> None:
    """Download every file that is not in models/ yet."""
    paths = [
        Path(hf_hub_download(repo, name, revision=revision, local_dir=MODELS_DIR))
        for (repo, revision), names in SOURCES.items()
        for name in names
    ]
    print(f"{sum(p.stat().st_size for p in paths) / 1e6:.0f} MB in {MODELS_DIR}")


if __name__ == "__main__":
    main()
