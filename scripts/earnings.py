"""The real-speech clips of the benchmark, with cached encoder frames."""

import io
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile
from download_models import BENCHMARK_DIR, BENCHMARK_FILES, MODELS_DIR, ROOT

from hotword_compiler.decode import Encoder
from hotword_compiler.trie import FloatArray

CACHE = ROOT / "outputs" / "earnings22"
ENCODERS = 3


@dataclass(frozen=True)
class CallClip:
    """One clip of an earnings call: the call, its list of names, the spoken text and the frames."""

    name: str
    call: str
    names: tuple[str, ...]
    text: str
    frames: FloatArray


def call_id(file_id: str) -> str:
    """Return the call that a clip was cut from."""
    return file_id.partition("_chunk")[0]


def load_clips(split: str) -> list[CallClip]:
    """Load every clip of a split, encoding the ones that are not cached yet."""
    columns = ["file_id", "keywords", "norm_text"]
    rows = pq.read_table(_source(split), columns=columns).to_pylist()
    paths = [CACHE / split / f"{row['file_id']}.npy" for row in rows]
    if not all(path.exists() for path in paths):
        _encode(split, paths)
    return [
        CallClip(
            row["file_id"],
            call_id(row["file_id"]),
            tuple(row["keywords"]),
            row["norm_text"],
            np.load(path, mmap_mode="r"),
        )
        for row, path in zip(rows, paths, strict=True)
    ]


def call_ids(split: str) -> set[str]:
    """List the calls of a split."""
    return set(map(call_id, pq.read_table(_source(split), columns=["file_id"])[0].to_pylist()))


def _source(split: str) -> Path:
    """Return the downloaded file of a split."""
    path = BENCHMARK_DIR / BENCHMARK_FILES[split]
    if not path.exists():
        raise SystemExit("error: run scripts/download_models.py --benchmark first")
    return path


def _encode(split: str, paths: Sequence[Path]) -> None:
    """Write the encoder frames of every clip that has no file yet."""
    print(f"encoding the {split} clips, once", flush=True)
    encoder = Encoder(MODELS_DIR / "nemo128.onnx", MODELS_DIR / "encoder-model.int8.onnx")
    sounds = pq.read_table(_source(split), columns=["audio"])["audio"]
    (CACHE / split).mkdir(parents=True, exist_ok=True)

    def encode(path: Path, sound: Any) -> None:
        if path.exists():
            return
        audio, _ = soundfile.read(io.BytesIO(sound.as_py()["bytes"]), dtype="float32")
        partial = path.with_suffix(".partial.npy")
        np.save(partial, encoder(audio))
        # Renamed when complete, so that a stopped run leaves no broken file behind.
        partial.rename(path)

    with ThreadPoolExecutor(ENCODERS) as pool:
        list(pool.map(encode, paths, sounds))
