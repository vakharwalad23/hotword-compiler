"""Measure name boosting on real earnings calls."""

import argparse
import json
from collections.abc import Collection, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import chain

import onnx
from batch import batch_decode
from download_models import BENCHMARK_FILES, MODELS_DIR
from earnings import CACHE, CallClip, call_ids, load_clips
from name_scores import RATES, Tally, interval, rate, score, total
from tokenizers import CompiledTokenizer

from hotword_compiler.decode import Bias, Decoder, greedy_decode
from hotword_compiler.layouts import compile_model, default_code_size, smaller_layout
from hotword_compiler.tokens import (
    HotwordError,
    load_tokenizer,
    lower_case_variants,
    words_to_pieces,
)
from hotword_compiler.trie import Boosts, FloatArray, Trie, reference_bonus

DECODER = MODELS_DIR / "decoder_joint-model.onnx"
BATCH = 64
WORKERS = 4

Names = tuple[str, ...]


@dataclass(frozen=True)
class System:
    """How the names of a call are boosted."""

    boosts: Boosts = field(default_factory=Boosts)
    variants: bool = False
    merged: bool = False


ORIGINAL = "original"
MAIN = "v0.1, call list"
SYSTEMS = {
    MAIN: System(),
    "variants, call list": System(variants=True),
    "blank bonus of 5, call list": System(Boosts(blank=5.0)),
    "v0.1, merged list": System(merged=True),
}


@dataclass(frozen=True)
class Bench:
    """The original decoder and the clips."""

    decoder: Decoder
    tokenizer: CompiledTokenizer
    clips: list[CallClip]

    def merged_names(self) -> Names:
        """List the names of all calls."""
        return tuple(sorted(set(chain.from_iterable(clip.names for clip in self.clips))))

    def pieces(self, names: Names) -> dict[str, list[int]]:
        """Split the names into pieces, without the names that the compiler refuses."""
        found: dict[str, list[int]] = {}
        for name in names:
            try:
                found |= words_to_pieces(self.tokenizer, [name])
            except HotwordError:
                continue
        return found

    def biases(self, system: System) -> list[Bias]:
        """Return the bias of each clip."""
        merged = self.merged_names()
        lists = [merged if system.merged else clip.names for clip in self.clips]
        by_list = {names: self._bias(names, system) for names in set(lists)}
        return [by_list[names] for names in lists]

    def _bias(self, names: Names, system: System) -> Bias:
        """Return the reference bonus of one list."""
        pieces = self.pieces(names)
        extra = lower_case_variants(self.tokenizer, pieces) if system.variants else {}
        trie = Trie([*pieces.values(), *extra.values()])

        def bias(history: Sequence[int]) -> FloatArray:
            return reference_bonus(trie, history, system.boosts, self.decoder.blank + 1)

        return bias

    def decode(self, biases: Sequence[Bias] | None) -> list[list[int]]:
        """Decode all clips in batches."""
        frames = [clip.frames for clip in self.clips]

        def run(start: int) -> list[list[int]]:
            part = range(len(frames))[start : start + BATCH]
            chosen = [biases[i] for i in part] if biases else None
            return batch_decode(self.decoder, [frames[i] for i in part], chosen)

        with ThreadPoolExecutor(WORKERS) as pool:
            return list(chain.from_iterable(pool.map(run, range(0, len(frames), BATCH))))

    def decode_singly(self, biases: Sequence[Bias] | None) -> list[list[int]]:
        """Decode all clips one at a time with the decoder of the package."""

        def run(i: int) -> list[int]:
            bias = biases[i] if biases else None
            return greedy_decode(self.decoder, self.clips[i].frames, bias).tokens

        with ThreadPoolExecutor(WORKERS) as pool:
            return list(pool.map(run, range(len(self.clips))))

    def decode_compiled(self) -> list[list[int]]:
        """Decode each clip with a model compiled for its list, with the default options."""
        model = onnx.load(DECODER)
        lists = sorted({clip.names for clip in self.clips})

        def run(names: Names) -> dict[str, list[int]]:
            pieces = self.pieces(names)
            trie, size = Trie(pieces.values()), default_code_size(len(pieces))
            compiled = compile_model(model, trie, Boosts(), smaller_layout(trie, size), size)
            decoder = Decoder(compiled.SerializeToString())
            clips = [clip for clip in self.clips if clip.names == names]
            return {clip.name: greedy_decode(decoder, clip.frames).tokens for clip in clips}

        with ThreadPoolExecutor(WORKERS) as pool:
            tokens = {name: ids for part in pool.map(run, lists) for name, ids in part.items()}
        print(f"- compiled {len(lists)} models, one for each distinct list")
        return [tokens[clip.name] for clip in self.clips]

    def texts(self, tokens: Sequence[Sequence[int]]) -> list[str]:
        """Turn tokens into text."""
        return [self.tokenizer.decode(ids) for ids in tokens]

    def tallies(self, texts: Sequence[str]) -> list[Tally]:
        """Score every clip with the names of its call."""
        pairs = zip(self.clips, texts, strict=True)
        return [score(clip.text, text, clip.names) for clip, text in pairs]


def print_row(*cells: object) -> None:
    """Print one Markdown table row."""
    print("|", " | ".join(map(str, cells)), "|", flush=True)


def print_scores(title: str, scored: dict[str, list[Tally]], keep: Sequence[bool]) -> None:
    """Print one row per system for the clips to keep."""
    print(f"\n{title}, {sum(keep)} clips\n")
    print_row("System", "Names found", "False names", "WER, all words", "WER, other words")
    print_row(*["---"] * 5)
    for label, tallies in scored.items():
        summed = total(tally for tally, kept in zip(tallies, keep, strict=True) if kept)
        found = f"{summed.found:,} of {summed.spoken:,} ({rate(summed, 'names found'):.1f}%)"
        errors = (f"{rate(summed, name):.2f}" for name in ("WER, all words", "WER, other words"))
        print_row(label, found, summed.false, *errors)


def print_intervals(scored: dict[str, list[Tally]], calls: Sequence[str]) -> None:
    """Print the 95% interval of the change from the original for each system."""
    print("\nChange from the original, 95% interval\n")
    print_row("System", *RATES)
    print_row(*["---"] * (len(RATES) + 1))
    for label in SYSTEMS:
        ranges = (interval(scored[ORIGINAL], scored[label], calls, name) for name in RATES)
        print_row(label, *(f"{low:+.2f} to {high:+.2f}" for low, high in ranges))


def print_merged_false_names(bench: Bench, texts: dict[str, list[str]]) -> None:
    """Count false names from every call, which the scores with one call list cannot see."""
    names = bench.merged_names()
    print(f"\nFalse names, counted with all {len(names)} names\n")
    for label, written in texts.items():
        pairs = zip(bench.clips, written, strict=True)
        print(f"- {label}: {total(score(c.text, text, names) for c, text in pairs).false}")


def disagreements(first: Sequence[object], second: Sequence[object]) -> int:
    """Count the clips that two ways of decoding write differently."""
    return sum(a != b for a, b in zip(first, second, strict=True))


def save_texts(bench: Bench, split: str, texts: dict[str, list[str]]) -> None:
    """Save the spoken text and the text of every system, for reading."""
    rows = [
        {"clip": clip.name, "spoken": clip.text, **dict(zip(texts, written, strict=True))}
        for clip, *written in zip(bench.clips, *texts.values(), strict=True)
    ]
    path = CACHE / f"{split}.json"
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {path}")


def report(
    bench: Bench, split: str, tokens: dict[str, list[list[int]]], dev_calls: Collection[str]
) -> None:
    """Score every system and print the tables."""
    texts = {label: bench.texts(ids) for label, ids in tokens.items()}
    scored = {label: bench.tallies(written) for label, written in texts.items()}
    calls = [clip.call for clip in bench.clips]
    print_scores(f"All {split} calls", scored, [True] * len(calls))
    unseen = [call not in dev_calls for call in calls]
    if any(unseen):
        print_scores("Calls that are not in dev", scored, unseen)
    print_intervals(scored, calls)
    print_merged_false_names(bench, texts)
    save_texts(bench, split, texts)


def check(
    bench: Bench, tokens: dict[str, list[list[int]]], biases: dict[str, list[Bias] | None]
) -> int:
    """Compare with single decoding and with compiled models, and count the clips that differ."""
    print("\nClips that differ from the batched loop\n")
    failures = 0
    for label, written in tokens.items():
        differing = disagreements(written, bench.decode_singly(biases[label]))
        print(f"- {label}, one clip at a time: {differing}", flush=True)
        failures += differing
    differing = disagreements(tokens[MAIN], bench.decode_compiled())
    print(f"- {MAIN}, compiled models: {differing}")
    return failures + differing


def main() -> int:
    """Run the benchmark on one split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", nargs="?", choices=BENCHMARK_FILES, default="test")
    split = parser.parse_args().split
    tokenizer = load_tokenizer(MODELS_DIR / "tokenizer.json")
    bench = Bench(Decoder(DECODER), tokenizer, load_clips(split))

    names = bench.merged_names()
    refused = [name for name in names if not bench.pieces((name,))]
    print(f"names that the compiler refuses: {len(refused)} of {len(names)}")
    biases = {ORIGINAL: None, **{label: bench.biases(s) for label, s in SYSTEMS.items()}}
    tokens = {label: bench.decode(bias) for label, bias in biases.items()}
    report(bench, split, tokens, call_ids("dev"))
    return min(check(bench, tokens, biases), 1)


if __name__ == "__main__":
    raise SystemExit(main())
