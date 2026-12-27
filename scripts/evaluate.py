"""Compare the original model, bias in the decoding loop and compiled models on the same audio."""

import argparse
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median

import onnx
from clips import (
    NEW_NAMES,
    TEST_NAMES,
    TUNING_NAMES,
    Clip,
    local_clips,
    longer_list,
    look_alike_clips,
    name_clips,
    ordinary_clips,
)
from scores import count_names, deletions, last_piece_frame, word_error_rate
from tokenizers import CompiledTokenizer

from hotword_compiler.capitals import capitals_map, fix_capitals
from hotword_compiler.decode import Bias, Decoder, Encoder, Transcript, greedy_decode
from hotword_compiler.layouts import Layout, compile_model, default_code_size
from hotword_compiler.tokens import load_tokenizer, lower_case_variants, words_to_pieces
from hotword_compiler.trie import Boosts, FloatArray, Trie, reference_bonus

MODELS = Path(__file__).resolve().parent.parent / "models"
ORIGINAL = MODELS / "decoder_joint-model.onnx"
LAYOUTS: tuple[Layout, ...] = ("trie", "register")

TRACED = "PostgreSQL"
TUNING_BOOSTS = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0)
TUNING_BLANKS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
COSTS: tuple[tuple[int, Layout], ...] = (
    *((count, layout) for count in (20, 200) for layout in LAYOUTS),
    (1000, "register"),
)
NAME_COLUMNS = (
    *("Strict correct", "Exact capitals", "Exact with --fix-case", "Repeats"),
    *("Early by, mean", "Early by, largest"),
)


@dataclass(frozen=True)
class Setting:
    """What a hotword list is compiled with."""

    variants: bool
    boosts: Boosts


# The default is 0, because the tuning names gave no repeats; 5 shows what the option does.
BLANK = 5.0
SETTINGS = {
    "v0.1": Setting(False, Boosts(blank=0)),
    "variants only": Setting(True, Boosts(blank=0)),
    "blank bonus only": Setting(False, Boosts(blank=BLANK)),
    "both": Setting(True, Boosts(blank=BLANK)),
}


@dataclass(frozen=True)
class Result:
    """What one system wrote for each clip, and how long a step took."""

    transcripts: list[Transcript]
    texts: list[str]
    step_ms: float

    @property
    def tokens(self) -> list[list[int]]:
        """Return the tokens of each clip."""
        return [transcript.tokens for transcript in self.transcripts]


@dataclass
class Bench:
    """The model files, and a count of the clips where a compiled model and the loop disagree."""

    encoder: Encoder
    tokenizer: CompiledTokenizer
    decoder: Decoder
    model: onnx.ModelProto
    compared: int = field(default=0, init=False)
    disagreements: int = field(default=0, init=False)

    def trie(self, names: Sequence[str], variants: bool) -> Trie:
        """Build the trie of a list."""
        pieces = words_to_pieces(self.tokenizer, names)
        extra = lower_case_variants(self.tokenizer, pieces) if variants else {}
        return Trie([*pieces.values(), *extra.values()])

    def original(self, clips: Sequence[Clip]) -> Result:
        """Decode with the original model."""
        return self.decode(self.decoder, clips)

    def loop(self, names: Sequence[str], setting: Setting, clips: Sequence[Clip]) -> Result:
        """Decode with the original model and the bias in the loop."""
        trie = self.trie(names, setting.variants)

        def bias(history: Sequence[int]) -> FloatArray:
            return reference_bonus(trie, history, setting.boosts, self.decoder.blank + 1)

        return self.decode(self.decoder, clips, bias)

    def checked(self, names: Sequence[str], setting: Setting, clips: Sequence[Clip]) -> Result:
        """Decode with the loop, and count the clips that a compiled model writes differently."""
        loop = self.loop(names, setting, clips)
        for layout in LAYOUTS:
            compiled = self.decode(Decoder(self.compiled(names, setting, layout)), clips)
            self.compared += len(clips)
            self.disagreements += changed(loop.tokens, compiled.tokens)
        return loop

    def compiled(self, names: Sequence[str], setting: Setting, layout: Layout) -> bytes:
        """Compile a list."""
        trie, size = self.trie(names, setting.variants), default_code_size(len(names))
        return compile_model(self.model, trie, setting.boosts, layout, size).SerializeToString()

    def decode(self, decoder: Decoder, clips: Sequence[Clip], bias: Bias | None = None) -> Result:
        """Decode every clip."""
        transcripts, step_ms = [], []
        for clip in clips:
            start = time.perf_counter()
            transcripts.append(greedy_decode(decoder, clip.frames, bias))
            step_ms.append(1000 * (time.perf_counter() - start) / transcripts[-1].steps)
        texts = [self.tokenizer.decode(t.tokens) for t in transcripts]
        # The median over clips ignores short bursts of other load on the machine.
        return Result(transcripts, texts, median(step_ms))


def changed(before: Sequence[object], after: Sequence[object]) -> int:
    """Count the positions that differ."""
    return sum(a != b for a, b in zip(before, after, strict=True))


def print_header(title: str, *columns: str) -> None:
    """Start a Markdown table."""
    print(f"\n{title}\n")
    print_row(*columns)
    print_row(*["---"] * len(columns))


def print_row(*cells: object) -> None:
    """Print one Markdown table row."""
    print("|", " | ".join(map(str, cells)), "|", flush=True)


def name_cells(
    bench: Bench, names: Sequence[str], clips: Sequence[Clip], before: Result, after: Result
) -> list[str]:
    """Fill the columns that describe the names in one result."""
    spoken = [clip.text for clip in clips]
    capitals, _ = capitals_map(names)
    counts = count_names(names, spoken, after.texts)
    fixed = count_names(names, spoken, [fix_capitals(text, capitals) for text in after.texts])
    early = frames_early(bench, names, clips, before, after)
    return [
        f"{counts.strict} of {counts.spoken}",
        *(str(count) for count in (counts.exact, fixed.exact, counts.repeats)),
        *((f"{mean(early):.1f}", str(max(early))) if early else ("-", "-")),
    ]


def frames_early(
    bench: Bench, names: Sequence[str], clips: Sequence[Clip], before: Result, after: Result
) -> list[int]:
    """Measure how much earlier each name is finished, where both results spell it."""
    early = []
    for clip, *pair in zip(clips, before.transcripts, after.transcripts, strict=True):
        for name in (name for name in names if name in clip.text):
            old, new = (last_piece_frame(name, transcript, bench.tokenizer) for transcript in pair)
            if old is not None and new is not None:
                early.append(old - new)
    return early


def tune(bench: Bench) -> None:
    """Show what each boost and each blank boost does on the tuning names."""
    clips, ordinary = name_clips(TUNING_NAMES, bench.encoder), ordinary_clips(bench.encoder)
    before, before_ordinary = bench.original(clips), bench.original(ordinary)

    def row(label: str, setting: Setting) -> None:
        after = bench.loop(TUNING_NAMES, setting, clips)
        texts = bench.loop(TUNING_NAMES, setting, ordinary).texts
        cells = name_cells(bench, TUNING_NAMES, clips, before, after)
        print_row(label, *cells, changed(before_ordinary.texts, texts))

    columns = (*NAME_COLUMNS, "Ordinary texts changed")
    print_header("Boost, without variants and blank bonus", "Boost b", *columns)
    print_row("none", *name_cells(bench, TUNING_NAMES, clips, before, before), 0)
    for boost in TUNING_BOOSTS:
        row(f"{boost:g}", Setting(False, Boosts(follow=boost, blank=0)))
    print_header("Blank boost, with variants", "Blank boost", *columns)
    for blank in TUNING_BLANKS:
        row(f"{blank:g}", Setting(True, Boosts(blank=blank)))


def compare_names(bench: Bench) -> None:
    """Compare the settings on the test names, the new names and private recordings."""
    for title, names, clips in (
        ("Test names", TEST_NAMES, name_clips(TEST_NAMES, bench.encoder)),
        ("New names", NEW_NAMES, name_clips(NEW_NAMES, bench.encoder)),
        ("Local recordings", TEST_NAMES, local_clips(bench.encoder)),
    ):
        if not clips:
            print(f"\n{title}: none in data/local/")
            continue
        spoken = [clip.text for clip in clips]
        before = bench.original(clips)
        print_header(title, "Setting", *NAME_COLUMNS, "WER %")
        for label, setting in (("original", None), *SETTINGS.items()):
            after = bench.checked(names, setting, clips) if setting else before
            cells = name_cells(bench, names, clips, before, after)
            print_row(label, *cells, f"{word_error_rate(spoken, after.texts):.2f}")


def compare_speech(bench: Bench) -> None:
    """Compare the settings on ordinary speech and on look-alike phrases."""
    clips = ordinary_clips(bench.encoder)
    spoken = [clip.text for clip in clips]
    before = bench.original(clips)
    columns = ("Names", "Setting", "WER %", "Deletions", "Texts changed")
    print_header("Ordinary speech", *columns)

    def row(count: int, label: str, after: Result) -> None:
        errors = f"{word_error_rate(spoken, after.texts):.2f}", deletions(spoken, after.texts)
        print_row(count, label, *errors, f"{changed(before.texts, after.texts)} of {len(clips)}")

    row(0, "original", before)
    for count in (20, 200):
        for label, setting in SETTINGS.items():
            row(count, label, bench.checked(longer_list(count), setting, clips))

    phrases = look_alike_clips(bench.encoder)
    before = bench.original(phrases)
    names = [*TEST_NAMES, *NEW_NAMES]
    print_header(f"Look-alike phrases, {len(names)} names", "Setting", "Changed", "Before -> after")
    for label, setting in SETTINGS.items():
        after = bench.checked(names, setting, phrases)
        pairs = zip(before.texts, after.texts, strict=True)
        differing = [f"{old} -> {new}" for old, new in pairs if old != new]
        print_row(label, f"{len(differing)} of {len(phrases)}", "<br>".join(differing))


def compare_cost(bench: Bench) -> None:
    """Measure the time per step and the size of compiled models with the default settings."""
    clips = ordinary_clips(bench.encoder)
    setting = SETTINGS["variants only"]
    print_header("Cost", "System", "ms per step", "MB", "State size")
    megabytes = f"{ORIGINAL.stat().st_size / 1e6:.1f}"
    before = bench.original(clips)
    print_row("original", f"{before.step_ms:.2f}", megabytes, bench.decoder.state_size)
    for count, layout in COSTS:
        model = bench.compiled(longer_list(count), setting, layout)
        decoder = Decoder(model)
        result = bench.decode(decoder, clips)
        megabytes = f"{len(model) / 1e6:.1f}"
        label = f"{layout}, {count} names"
        print_row(label, f"{result.step_ms:.2f}", megabytes, decoder.state_size)


def trace(bench: Bench) -> None:
    """Show frame by frame when each setting writes the pieces of one clip."""
    clips = name_clips([TRACED], bench.encoder)[:1]
    results = {"original": bench.original(clips)}
    for label in ("variants only", "both"):
        results[label] = bench.loop(TEST_NAMES, SETTINGS[label], clips)
    print_header(clips[0].text, "Frame", *results)
    written = [pieces_by_frame(bench, result.transcripts[0]) for result in results.values()]
    for frame in sorted(set().union(*written)):
        print_row(frame, *(pieces.get(frame, "") for pieces in written))


def pieces_by_frame(bench: Bench, transcript: Transcript) -> dict[int, str]:
    """Join the pieces that were written on each frame."""
    pieces: dict[int, str] = {}
    for frame, token in zip(transcript.frames, transcript.tokens, strict=True):
        piece = (bench.tokenizer.id_to_token(token) or "").replace("\u2581", "_")
        pieces[frame] = f"{pieces.get(frame, '')} `{piece}`".strip()
    return pieces


PARTS: dict[str, Callable[[Bench], None]] = {
    "tune": tune,
    "names": compare_names,
    "speech": compare_speech,
    "cost": compare_cost,
    "trace": trace,
}


def main() -> int:
    """Run the chosen parts of the evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="+", choices=PARTS, help="tables to print")
    args = parser.parse_args()
    bench = Bench(
        Encoder(MODELS / "nemo128.onnx", MODELS / "encoder-model.int8.onnx"),
        load_tokenizer(MODELS / "tokenizer.json"),
        Decoder(ORIGINAL),
        onnx.load(ORIGINAL),
    )
    for part in args.parts:
        PARTS[part](bench)
    if bench.compared:
        found = f"{bench.disagreements} of {bench.compared}"
        print(f"\nClips where a compiled model and the loop disagree: {found}")
    return min(bench.disagreements, 1)


if __name__ == "__main__":
    raise SystemExit(main())
