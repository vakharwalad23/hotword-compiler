"""Compare the original model, bias in the decoding loop and compiled models on the same audio."""

import argparse
import io
import re
import subprocess
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import jiwer
import onnx
import pyarrow.parquet as pq
import soundfile
from huggingface_hub import hf_hub_download
from tokenizers import CompiledTokenizer

from hotword_compiler.decode import Decoder, Encoder, greedy_decode, read_wav
from hotword_compiler.layouts import Layout, compile_model, default_code_size
from hotword_compiler.tokens import load_tokenizer, words_to_pieces
from hotword_compiler.trie import Boosts, FloatArray, Trie, reference_bonus

ROOT = Path(__file__).resolve().parent.parent
MODELS, DATA, OUTPUTS = ROOT / "models", ROOT / "data", ROOT / "outputs"
ORIGINAL = MODELS / "decoder_joint-model.onnx"

SPEECH_REPO = "hf-internal-testing/librispeech_asr_dummy"
SPEECH_REVISION = "5be91486e11a2d616f4ec5db8d3fd248585ac07a"
SPEECH_FILE = "clean/validation-00000-of-00001.parquet"

VOICE = "Rishi"
SENTENCES = (
    "We talked about {} this morning.",
    "Can you send me the notes on {} before lunch?",
    "{} is the first item on the list.",
)
TEST_NAMES = (
    *("Zerodha", "Bhavnagar", "Qwen", "Razorpay", "Nykaa", "Groww", "Swiggy", "Vadodara"),
    *("Coimbatore", "Thiruvananthapuram", "Kolhapur", "Ujjain", "Jamshedpur", "Meesho"),
    *("Kubernetes", "PostgreSQL", "Supabase", "Vercel", "Mistral", "Grafana"),
)
TUNING_NAMES = (
    *("Zomato", "Paytm", "Flipkart", "Rajkot", "Visakhapatnam", "Gorakhpur"),
    *("Terraform", "Redis", "Cloudflare", "Hasura"),
)
DEFAULT_BOOSTS = Boosts()
TUNING_BOOSTS = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0)

NAME_COLUMNS = ("Names correct (strict)", "Names correct (loose)")

# Made-up place names that lengthen the list without touching the test names.
PREFIXES = (
    *("Aman", "Badri", "Chandra", "Dev", "Durga", "Fateh", "Ganga", "Gopal", "Hari", "Indra"),
    *("Jagat", "Jai", "Kali", "Kanak", "Kesar", "Lakshmi", "Madan", "Mahi", "Mangal", "Moti"),
    *("Nanda", "Narayan", "Nila", "Padma", "Pratap", "Raghu", "Raja", "Ram", "Ratan", "Rudra"),
    *("Sagar", "Shanti", "Shiv", "Sita", "Soma", "Sultan", "Surya", "Tara", "Uday", "Vijay"),
)
SUFFIXES = (
    *("nagar", "pur", "garh", "abad", "ganj", "wadi", "kot", "gaon", "palli", "puram", "khed"),
    *("ghat", "tal", "sar", "halli", "guda", "vihar", "bagh", "mandi", "patnam", "dih", "khurd"),
    *("pet", "wara", "kheda"),
)

SYSTEMS: tuple[tuple[int, tuple[Layout, ...]], ...] = (
    (20, ("trie", "register")),
    (200, ("trie", "register")),
    (1000, ("register",)),
)


@dataclass(frozen=True)
class Clip:
    """Encoder frames of one recording and the text that was spoken."""

    frames: FloatArray
    text: str


@dataclass(frozen=True)
class Result:
    """What one system wrote for each clip, and how long a step took."""

    tokens: list[list[int]]
    texts: list[str]
    step_ms: float


@dataclass(frozen=True)
class System:
    """A decoder, with bias in the loop if a trie is given."""

    decoder: Decoder
    trie: Trie | None = None
    boosts: Boosts = DEFAULT_BOOSTS

    def bonus(self, history: Sequence[int]) -> FloatArray:
        """Return the bias for the next token."""
        assert self.trie is not None
        return reference_bonus(self.trie, history, self.boosts, self.decoder.blank + 1)

    def run(self, clips: Sequence[Clip], tokenizer: CompiledTokenizer) -> Result:
        """Decode every clip."""
        bias = self.bonus if self.trie else None
        tokens, step_ms = [], []
        for clip in clips:
            start = time.perf_counter()
            transcript = greedy_decode(self.decoder, clip.frames, bias)
            step_ms.append(1000 * (time.perf_counter() - start) / transcript.steps)
            tokens.append(transcript.tokens)
        # The median over clips ignores short bursts of other load on the machine.
        return Result(tokens, [tokenizer.decode(t) for t in tokens], median(step_ms))


def longer_list(count: int) -> list[str]:
    """Extend the test names to a list of the given length."""
    extra = [prefix + suffix for suffix in SUFFIXES for prefix in PREFIXES]
    return [*TEST_NAMES, *extra][:count]


def spoken_clips(names: Sequence[str], encoder: Encoder) -> list[Clip]:
    """Speak each name in every sentence with the macOS voice."""
    folder = DATA / "synthetic" / VOICE
    folder.mkdir(parents=True, exist_ok=True)
    texts = {
        folder / f"{name}-{i}.wav": sentence.format(name)
        for name in names
        for i, sentence in enumerate(SENTENCES)
    }
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(speak, texts, texts.values()))
    return [Clip(encoder(read_wav(path)), text) for path, text in texts.items()]


def speak(path: Path, text: str) -> None:
    """Write one synthetic clip, unless it exists."""
    if not path.exists():
        command = ["say", "-v", VOICE, "--data-format=LEI16@16000", "-o", str(path), text]
        subprocess.run(command, check=True)


def ordinary_clips(encoder: Encoder) -> list[Clip]:
    """Load the 73 LibriSpeech clips."""
    path = hf_hub_download(
        SPEECH_REPO, SPEECH_FILE, repo_type="dataset", revision=SPEECH_REVISION, local_dir=DATA
    )
    rows = pq.read_table(path, columns=["audio", "text"]).to_pylist()
    sounds = [soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")[0] for row in rows]
    return [Clip(encoder(s), row["text"]) for s, row in zip(sounds, rows, strict=True)]


def local_clips(encoder: Encoder) -> list[Clip]:
    """Load private recordings listed in data/local/transcripts.txt as `file.wav<TAB>text`."""
    listing = DATA / "local" / "transcripts.txt"
    if not listing.exists():
        return []
    rows = [r.split("\t", 1) for r in listing.read_text(encoding="utf-8").splitlines() if r.strip()]
    return [Clip(encoder(read_wav(listing.parent / name)), text.strip()) for name, text in rows]


def count_names(
    names: Sequence[str], clips: Sequence[Clip], texts: Sequence[str]
) -> tuple[str, str]:
    """Count the spoken names that are spelled exactly: strict (no repeated part) and loose."""
    spoken = [
        (name, clip.text, text)
        for clip, text in zip(clips, texts, strict=True)
        for name in names
        if has_word(name, clip.text)
    ]
    loose = [row for row in spoken if has_word(row[0], row[2])]
    strict = [row for row in loose if not repeats_part(*row)]
    return f"{len(strict)} of {len(spoken)}", f"{len(loose)} of {len(spoken)}"


def repeats_part(name: str, spoken: str, text: str) -> bool:
    """Tell whether the name is followed by a part of itself that was not spoken there."""
    following = rf"(?<!\w){re.escape(name)}\W+(\w+)"
    expected = [word.lower() for word in re.findall(following, spoken)]
    found = [word.lower() for word in re.findall(following, text)]
    return any(word in name.lower() and word not in expected for word in found)


def has_word(word: str, text: str) -> bool:
    """Tell whether a text contains a word on its own."""
    return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text) is not None


def word_error_rate(clips: Sequence[Clip], texts: Sequence[str]) -> float:
    """Return WER in percent, ignoring case and punctuation."""
    return 100 * jiwer.wer([plain(c.text) for c in clips], [plain(t) for t in texts])


def plain(text: str) -> str:
    """Keep lower-case words and apostrophes."""
    return " ".join(re.sub(r"[^\w' ]", " ", text.lower()).split())


def changed(before: Sequence[object], after: Sequence[object]) -> int:
    """Count the positions that differ."""
    return sum(a != b for a, b in zip(before, after, strict=True))


def print_row(*cells: object) -> None:
    """Print one Markdown table row."""
    print("|", " | ".join(map(str, cells)), "|", flush=True)


def tune(encoder: Encoder, tokenizer: CompiledTokenizer) -> None:
    """Show how the boost trades names for ordinary text on the tuning names."""
    names, ordinary = spoken_clips(TUNING_NAMES, encoder), ordinary_clips(encoder)
    decoder = Decoder(ORIGINAL)
    trie = Trie(words_to_pieces(tokenizer, TUNING_NAMES).values())
    systems = {f"{b:g}": System(decoder, trie, Boosts(follow=b)) for b in TUNING_BOOSTS}
    before = System(decoder).run(ordinary, tokenizer).texts
    print_row("Boost b", *NAME_COLUMNS, "Ordinary texts changed")
    print_row(*["---"] * 4)
    for label, system in {"none": System(decoder), **systems}.items():
        spelled = count_names(TUNING_NAMES, names, system.run(names, tokenizer).texts)
        print_row(label, *spelled, changed(before, system.run(ordinary, tokenizer).texts))


def compare(encoder: Encoder, tokenizer: CompiledTokenizer) -> int:
    """Print the results and count the clips where a compiled model and the loop disagree."""
    groups = {"names": spoken_clips(TEST_NAMES, encoder), "ordinary": ordinary_clips(encoder)}
    if local := local_clips(encoder):
        groups["local"] = local
    original = Decoder(ORIGINAL)

    def run(system: System) -> dict[str, Result]:
        return {name: system.run(clips, tokenizer) for name, clips in groups.items()}

    before = run(System(original))
    results = {"original": (before, ORIGINAL, original.state_size)}
    disagreements = 0
    for count, layouts in SYSTEMS:
        trie = Trie(words_to_pieces(tokenizer, longer_list(count)).values())
        loop = run(System(original, trie))
        results[f"loop, {count} names"] = (loop, ORIGINAL, original.state_size)
        for layout in layouts:
            path = OUTPUTS / f"decoder_joint-{layout}-{count}.onnx"
            size = default_code_size(count)
            onnx.save(compile_model(onnx.load(ORIGINAL), trie, DEFAULT_BOOSTS, layout, size), path)
            decoder = Decoder(path)
            compiled = run(System(decoder))
            results[f"{layout}, {count} names"] = (compiled, path, decoder.state_size)
            disagreements += sum(changed(loop[g].tokens, compiled[g].tokens) for g in groups)

    print_row(
        *("System", *NAME_COLUMNS, "WER % names", "WER % ordinary", "Ordinary texts changed"),
        *("ms per step", "MB", "State size"),
    )
    print_row(*["---"] * 9)
    for label, (result, path, state) in results.items():
        ordinary = result["ordinary"]
        print_row(
            label,
            *count_names(TEST_NAMES, groups["names"], result["names"].texts),
            f"{word_error_rate(groups['names'], result['names'].texts):.2f}",
            f"{word_error_rate(groups['ordinary'], ordinary.texts):.2f}",
            f"{changed(before['ordinary'].texts, ordinary.texts)} of {len(ordinary.texts)}",
            f"{ordinary.step_ms:.2f}",
            f"{path.stat().st_size / 1e6:.1f}",
            state,
        )
    if local:
        print_local(local, {label: result["local"] for label, (result, _, _) in results.items()})
    total = sum(len(clips) for clips in groups.values())
    print(f"\nClips where a compiled model and the loop disagree: {disagreements} ({total} clips)")
    return disagreements


def print_local(clips: Sequence[Clip], results: dict[str, Result]) -> None:
    """Print the results on private recordings."""
    print("\nLocal recordings\n")
    print_row("System", *NAME_COLUMNS, "WER %", "Texts changed")
    print_row(*["---"] * 5)
    for label, result in results.items():
        spelled = count_names(TEST_NAMES, clips, result.texts)
        errors = word_error_rate(clips, result.texts)
        differing = changed(results["original"].texts, result.texts)
        print_row(label, *spelled, f"{errors:.2f}", differing)


def main() -> int:
    """Run the comparison, or the boost sweep on the tuning names."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune", action="store_true", help="sweep the boost on the tuning names")
    args = parser.parse_args()
    OUTPUTS.mkdir(exist_ok=True)
    encoder = Encoder(MODELS / "nemo128.onnx", MODELS / "encoder-model.int8.onnx")
    tokenizer = load_tokenizer(MODELS / "tokenizer.json")
    if args.tune:
        tune(encoder, tokenizer)
        return 0
    return min(compare(encoder, tokenizer), 1)


if __name__ == "__main__":
    raise SystemExit(main())
