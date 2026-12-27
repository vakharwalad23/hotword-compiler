"""Command line: compile, verify and transcribe."""

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path

import onnx

from hotword_compiler.capitals import capitals_map, fix_capitals
from hotword_compiler.decode import Decoder, Encoder, greedy_decode, read_wav
from hotword_compiler.graph import find_tensors
from hotword_compiler.layouts import compile_model, default_code_size, smaller_layout
from hotword_compiler.tokens import (
    HotwordError,
    load_tokenizer,
    lower_case_variants,
    words_to_pieces,
)
from hotword_compiler.trie import Boosts, Trie, reference_bonus
from hotword_compiler.verify import TOLERANCE, largest_difference, random_history

MODELS_DIR = Path("models")
COMPILED = Path("outputs/decoder_joint-hotwords.onnx")


def _add_hotword_options(parser: argparse.ArgumentParser) -> None:
    """Add the options that describe a hotword list."""
    parser.add_argument("words", nargs="*", metavar="WORD", help="hotword to add")
    parser.add_argument("--words-file", type=Path, help="text file with one hotword per line")
    parser.add_argument("--boost", type=float, default=Boosts.follow, help="bonus b")
    parser.add_argument("--first-boost", type=float, default=Boosts.first, help="bonus b1")
    parser.add_argument(
        "--blank-boost", type=float, default=Boosts.blank, help="bonus for blank inside a name"
    )
    parser.add_argument(
        "--variants",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="also add each name with a small first letter",
    )


def _parser() -> argparse.ArgumentParser:
    """Describe the command line."""
    parser = argparse.ArgumentParser(prog="hotword-compiler", description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--models-dir", type=Path, default=MODELS_DIR, help="downloaded files")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("compile", parents=[common], help="write hotwords into a decoder")
    _add_hotword_options(build)
    build.add_argument("--decoder", type=Path, help="decoder to compile, if not in the models dir")
    build.add_argument("--layout", choices=["auto", "trie", "register"], default="auto")
    build.add_argument("--code-size", type=int, help="code size d of the register layout")
    build.add_argument("--output", "-o", type=Path, default=COMPILED)
    build.set_defaults(run=_compile)

    check = commands.add_parser("verify", parents=[common], help="check a compiled decoder")
    _add_hotword_options(check)
    check.add_argument("--decoder", type=Path, help="original decoder, if not in the models dir")
    check.add_argument("--compiled", type=Path, default=COMPILED)
    check.add_argument("--steps", type=int, default=1000)
    check.set_defaults(run=_verify)

    listen = commands.add_parser("transcribe", parents=[common], help="transcribe WAV files")
    listen.add_argument("audio", nargs="+", type=Path, help="16 kHz mono 16-bit WAV file")
    listen.add_argument("--decoder", type=Path, help="decoder to use, original or compiled")
    listen.add_argument(
        "--fix-case", action="store_true", help="restore capitals with the file next to the decoder"
    )
    listen.set_defaults(run=_transcribe)
    return parser


def _decoder_path(args: argparse.Namespace) -> Path:
    """Return the decoder the user named, or the downloaded one."""
    path: Path = args.decoder or args.models_dir / "decoder_joint-model.onnx"
    return path


def _capitals_path(decoder: Path) -> Path:
    """Return the capitals file that belongs to a decoder."""
    return decoder.with_name(decoder.name.removesuffix(".onnx") + ".capitals.json")


def _read_hotwords(args: argparse.Namespace) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """Collect the pieces of the names and of their lower-case variants."""
    words = list(args.words)
    if args.words_file:
        words += args.words_file.read_text(encoding="utf-8").splitlines()
    tokenizer = load_tokenizer(args.models_dir / "tokenizer.json")
    names = words_to_pieces(tokenizer, words)
    return names, lower_case_variants(tokenizer, names) if args.variants else {}


def _compile(args: argparse.Namespace) -> int:
    """Write a compiled decoder and report what changed."""
    names, variants = _read_hotwords(args)
    for word in (word for word, pieces in names.items() if len(pieces) == 1):
        print(f"warning: {word!r} is a single piece; only --first-boost helps it", file=sys.stderr)
    trie = Trie([*names.values(), *variants.values()])
    code_size = args.code_size or default_code_size(len(names))
    layout = smaller_layout(trie, code_size) if args.layout == "auto" else args.layout
    boosts = Boosts(args.first_boost, args.boost, args.blank_boost)

    original = onnx.load(_decoder_path(args))
    compiled = compile_model(original, trie, boosts, layout, code_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(compiled, args.output)
    _write_capitals(names, _capitals_path(args.output))

    print(
        f"names {len(names)}, lower-case variants {len(variants)}, "
        f"trie nodes {len(trie)}, layout {layout}"
    )
    _print_shapes(original, compiled)
    print(f"wrote {args.output} and {_capitals_path(args.output)}")
    return 0


def _write_capitals(names: Iterable[str], path: Path) -> None:
    """Save the right spelling of each name, without names that cannot be told apart."""
    capitals, clashes = capitals_map(names)
    for clash in clashes:
        listed = ", ".join(clash)
        print(f"warning: {listed} differ only in capitals; --fix-case skips them", file=sys.stderr)
    path.write_text(json.dumps(capitals, indent=2) + "\n", encoding="utf-8")


def _print_shapes(original: onnx.ModelProto, compiled: onnx.ModelProto) -> None:
    """Print the shape of every widened tensor before and after."""
    before, after = (
        {tensor.name: list(tensor.dims) for tensor in model.graph.initializer}
        for model in (original, compiled)
    )
    for name in find_tensors(original.graph):
        print(f"  {name}: {before[name]} -> {after[name]}")


def _verify(args: argparse.Namespace) -> int:
    """Compare a compiled decoder with the reference bonus."""
    names, variants = _read_hotwords(args)
    trie = Trie([*names.values(), *variants.values()])
    boosts = Boosts(args.first_boost, args.boost, args.blank_boost)
    original, compiled = Decoder(_decoder_path(args)), Decoder(args.compiled)
    worst = largest_difference(
        original,
        compiled,
        lambda history: reference_bonus(trie, history, boosts, original.blank + 1),
        random_history(trie, original.blank, args.steps),
    )
    passed = worst < TOLERANCE
    print(f"largest score difference {worst:.2e}: {'ok' if passed else 'MISMATCH'}")
    return 0 if passed else 1


def _transcribe(args: argparse.Namespace) -> int:
    """Print the text of each audio file."""
    capitals: dict[str, str] = {}
    if args.fix_case:
        capitals = json.loads(_capitals_path(_decoder_path(args)).read_text(encoding="utf-8"))
    tokenizer = load_tokenizer(args.models_dir / "tokenizer.json")
    encoder = Encoder(args.models_dir / "nemo128.onnx", args.models_dir / "encoder-model.int8.onnx")
    decoder = Decoder(_decoder_path(args))
    for path in args.audio:
        text = tokenizer.decode(greedy_decode(decoder, encoder(read_wav(path))).tokens)
        text = fix_capitals(text, capitals)
        print(f"{path}: {text}" if len(args.audio) > 1 else text)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one command and turn expected failures into short messages."""
    args = _parser().parse_args(argv)
    try:
        status: int = args.run(args)
    except (HotwordError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return status
