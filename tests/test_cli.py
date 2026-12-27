import json
from pathlib import Path

import numpy as np
import pytest

from hotword_compiler import cli
from hotword_compiler.cli import main
from hotword_compiler.decode import Transcript


def run(command: str, folder: Path, *extra: str) -> int:
    return main([command, "--models-dir", str(folder), *extra])


@pytest.mark.parametrize("layout", ["auto", "trie", "register"])
def test_compile_then_verify(tiny_dir: Path, layout: str) -> None:
    words = tiny_dir / "words.txt"
    words.write_text("abc\nabd\n")
    out = str(tiny_dir / "outputs" / "compiled.onnx")
    listed = ["--words-file", str(words), "xyz"]
    assert run("compile", tiny_dir, *listed, "--layout", layout, "-o", out) == 0
    assert run("verify", tiny_dir, *listed, "--compiled", out) == 0
    assert run("verify", tiny_dir, *listed, "--compiled", out, "--boost", "7.5") == 1


def test_compiled_model_is_refused(tiny_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = str(tiny_dir / "compiled.onnx")
    assert run("compile", tiny_dir, "abc", "-o", out) == 0
    assert run("compile", tiny_dir, "abc", "--decoder", out) == 2
    assert "already has hotwords" in capsys.readouterr().err


def test_single_piece_word_warns(tiny_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run("compile", tiny_dir, "a", "bc", "-o", str(tiny_dir / "out.onnx")) == 0
    assert "warning: 'a' is a single piece" in capsys.readouterr().err


def test_empty_list_fails(tiny_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run("compile", tiny_dir) == 2
    assert "at least one hotword" in capsys.readouterr().err


def test_missing_model_fails(tmp_path: Path) -> None:
    assert run("compile", tmp_path, "abc") == 2


def test_variants_are_off_unless_turned_on(
    tiny_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = str(tiny_dir / "compiled.onnx")
    assert run("compile", tiny_dir, "Abc", "-o", out, "--variants") == 0
    assert "names 1, lower-case variants 1, trie nodes 6" in capsys.readouterr().out
    assert run("verify", tiny_dir, "Abc", "--compiled", out, "--variants") == 0
    assert run("verify", tiny_dir, "Abc", "--compiled", out) == 1
    for extra in ([], ["--no-variants"]):
        assert run("compile", tiny_dir, "Abc", "-o", out, *extra) == 0
        assert "names 1, lower-case variants 0, trie nodes 4" in capsys.readouterr().out
        assert run("verify", tiny_dir, "Abc", "--compiled", out, *extra) == 0


def test_blank_boost_reaches_the_model(tiny_dir: Path) -> None:
    out = str(tiny_dir / "compiled.onnx")
    assert run("compile", tiny_dir, "abc", "-o", out, "--blank-boost", "3") == 0
    assert run("verify", tiny_dir, "abc", "--compiled", out, "--blank-boost", "3") == 0
    assert run("verify", tiny_dir, "abc", "--compiled", out, "--blank-boost", "2.5") == 1


@pytest.mark.parametrize("value", ["-1", "8"])
def test_blank_boost_out_of_range_is_refused(
    tiny_dir: Path, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    assert run("compile", tiny_dir, "abc", f"--blank-boost={value}") == 2
    assert "blank boost" in capsys.readouterr().err


def test_compile_writes_the_capitals_next_to_the_model(
    tiny_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tiny_dir / "compiled.onnx"
    assert run("compile", tiny_dir, "abC", "bcA", "BCa", "-o", str(out)) == 0
    written = json.loads((tiny_dir / "compiled.capitals.json").read_text())
    assert written == {"abc": "abC"}
    assert "warning: bcA, BCa differ only in capitals" in capsys.readouterr().err


def test_fix_case_needs_the_capitals_file(
    tiny_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("transcribe", tiny_dir, "clip.wav", "--fix-case") == 2
    assert "decoder_joint-model.capitals.json" in capsys.readouterr().err


def test_fix_case_corrects_the_text(
    tiny_dir: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "Encoder", lambda *_: lambda _: np.zeros((1, 6), np.float32))
    monkeypatch.setattr(cli, "read_wav", lambda _: np.zeros(1, np.float32))
    monkeypatch.setattr(cli, "greedy_decode", lambda *_: Transcript([1, 2, 3], [0, 0, 0], 1))
    out = str(tiny_dir / "compiled.onnx")
    assert run("compile", tiny_dir, "Abc", "-o", out) == 0
    capsys.readouterr()
    for extra, expected in ([], "abc\n"), (["--fix-case"], "Abc\n"):
        assert run("transcribe", tiny_dir, "clip.wav", "--decoder", out, *extra) == 0
        assert capsys.readouterr().out == expected


def test_each_model_name_has_its_own_capitals_file(tiny_dir: Path) -> None:
    for version in ("0.1", "0.2"):
        assert run("compile", tiny_dir, "abc", "-o", str(tiny_dir / f"names-{version}")) == 0
        assert (tiny_dir / f"names-{version}.capitals.json").exists()
