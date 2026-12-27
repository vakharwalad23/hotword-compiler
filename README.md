# hotword-compiler

Writes a list of names into the weights of the NVIDIA Parakeet TDT 0.6B v3 speech model, so that it
spells them better. There is no training and no change to the decoding code: the output is an ordinary
ONNX file with the same nodes, inputs and outputs, and only some tensors are wider.

## Before and after

The same synthetic clip, with the original decoder and with one compiled for "Zerodha", "Coimbatore"
and "Swiggy":

| Decoder | Text |
| --- | --- |
| original | Can you send me the notes on Coimbat tour before lunch? |
| compiled | Can you send me the notes on Coimbatore before lunch? |

## Install

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Everything runs on the CPU.

```sh
git clone https://github.com/vakharwalad23/hotword-compiler.git
cd hotword-compiler
uv sync
uv run python scripts/download_models.py
```

The last command downloads about 710 MB into `models/`.

## Quick start

Compile a list of names, and check the result against the reference bonus:

```sh
uv run hotword-compiler compile Zerodha Coimbatore Swiggy
uv run hotword-compiler verify Zerodha Coimbatore Swiggy
```

The compiled decoder is `outputs/decoder_joint-hotwords.onnx`. Transcribe a 16 kHz mono WAV file with the
original decoder and with the compiled one. On macOS, `say` can make a test clip:

```sh
say -v Rishi --data-format=LEI16@16000 -o outputs/clip.wav "Can you send me the notes on Coimbatore before lunch?"
uv run hotword-compiler transcribe outputs/clip.wav
uv run hotword-compiler transcribe --decoder outputs/decoder_joint-hotwords.onnx outputs/clip.wav
```

Useful options of `compile`:

- `--words-file names.txt` reads one name per line.
- `--boost` sets the bonus for continuing a name (default 8), and `--first-boost` the bonus for starting
  one (default 0). Give `verify` the same values.
- `--layout trie` or `--layout register` overrides the automatic choice.

To use the compiled decoder in another program, replace `decoder_joint-model.onnx` with it, and read the
state size from the model input `input_states_1`.

## Results

`loop` is the same bonus added by code in the decoding loop. `trie` and `register` are the two ways to
write it into the weights. The compiled models gave exactly the same tokens as the loop on all 133 clips.

| System | Names correct (strict) | Names correct (loose) | WER % names | WER % ordinary | Ordinary texts changed | ms per step | MB | State size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original | 11 of 60 | 11 of 60 | 12.50 | 3.74 | 0 of 73 | 0.54 | 72.5 | 640 |
| loop, 20 names | 30 of 60 | 33 of 60 | 7.50 | 3.74 | 0 of 73 | 0.49 | 72.5 | 640 |
| trie, 20 names | 30 of 60 | 33 of 60 | 7.50 | 3.74 | 0 of 73 | 0.55 | 84.8 | 723 |
| register, 20 names | 30 of 60 | 33 of 60 | 7.50 | 3.74 | 0 of 73 | 1.27 | 165.9 | 1408 |
| loop, 200 names | 30 of 60 | 33 of 60 | 7.50 | 3.74 | 3 of 73 | 0.47 | 72.5 | 640 |
| trie, 200 names | 30 of 60 | 33 of 60 | 7.50 | 3.74 | 3 of 73 | 1.21 | 160.9 | 1248 |
| register, 200 names | 30 of 60 | 33 of 60 | 7.50 | 3.74 | 3 of 73 | 1.40 | 180.6 | 1408 |
| loop, 1000 names | 30 of 60 | 33 of 60 | 7.50 | 3.74 | 3 of 73 | 0.47 | 72.5 | 640 |
| register, 1000 names | 30 of 60 | 33 of 60 | 7.50 | 3.74 | 3 of 73 | 2.11 | 256.0 | 1664 |

- **The name clips are synthetic.** They are 20 Indian and tech names in 3 sentences each, spoken by one
  macOS voice (Rishi, Indian English). Real speakers will give different numbers.
- The ordinary clips are 73 real recordings from LibriSpeech, in
  `hf-internal-testing/librispeech_asr_dummy`.
- The loose count needs the exact name in the text, case included. The strict count also rejects a name
  with a part of it repeated right after it. The difference is "PostgreSQL SQL", which the boost caused
  in all 3 "PostgreSQL" clips. WER ignores case and punctuation.
- The lists of 200 and 1000 names are the 20 test names plus made-up place names.
- Times are from the CPU of an Apple M5 Pro. They vary from run to run.

The default boost was checked on 10 other names, which are not in the test:

| Boost b | Names correct (strict) | Names correct (loose) | Ordinary texts changed |
| --- | --- | --- | --- |
| none | 8 of 30 | 8 of 30 | 0 |
| 2 | 16 of 30 | 16 of 30 | 0 |
| 4 | 18 of 30 | 18 of 30 | 0 |
| 6 | 20 of 30 | 20 of 30 | 0 |
| 8 | 21 of 30 | 21 of 30 | 0 |
| 10 | 21 of 30 | 21 of 30 | 0 |
| 12 | 21 of 30 | 21 of 30 | 1 |

`uv run python scripts/evaluate.py` prints the first table and `--tune` the second. The script needs macOS
for the synthetic voice. To add your own recordings of the test names, put 16 kHz mono WAV files in
`data/local/`, with a `transcripts.txt` that has one `file.wav<TAB>text` line per clip.

## Limits

- Boosting can write a name before it is fully spoken. Names with many short pieces, such as PostgreSQL, may then repeat their ending, and word timestamps for boosted names can be up to about 0.5 s early.
- If the model gets the first piece of a name wrong ("Qwen" heard as "Quen"), nothing gets boosted.
  Raising `--first-boost` helps, but it changes more ordinary text.
- A name that is a single piece can only be helped by `--first-boost`. `compile` warns about it.
- The bonus is not taken back when a name is started but not finished. With 200 names, "Ruggedau"
  became "Raghun" in one ordinary clip.
- The end of a name can be written twice, as in "PostgreSQL SQL".
- Long lists make each decoder step slower.
- A runtime that hard-codes a state size of 640 needs that number changed.
- Only the float32 decoder can be compiled.

## How it works

1. The names are split into token pieces and stored in a trie.
2. New embedding columns and LSTM units keep track of which names have been started.
3. New units in the joint network add a bonus to the pieces that continue those names.
4. The new weights are calculated, not trained, and the old units never see the new ones.
5. The scores therefore equal the original scores plus the usual hotword bonus.

[docs/IDEA.md](docs/IDEA.md) explains the idea in plain words. [docs/METHOD.md](docs/METHOD.md) has the
formulas, the tensor shapes and the reason why each layout is exact.

## Next steps

Not in this version:

- Core ML export for FluidAudio
- int8 output, which needs one scale per channel, because one scale per tensor broke it
- a script lock for Parakeet v3
- a boost per name
- a cancel score for broken matches
- tests on public sets of real speech
- a port of the compiler to the Blood language, with this version as its test oracle

## Licence and attribution

The code is under the [MIT licence](LICENSE). It does not cover the model.

The model is [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) by NVIDIA, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The ONNX files are the
[export by istupakov](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx), under the same licence.
A compiled decoder is a modified version of that model. If you share one, credit NVIDIA, link the licence
and say that you changed the weights.
