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
  one (default 0).
- `--variants` also adds each name with a small first letter. This helps when the model hears "PhonePe" as
  "phone pay", and the output then reads "phonePe". It is off by default, see [Results](#results).
- `--blank-boost` gives blank, which means "wait", a bonus while a name is in progress (default 0). A value
  of 5 stops repeats such as "PostgreSQL SQL", but some names then lose their last piece. It must be
  below `--boost`.
- `--layout trie` or `--layout register` overrides the automatic choice.

Give `verify` the same names, boosts and `--variants` as `compile`.

`compile` also writes `outputs/decoder_joint-hotwords.capitals.json`, which maps the lower case of each name
to its right spelling. `transcribe --fix-case` uses it to correct whole words, so "phonePe" becomes
"PhonePe". **This step is ordinary text code. It is not part of the weights**, and another program that
runs the compiled decoder has to do it itself. Two names that differ only in capitals are left out.

To use the compiled decoder in another program, replace `decoder_joint-model.onnx` with it, and read the
state size from the model input `input_states_1`.

## Results

The tables use these settings. "v0.1" is the default: no variants and no blank bonus.
"Variants only" is `--variants`, "blank bonus only" is `--blank-boost 5`, and "both" is the two together.

**Neither new option is on by default**, because each one failed its check:

- The variants spelled 2 more new names, but they raised WER on ordinary speech from 3.74 to 4.00 with 20
  names. The limit was 0.1 points. The variant "mistral" turned "mister" into "mist" in 3 clips.
- The blank bonus had nothing to fix on the tuning names, which gave no repeats at any value, so the
  smallest value won. On the test names a bonus of 5 removed all 3 repeats, but it also lost names whose
  last piece is hard to hear: "Groww" became "Grow" and "Razorpay" became "Razope".

### Names

Test names, the 20 names from v0.1 in 60 clips:

| Setting | Strict correct | Exact capitals | Exact with --fix-case | Repeats | Early by, mean | Early by, largest | WER % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original | 11 of 60 | 11 | 11 | 0 | 0.0 | 0 | 12.50 |
| v0.1 | 30 of 60 | 30 | 30 | 3 | 1.4 | 6 | 7.50 |
| variants only | 30 of 60 | 30 | 30 | 3 | 1.4 | 6 | 7.50 |
| blank bonus only | 29 of 60 | 29 | 29 | 0 | 0.4 | 4 | 8.12 |
| both | 29 of 60 | 29 | 29 | 0 | 0.4 | 4 | 8.12 |

New names, 20 other names in 60 clips, chosen before the run and used once after every setting was fixed:

| Setting | Strict correct | Exact capitals | Exact with --fix-case | Repeats | Early by, mean | Early by, largest | WER % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original | 23 of 60 | 21 | 23 | 0 | 0.0 | 0 | 12.71 |
| v0.1 | 44 of 60 | 44 | 44 | 0 | 0.2 | 2 | 5.21 |
| variants only | 46 of 60 | 44 | 46 | 0 | 0.2 | 2 | 4.17 |
| blank bonus only | 44 of 60 | 44 | 44 | 0 | 0.0 | 2 | 5.21 |
| both | 46 of 60 | 44 | 46 | 0 | 0.0 | 2 | 4.17 |

- **The name clips are synthetic.** Each name is in 3 sentences, spoken by one macOS voice (Rishi, Indian
  English). Real speakers will give different numbers. There are no results on private recordings yet.
- "Strict correct" ignores capitals, and rejects a name with a part of it written again. "Exact capitals" is
  the strict count with the right capitals, which is what v0.1 called strict.
- "Repeats" counts the clips where the word right after the name is a part of the name and was not spoken.
- "Early by" is how many frames of 80 ms earlier the last piece of a name is written than in the original
  model, on the clips where both spell it.

### Ordinary speech

73 real recordings from LibriSpeech, in `hf-internal-testing/librispeech_asr_dummy`. The list of 200 names
is the 20 test names plus made-up place names. WER ignores case and punctuation.

| Names | Setting | WER % | Deletions | Texts changed |
| --- | --- | --- | --- | --- |
| 0 | original | 3.74 | 3 | 0 of 73 |
| 20 | v0.1 | 3.74 | 3 | 0 of 73 |
| 20 | variants only | 4.00 | 3 | 3 of 73 |
| 20 | blank bonus only | 3.83 | 4 | 1 of 73 |
| 20 | both | 4.26 | 6 | 4 of 73 |
| 200 | v0.1 | 3.74 | 3 | 3 of 73 |
| 200 | variants only | 4.09 | 3 | 6 of 73 |
| 200 | blank bonus only | 3.91 | 5 | 4 of 73 |
| 200 | both | 4.43 | 7 | 8 of 73 |

### Look-alike phrases

30 synthetic sentences that begin like one of the 40 test and new names, but do not contain one. The same 5
changed at every setting:

| Before | After |
| --- | --- |
| Post grades on the board before noon. | PostgreSQL on the board before noon. |
| Duck down when you walk under the beam. | DuckDown when you walk under the beam. |
| Bell towers can be seen from far away. | Bel towers can be seen from far away. |
| Marya did not come to the meeting. | Maria did not come to the meeting. |
| Why are the garden lights before it gets dark? | Wire the garden lights before it gets dark. |

The first three are new mistakes. The last two happen to be what was spoken.

### Compiled models

The compiled models gave exactly the same tokens as the bias in the loop, in both layouts, for all four
settings and on every clip in the tables above.

| System | Setting | ms per step | MB | State size |
| --- | --- | --- | --- | --- |
| original |  | 0.56 | 72.5 | 640 |
| trie, 20 names | v0.1 | 0.59 | 84.8 | 723 |
| trie, 20 names | variants only | 0.69 | 95.0 | 802 |
| register, 20 names | v0.1 | 1.37 | 165.9 | 1408 |
| register, 20 names | variants only | 1.36 | 168.4 | 1408 |
| trie, 200 names | v0.1 | 1.32 | 160.9 | 1248 |
| trie, 200 names | variants only | 2.40 | 283.3 | 1854 |
| register, 200 names | v0.1 | 1.55 | 180.6 | 1408 |
| register, 200 names | variants only | 1.64 | 197.8 | 1408 |
| register, 1000 names | v0.1 | 2.16 | 256.0 | 1664 |
| register, 1000 names | variants only | 2.60 | 305.4 | 1664 |

The blank bonus changes no size. Times are from the CPU of an Apple M5 Pro, and vary from run to run.

### Tuning

The defaults were checked on 10 other names in 30 clips, without variants:

| Boost b | Strict correct | Repeats | Early by, mean | Early by, largest | Ordinary texts changed |
| --- | --- | --- | --- | --- | --- |
| none | 8 of 30 | 0 | 0.0 | 0 | 0 |
| 2 | 16 of 30 | 0 | 0.0 | 0 | 0 |
| 4 | 18 of 30 | 0 | 0.5 | 2 | 0 |
| 6 | 20 of 30 | 0 | 0.5 | 2 | 0 |
| 8 | 21 of 30 | 0 | 0.8 | 2 | 0 |
| 10 | 21 of 30 | 0 | 1.5 | 2 | 0 |
| 12 | 21 of 30 | 0 | 1.5 | 2 | 1 |

| Blank boost | Strict correct | Repeats | Early by, mean | Early by, largest | Ordinary texts changed |
| --- | --- | --- | --- | --- | --- |
| 0 | 21 of 30 | 0 | 0.8 | 2 | 0 |
| 1 | 21 of 30 | 0 | 0.8 | 2 | 0 |
| 2 | 21 of 30 | 0 | 0.5 | 2 | 0 |
| 3 | 21 of 30 | 0 | 0.5 | 2 | 0 |
| 4 | 21 of 30 | 0 | 0.5 | 2 | 0 |
| 5 | 21 of 30 | 0 | 0.5 | 2 | 0 |
| 6 | 21 of 30 | 0 | 0.0 | 0 | 0 |

The rule for the blank boost was the fewest repeats, then the most correct names, then the smallest value.
Exact capitals were equal to strict correct in every row.

`uv run python scripts/evaluate.py names speech cost tune` prints all these tables. The script needs macOS for
the synthetic voice. To add your own recordings of the test names, put 16 kHz mono WAV files in
`data/local/`, with a `transcripts.txt` that has one `file.wav<TAB>text` line per clip.

## Limits

- If the model gets the first piece of a name wrong ("Qwen" heard as "Quen"), nothing gets boosted.
  `--variants` helps if the model starts the name with a small letter. Raising `--first-boost` also helps,
  but it changes more ordinary text.
- A name that is a single piece can only be helped by `--first-boost`. `compile` warns about it.
- The bonus is not taken back when a name is started but not finished. With 200 names, "Ruggedau"
  became "Raghun" in one ordinary clip.
- Boosting can still turn a look-alike phrase into a name: "Post grades on the board" became "PostgreSQL on
  the board".
- A name can be written before it is fully spoken, so word timestamps for boosted names can be early. The
  largest gap in the tables is 6 frames, about 0.5 s. The end of the name may then be written twice, as in
  "PostgreSQL SQL".
- `--blank-boost` can cut the last piece of a name or drop an ordinary word.
- `--variants` can pull a common word towards a name, and makes the "trie" layout larger.
- `--fix-case` changes every whole word that matches, so a name like "Swift" also changes "swift".
- Long lists make each decoder step slower.
- A runtime that hard-codes a state size of 640 needs that number changed.
- Only the float32 decoder can be compiled.

## How it works

1. The names are split into token pieces and stored in a trie.
2. New embedding columns and LSTM units keep track of which names have been started.
3. New units in the joint network add a bonus to the pieces that continue those names, and if you ask for
   it a smaller one to blank.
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
- sounds-like spellings, such as "pie torch" for PyTorch
- tests on public sets of real speech
- a port of the compiler to the Blood language, with this version as its test oracle

## Licence and attribution

The code is under the [MIT licence](LICENSE). It does not cover the model.

The model is [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) by NVIDIA, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The ONNX files are the
[export by istupakov](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx), under the same licence.
A compiled decoder is a modified version of that model. If you share one, credit NVIDIA, link the licence
and say that you changed the weights.
