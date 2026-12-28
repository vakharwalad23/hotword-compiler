# hotword-compiler

Writes a list of names into the weights of the NVIDIA Parakeet TDT 0.6B v3 speech model, so that it
spells them better. There is no training and no change to the decoding code: the output is an ordinary
ONNX file with the same nodes, inputs and outputs, and only some tensors are wider.

## Results on real speech

772 clips of 15 seconds from 54 real earnings calls, with many accents. Each clip is boosted with the list of
names that belongs to its call, and most of those names are not in the clip. The default settings, the same
as in v0.1, find 19 points more names, and the other words do not get worse:

| System | Names found | False names | WER, all words | WER, other words |
| --- | --- | --- | --- | --- |
| original | 642 of 1,397 (46.0%) | 47 | 20.69 | 18.73 |
| **default, call list** | **910 (65.1%)** | 82 | 19.42 | 18.57 |
| `--variants`, call list | 927 (66.4%) | 86 | 19.40 | 18.63 |
| default, one list with all 705 names | 857 (61.3%) | 71 | 19.74 | 18.66 |

- The 95% interval of the gain from the original to the default is +16.7 to +22.3 points for names found, and
  -0.29 to +0.02 for WER on other words. It comes from resampling whole calls 2,000 times.
- The default settings were fixed before these clips were used. On the 755 clips from calls that are not in the dev file, the default
  finds 65.1% of the names and the original 45.7%.
- "False names" only looks for the names of the clip's own call. Counted with all 705 names, the original
  writes 109, the default 119 and the merged list 226. A short list for each call is better.
- For each of the 84 different lists, a compiled model gave the same tokens as the bonus in the loop, on every
  clip.
- **This scoring is our own.** Do not compare it with numbers from papers that score differently. The rules
  are in [docs/METHOD.md](docs/METHOD.md#13-the-real-speech-benchmark).

Parts of four clips, before and after. The last one got worse:

| Spoken | Original | Default |
| --- | --- | --- |
| hepsipay will enable | HefsiPay will enable | HepsiPay will enable |
| bnp paribas exane | BMP Parabar Xan | BNP Paribas Exane |
| from credit suisse | from Credit Swiss | from Credit Suisse |
| newrez had a very good year and the addition of caliber | New Reds had a very good year, and the addition of Caliber | New Residential Caliber |

To repeat the benchmark, download 403 MB of clips and run it. The first run also encodes the clips, which
takes a few minutes:

```sh
uv run python scripts/download_models.py --benchmark
uv run python scripts/benchmark.py
```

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
  "phone pay", and the output then reads "phonePe". It is off by default, because it also changes more
  ordinary words.
- `--layout trie` or `--layout register` overrides the automatic choice.

Give `verify` the same names, boosts and `--variants` as `compile`.

`compile` also writes `outputs/decoder_joint-hotwords.capitals.json`, which maps the lower case of each name
to its right spelling. `transcribe --fix-case` uses it to correct whole words, so "phonePe" becomes
"PhonePe". **This step is ordinary text code. It is not part of the weights**, and another program that
runs the compiled decoder has to do it itself. Two names that differ only in capitals are left out.

To use the compiled decoder in another program, replace `decoder_joint-model.onnx` with it, and read the
state size from the model input `input_states_1`.

## Results on synthetic names and clean speech

`--variants` is off by default. It finds a few more names, but it also changes more ordinary words.

**Names.** Each name is in 3 sentences, spoken by one macOS voice (Rishi, Indian English). The new names were
chosen before the run and used once. "Correct" ignores capitals and rejects a name with a part of it written
again:

| Setting | Test names correct | WER % | New names correct | WER % |
| --- | --- | --- | --- | --- |
| original | 11 of 60 | 12.50 | 23 of 60 | 12.71 |
| default | 30 of 60 | 7.50 | 44 of 60 | 5.21 |
| `--variants` | 30 of 60 | 7.50 | 46 of 60 | 4.17 |

**Clean speech without the names.** 73 clips from LibriSpeech, in `hf-internal-testing/librispeech_asr_dummy`:

| Names on the list | Setting | WER % | Texts changed |
| --- | --- | --- | --- |
| 0 | original | 3.74 | 0 of 73 |
| 20 | default | 3.74 | 0 of 73 |
| 20 | `--variants` | 4.00 | 3 of 73 |
| 200 | default | 3.74 | 3 of 73 |
| 200 | `--variants` | 4.09 | 6 of 73 |

**Look-alike phrases.** 5 of 30 sentences that begin like a name changed at both settings. "Post grades on the
board" became "PostgreSQL on the board".

**Cost.** Times are from the CPU of an Apple M5 Pro, and vary from run to run:

| System | ms per step | MB | State size |
| --- | --- | --- | --- |
| original | 0.56 | 72.5 | 640 |
| trie, 20 names | 0.59 | 84.8 | 723 |
| trie, 200 names | 1.32 | 160.9 | 1248 |
| register, 200 names | 1.55 | 180.6 | 1408 |
| register, 1000 names | 2.16 | 256.0 | 1664 |

`uv run python scripts/evaluate.py names speech cost tune` prints the full tables, and the check of the boost
on 10 other names. The script needs macOS for the synthetic voice. To add your own recordings of the test
names, put 16 kHz mono WAV files in `data/local/`, with a `transcripts.txt` that has one `file.wav<TAB>text`
line per clip.

## Limits

- **Many names are still missed**, about a third on real speech. If the model gets the first piece of a name
  wrong ("Qwen" heard as "Quen"), nothing gets boosted. `--variants` helps if the model starts the name with a
  small letter. Raising `--first-boost` also helps, but it changes more ordinary text.
- **A wrong name can replace a similar one.** In one benchmark call "Bernd" became "Berndt", which was also on
  the list. Words after the name can get lost too, as in the last line of the before and after table.
- **A look-alike phrase can turn into a name.** "Post grades on the board" became "PostgreSQL on the board".
- The bonus is not taken back when a name is started but not finished. With 200 names, "Ruggedau"
  became "Raghun" in one ordinary clip.
- A name with a space before a digit ("The Witcher 3"), or with a letter or punctuation right after one ("5G",
  "3.0"), is refused with an error, because the tokenizer changes its spacing. "DDR5" and "Tele2 Russia" work.
  This leaves out 9 of the 705 names in the benchmark, which still count as spoken.
- A name that is a single piece can only be helped by `--first-boost`. `compile` warns about it.
- A name can be written before it is fully spoken, so word timestamps for boosted names can be early. The
  largest gap on the synthetic clips is 6 frames, about 0.5 s. The end of the name may then be written twice,
  as in "PostgreSQL SQL".
- `--variants` can pull a common word towards a name, and makes the "trie" layout larger.
- `--fix-case` changes every whole word that matches, so a name like "Swift" also changes "swift".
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

- Core ML export for TapTalk and FluidAudio
- int8 output, which needs one scale per channel, because one scale per tensor broke it
- a script lock for Parakeet v3
- a boost per name
- a cancel score for broken matches
- sounds-like spellings, such as "pie torch" for PyTorch
- a port of the compiler to the Blood language, with this version as its test oracle

## Licence and attribution

The code is under the [MIT licence](LICENSE). It does not cover the model.

The model is [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) by NVIDIA, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The ONNX files are the
[export by istupakov](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx), under the same licence.
A compiled decoder is a modified version of that model. If you share one, credit NVIDIA, link the licence
and say that you changed the weights.

The benchmark uses clips of [Earnings-22](https://github.com/revdotcom/speech-datasets/tree/main/earnings22) by
Miguel Del Rio and others at Rev.com, from "Accents in Speech Recognition through the Lens of a World Englishes
Evaluation Set" (2023), under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The cut into
clips and the lists of names are from
[contextual-earnings22](https://huggingface.co/datasets/argmaxinc/contextual-earnings22) by Argmax, under the
same licence. This repository contains no audio and no transcripts from it, apart from the few short quotes in
the before and after table, which are shortened and also under CC BY-SA 4.0.
