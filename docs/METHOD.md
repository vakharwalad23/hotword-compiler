# Method

How a list of names becomes numbers in the decoder of NVIDIA Parakeet TDT 0.6B v3. For the short
version, read [IDEA.md](IDEA.md).

1. [Notation](#1-notation)
2. [The bonus](#2-the-bonus)
3. [The decoder](#3-the-decoder)
4. [Layout "trie"](#4-layout-trie)
5. [Layout "register"](#5-layout-register)
6. [Tensor shapes](#6-tensor-shapes)
7. [Procedure](#7-procedure)
8. [Worked example](#8-worked-example)
9. [Why the layouts are exact](#9-why-the-layouts-are-exact)
10. [The decoding loop](#10-the-decoding-loop)
11. [Why a name is written early](#11-why-a-name-is-written-early)
12. [Verification](#12-verification)
13. [The real-speech benchmark](#13-the-real-speech-benchmark)
14. [What did not work](#14-what-did-not-work)

## 1. Notation

| Symbol | Meaning |
| --- | --- |
| $V$ | number of tokens with the blank, 8193 here |
| $S$ | number of scores, 8198 here: the tokens, the blank and 5 durations |
| $H$ | LSTM state size of the original model, 640 here |
| $H'$ | LSTM state size of the compiled model |
| $N$ | number of trie nodes, without the root |
| $P$ | number of distinct pieces in the hotwords |
| $J$ | number of inner nodes: trie nodes that have children, without the root |
| $L$ | number of pieces on the longest path to an inner node |
| $d$ | number of values in a piece code |
| $b_1, b$ | bonus for starting a hotword and for continuing one, by default 0 and 8 |
| $K$ | gate constant, 40 |
| $A$ | $\tanh(1)$, the output of a unit that is on |
| $\sigma$ | the logistic function |

$K$ is large enough that in float32 $\sigma(K)$ and $\tanh(K A)$ round to 1, while $\sigma(-K)$ is
smaller than $e^{-K}$ and vanishes next to any score.

## 2. The bonus

Each hotword is split into token pieces by the tokenizer of the model. The pieces form a trie. A node
$n$ has a piece $p(n)$ and a parent. A node is **active** when the last emitted pieces spell the path
from the root to that node. Several nodes can be active at once, because one name can begin inside
another.

After a history of emitted pieces, token $t$ gets the bonus

$$
\text{bonus}(t) = b_1 \cdot [t \text{ starts a hotword}] + b \cdot \left|\lbrace n \text{ active} : t \text{ is the piece of a child of } n \rbrace\right|
$$

The active nodes follow a simple rule. If piece $t$ is emitted, then

$$
n \text{ is active} \iff p(n) = t \text{ and } (\text{the parent of } n \text{ is the root or was active})
$$

`trie.py` implements this directly. It is the reference that both layouts must reproduce.

## 3. The decoder

The decoder reads the last emitted token and one encoder frame, and returns $S$ scores. It has an
embedding, two LSTM layers and a joint network. An ONNX LSTM without peepholes computes, for input
$x_t$ and gates in the order $i, o, f, c$:

$$
\begin{aligned}
i_t &= \sigma(W_i x_t + R_i h_{t-1} + b_i) \\
o_t &= \sigma(W_o x_t + R_o h_{t-1} + b_o) \\
f_t &= \sigma(W_f x_t + R_f h_{t-1} + b_f) \\
\tilde{c}_t &= \tanh(W_c x_t + R_c h_{t-1} + b_c) \\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
$$

ONNX stores two bias vectors per gate and adds them. New units use the first and leave the second at
zero. The joint network combines the encoder frame $e$ and the output $h$ of the second LSTM layer:

$$
s = W_{\text{out}}^\top \, \text{ReLU}(W_{\text{enc}}^\top e + b_{\text{enc}} + W_{\text{pred}}^\top h + b_{\text{pred}}) + b_{\text{out}}
$$

Both layouts add columns to the embedding, units to both LSTM layers and units to the joint. Every
weight from a new unit to an old unit is zero, so the old units compute what they always did. The two
LSTM layers share one state tensor, so both must grow by the same amount.

```mermaid
flowchart LR
    T[last token] --> E["embedding<br/>H old columns"]
    T --> EN["new columns<br/>one-hot or code"]
    E --> L1["LSTM 1<br/>H old units"]
    L1 --> L2["LSTM 2<br/>H old units"]
    L2 --> J["joint<br/>H old units"]
    F[encoder frame] --> J
    J --> O[scores]
    EN --> N1["LSTM 1, new units<br/>copy the new columns"]
    N1 --> N2["LSTM 2, new units<br/>active nodes or last pieces"]
    N2 -->|"state of the last step"| N2
    N2 --> NJ["joint, new ReLU units<br/>one per inner node"]
    NJ -->|"weight b to each child piece"| O
    classDef new fill:#fde68a,stroke:#b45309,color:#111827
    class EN,N1,N2,NJ new
```

The yellow boxes are new. No arrow goes from a yellow box to an old one, except to the scores.

### New joint units

Both layouts add one ReLU unit $u_n$ per inner node $n$. Its encoder weights and encoder bias are 0, so
the audio cannot move it. The layout makes sure that $u_n$ is 1 when $n$ is active and 0 otherwise. Its
output weight is $b$ to the piece of every child of $n$. The constant $b_1$ is added to the output bias
of every first piece. The new part of the scores is therefore

$$
\Delta s_t = b_1 \cdot [t \text{ starts a hotword}] + \sum_{n \text{ inner}} b \cdot u_n \cdot [t \text{ is the piece of a child of } n]
$$

which is the bonus of section 2. What is left is to compute $u_n$.

## 4. Layout "trie"

One LSTM unit per trie node. The state grows by $N$.

**Embedding.** One new column per distinct hotword piece $p$. It holds 1 in the row of $p$ and 0 in all
other rows.

**Idle gates.** New units have gate biases $b_i = -K$, $b_o = +K$, $b_f = -K$, $b_c = +K$. The input
gate is shut until an input opens it, the output gate is open, the unit forgets at every step, and the
candidate value is always $\tanh(K) = 1$. Such a unit gives

$$
h_t = \tanh(i_t) \approx \begin{cases} A & \text{if the input gate is open} \\ 0 & \text{if it is shut} \end{cases}
$$

**Layer 1** copies the one-hot. The unit for piece $p$ has input-gate weight $2K$ from column $p$, so
its gate sees $2K - K = K$ when $p$ was emitted and $-K$ otherwise. This layer uses $P$ of its $N$ new
units.

**Layer 2** has one unit per node $n$. It computes "the parent was active, and $p(n)$ was emitted". Its
input gate has weight $2K/A$ from the layer 1 unit of $p(n)$ and recurrent weight $2K/A$ from the unit
of the parent. The bias is $-3K$. Nodes for first pieces have no parent, and their bias is $-K$.

| Piece emitted | Parent active | Gate input, inner piece | Gate input, first piece |
| --- | --- | --- | --- |
| yes | yes | $+K$ | $+K$ |
| yes | no | $-K$ | $+K$ |
| no | yes | $-K$ | $-K$ |
| no | no | $-3K$ | $-K$ |

**Joint.** $u_n$ has prediction weight $1/A$ from the layer 2 unit of $n$ and bias 0, so
$u_n = \text{ReLU}(h_n / A)$ is 1 or 0.

## 5. Layout "register"

The LSTM remembers the last $L$ pieces, and the joint compares them with the names. The state grows by
$L \cdot d$ however many names there are.

**Embedding.** Every token $t$ gets a random code $\text{code}(t)$ of $d$ values, each $+1$ or $-1$. The
blank gets zeros.

**Idle gates.** New units have gate biases $b_i = +K$, $b_o = +K$, $b_f = -K$, $b_c = 0$. They take a
fresh value at every step and forget the old one: $h_t = \tanh(\tilde{c}_t)$.

**Layer 1** copies the code, with candidate weight $K$ from each new column. The first $d$ new units hold
$A \cdot \text{code}$. The others stay at 0.

**Layer 2** is a shift register with $L$ slots of $d$ units. Slot 0 reads layer 1. Slot $l$ reads slot
$l - 1$ of the previous step. All these candidate weights are $K$. Since $\tanh(K A) = 1$, each move
restores the full size of the values, and slot $l$ always holds $A$ times the code of the piece emitted
$l$ steps ago.

```mermaid
flowchart LR
    I1([_Z]) -->|enters slot 0| S1
    S1["after _Z<br/>slot 0: _Z<br/>slot 1: empty<br/>slot 2: empty"]
    S2["after er<br/>slot 0: er<br/>slot 1: _Z<br/>slot 2: empty"]
    S3["after od<br/>slot 0: od<br/>slot 1: er<br/>slot 2: _Z"]
    S1 -->|"0 to 1, 1 to 2"| S2
    S2 -->|"0 to 1, 1 to 2"| S3
    I2([er]) -->|enters slot 0| S2
    I3([od]) -->|enters slot 0| S3
    classDef newest fill:#fde68a,stroke:#b45309,color:#111827
    class I1,I2,I3 newest
```

**Joint.** Let the path to node $n$ have $m$ pieces, and let $q_l$ be the piece $l$ steps before its end.
The unit $u_n$ has bias $-2(m - \tfrac{1}{2})$ and weight $2\,\text{code}(q_l) / (d A)$ from slot $l$. If
the register holds the pieces $r_0, r_1, \dots$, its value is

$$
u_n = \text{ReLU}\left(2 \sum_{l=0}^{m-1} \frac{\text{code}(q_l) \cdot \text{code}(r_l)}{d} - 2m + 1\right)
$$

A piece that matches adds 2 to the sum, so a full match gives exactly 1.

**Codes.** The layout needs $\text{code}(x) \cdot \text{code}(y) / d < \tfrac{1}{2}$ for every hotword
piece $x$ on an inner path and every other token $y$. The compiler tries several random seeds and stops
at the first that passes. If none does, it reports that $d$ must be larger. By default $d$ is 96 for up
to 200 names and 128 for longer lists.

**Choosing a layout.** `--layout auto` picks the layout with the smaller state: "trie" if
$N \le L \cdot d$, otherwise "register".

## 6. Tensor shapes

The last two columns are for the example in section 8.

| Tensor | Before | After, trie | After, register | Example, trie | Example, register |
| --- | --- | --- | --- | --- | --- |
| Embedding | $[V, H]$ | $[V, H + P]$ | $[V, H + d]$ | [8193, 646] | [8193, 736] |
| LSTM 1 $W$ | $[1, 4H, H]$ | $[1, 4H', H + P]$ | $[1, 4H', H + d]$ | [1, 2584, 646] | [1, 3712, 736] |
| LSTM 1 $R$ | $[1, 4H, H]$ | $[1, 4H', H']$ | $[1, 4H', H']$ | [1, 2584, 646] | [1, 3712, 928] |
| LSTM 1 $B$ | $[1, 8H]$ | $[1, 8H']$ | $[1, 8H']$ | [1, 5168] | [1, 7424] |
| LSTM 2 $W$ | $[1, 4H, H]$ | $[1, 4H', H']$ | $[1, 4H', H']$ | [1, 2584, 646] | [1, 3712, 928] |
| LSTM 2 $R$ | $[1, 4H, H]$ | $[1, 4H', H']$ | $[1, 4H', H']$ | [1, 2584, 646] | [1, 3712, 928] |
| LSTM 2 $B$ | $[1, 8H]$ | $[1, 8H']$ | $[1, 8H']$ | [1, 5168] | [1, 7424] |
| Encoder weight | $[1024, H]$ | $[1024, H + J]$ | $[1024, H + J]$ | [1024, 644] | [1024, 644] |
| Encoder bias | $[H]$ | $[H + J]$ | $[H + J]$ | [644] | [644] |
| Prediction weight | $[H, H]$ | $[H', H + J]$ | $[H', H + J]$ | [646, 644] | [928, 644] |
| Prediction bias | $[H]$ | $[H + J]$ | $[H + J]$ | [644] | [644] |
| Output weight | $[H, S]$ | $[H + J, S]$ | $[H + J, S]$ | [644, 8198] | [644, 8198] |
| Output bias | $[S]$ | $[S]$ | $[S]$ | [8198] | [8198] |

$H' = H + N$ for "trie" and $H' = H + L d$ for "register". The state inputs and outputs go from
$[2, \text{batch}, H]$ to $[2, \text{batch}, H']$. `hotword-compiler compile` prints these shapes for any
list.

## 7. Procedure

```mermaid
flowchart TD
    W[names] --> TK[split into pieces]
    TK --> CH{"empty list, unknown token<br/>or changed spacing?"}
    CH -->|yes| X1[stop with an error]
    CH -->|no| VA{"--variants?"}
    VA -->|yes| LV["add each name with a small<br/>first letter, split again"]
    VA -->|no| TR[build the trie]
    LV --> TR
    M[original decoder ONNX] --> FT["walk the graph from Gather,<br/>LSTM and MatMul nodes"]
    FT --> OK{"expected graph, and<br/>not compiled before?"}
    OK -->|no| X2[stop with an error]
    OK -->|yes| RD[read 13 tensors]
    TR --> LY{layout}
    LY -->|"N <= L * d"| A[trie]
    LY -->|"N > L * d"| B[register]
    A --> WD[widen and fill the tensors]
    B --> WD
    RD --> WD
    WD --> WR["write the tensors, the state size<br/>and a mark that the model is compiled"]
    WR --> OUT[compiled decoder ONNX]
    WR --> CM["capitals map<br/>(JSON, not in the weights)"]
```

1. Split every name into pieces. Stop if the list is empty or a name contains an unknown or control token. Also
   stop if the pieces of a name with a digit do not decode to the same spacing: the tokenizer cuts names at
   digits, so "5G" comes back as "5 G". Warn if a name is a single piece, because then only $b_1$ can help it.
2. With `--variants`, also split every name with its first letter in lower case. The pieces can be
   completely different: "ClickHouse" starts with `_C li ck` and "clickHouse" with `_cli ck`. Skip a
   variant that is already on the list or that the model cannot spell. The layouts do not change, because a
   variant is only one more path in the trie.
3. Build the trie and pick the layout.
4. Find the tensors by following the data flow. The embedding is the table of the only Gather node.
   The first LSTM reads the embedding, and the second reads the first. The scores come from a MatMul
   plus bias that follows the only ReLU. The ReLU reads a sum of two such layers: the prediction layer
   follows the second LSTM, and the encoder layer follows a model input. Tensor names are never used,
   because they change with every export.
5. Check that all tensors are float32 and that their shapes fit together.
6. Copy the old values into the low corner of larger arrays of zeros, and set the idle gate biases.
7. Fill in the new weights of the layout and of the joint.
8. Write the tensors back, and update `hidden_size` and the state shapes. Mark the model as compiled
   in its metadata.
9. Write the capitals map next to the model. It is only used by `transcribe --fix-case`, on finished text.

## 8. Worked example

Take the names "Zerodha" and "Zomato". The tokenizer splits them like this, where `_` stands for the
mark that starts a word:

| Name | Pieces |
| --- | --- |
| Zerodha | `_Z` `er` `od` `ha` |
| Zomato | `_Z` `om` `ato` |

They share their first piece, so the trie has $N = 6$ nodes with $P = 6$ distinct pieces. Nodes 1, 2, 3
and 5 have children, so $J = 4$. The longest path to an inner node is `_Z er od`, so $L = 3$.

```mermaid
flowchart LR
    R((root)) --> N1["1: _Z"]
    N1 --> N2["2: er"]
    N2 --> N3["3: od"]
    N3 --> N4["4: ha"]
    N1 --> N5["5: om"]
    N5 --> N6["6: ato"]
    A1["after _Z"] -.->|active| N1
    A2["after _Z er"] -.->|active| N2
    A3["after _Z er od"] -.->|active| N3
    A4["after _Z er od ha"] -.->|active| N4
    classDef step fill:#dbeafe,stroke:#1d4ed8,color:#111827
    class A1,A2,A3,A4 step
```

With $b_1 = 0$ and $b = 8$, the model writes "Zerodha" like this:

| Emitted so far | Active node | Boosted pieces | Register slots 0, 1, 2 |
| --- | --- | --- | --- |
| nothing | none | none | empty, empty, empty |
| `_Z` | 1 | `er` +8, `om` +8 | `_Z`, empty, empty |
| `_Z er` | 2 | `od` +8 | `er`, `_Z`, empty |
| `_Z er od` | 3 | `ha` +8 | `od`, `er`, `_Z` |
| `_Z er od ha` | 4 | none | `ha`, `od`, `er` |

After `_Z`, both names are still possible, so both next pieces are boosted. After `er`, only "Zerodha"
is left. If the model writes any other piece, no node is active and the bonus is gone at the next step.

**In the "trie" layout** the state grows from 640 to 646. Take node 3 (`od`) after `_Z er od`. The layer 1
unit of `od` holds $A$, and the unit of node 2 held $A$ after the step before. The input gate of node 3
sees $2K + 2K - 3K = K$ and opens. Its joint unit gives $A / A = 1$ and adds 8 to `ha`.

**In the "register" layout** with $d = 96$ the state grows from 640 to $640 + 3 \cdot 96 = 928$. The joint
unit of node 3 has $m = 3$ and bias $-5$. After `_Z er od` all three slots match, and the unit gives
$2 \cdot 3 - 5 = 1$. After `_Z om od`, slot 1 holds the code of `om` in place of `er`. The unit gives
$\text{ReLU}(2 \cdot 2 + 2\rho - 5) = \text{ReLU}(2\rho - 1) = 0$, because the overlap $\rho$ of two
different codes is below $\tfrac{1}{2}$.

Here 6 is less than 288, so `auto` picks "trie".

## 9. Why the layouts are exact

**Old units do not change.** Every weight from a new column or unit to an old one is zero. The new joint
units reach the scores of tokens only, never the durations. So the compiled scores are the original
scores plus $\Delta s$ from section 3, and it is enough to show that $u_n = [n \text{ is active}]$ after
every emitted piece.

**Trie.** Use induction over the emitted pieces. At the start the state is zero and no node is active. Now
assume that after some step the layer 2 unit of every node holds $A$ if the node is active and 0 if not.
When piece $t$ is emitted, the layer 1 unit of $t$ holds $A$ and all others hold 0. By the table in section
4, the gate of node $n$ opens exactly when $p(n) = t$ and the parent of $n$ is the root or was active. That
is the rule for active nodes from section 2. The unit forgets its old value, so it now holds $A$ if $n$ is
active and 0 if not. Hence $u_n = h_n / A$ is 1 or 0.

**Register.** After every step, slot $l$ holds $A$ times the code of the piece emitted $l$ steps ago, or
zeros if there was none. Node $n$ is active exactly when $r_l = q_l$ for all $l < m$. If so, each overlap is
1 and $u_n = \text{ReLU}(2m - 2m + 1) = 1$. If at least one slot differs, its overlap is some
$\rho < \tfrac{1}{2}$ (0 for an empty slot or a blank) and the others are at most 1, so

$$
2 \sum_{l=0}^{m-1} \frac{\text{code}(q_l) \cdot \text{code}(r_l)}{d} - 2m + 1 \le 2(m - 1) + 2\rho - 2m + 1 = 2\rho - 1 < 0
$$

and the ReLU gives 0.

**Rounding.** Gates that should be 1 round to 1 in float32, and gates that should be 0 leave less than
$e^{-K}$. What remains is the usual rounding of sums, which the verifier measures.

**Blanks.** The decoding loop feeds only emitted tokens to the LSTM. A blank between two pieces of a name
does not reach the state, so it does not break a match.

## 10. The decoding loop

The compiled model needs no special loop. This is the plain greedy loop in `decode.py`. It reads the state
size from the model.

```mermaid
flowchart TD
    S["frame 0, zero state,<br/>last token = blank"] --> C{frames left?}
    C -->|no| E[return the tokens]
    C -->|yes| D["run the decoder on the frame,<br/>the last token and the state"]
    D --> B["best of tokens plus blank,<br/>best duration"]
    B --> Q{blank?}
    Q -->|no| U["emit the token,<br/>keep the new state"]
    Q -->|yes| K["keep the old state,<br/>move at least 1 frame"]
    U --> Z{"duration 0 and fewer than<br/>10 symbols on this frame?"}
    Z -->|yes| D
    Z -->|no| M["move by the duration,<br/>at least 1 frame"]
    K --> C
    M --> C
```

For comparison, `greedy_decode` can also add the reference bonus in the loop, before it picks the best
token. The two ways must give the same tokens.

## 11. Why a name is written early

At every frame the decoder chooses between writing a piece and blank, which means "write nothing and wait".
The bonus raises the next piece of a name but not blank. So the next piece can win a few frames before it
is heard. The rest of the sound is still to come, and the decoder writes it again.

This is the clip "We talked about PostgreSQL this morning." with the 20 test names, printed by
`scripts/evaluate.py trace`. A frame is 80 ms, and an empty cell means that nothing was written:

| Frame | Original | $b = 8$ |
| --- | --- | --- |
| 10 | `_P` | `_P` |
| 12 | `ost` | `ost` |
| 13 |  | `g` |
| 15 | `g` | `re` |
| 17 | `re` | `S` |
| 18 | `S` | `Q` |
| 19 |  | `L` |
| 20 |  | `_S` |
| 22 | `Q` | `Q` |
| 24 | `L` | `L` |
| 27 | `_this` | `_this` |

The boosted name is finished on frame 19, 5 frames before the original. The model then hears the end of the
name and writes "SQL" a second time.

## 12. Verification

`hotword-compiler verify` draws a random token sequence that follows a hotword path most of the time and
sometimes jumps to a random token. It feeds the sequence to both models with random encoder frames. At
every step it compares all $S$ scores:

$$
\max_{t} \left| s^{\text{compiled}}_t - s^{\text{original}}_t - \text{bonus}(t) \right| < 0.001
$$

NaN and infinite scores are an error. The tests also compile with a boost that is wrong by 0.5. The
verifier must then report a difference of about 0.5, which shows that it can fail.

## 13. The real-speech benchmark

`scripts/benchmark.py` runs on the test file of `argmaxinc/contextual-earnings22`, at a pinned revision: 772
clips of 15 seconds from 54 earnings calls. The dataset gives each clip the list of names of its call. For
some calls this list differs a little from clip to clip, so there are 84 different lists. The benchmark always
uses the list that came with the clip. Names that the compiler refuses, 9 of 705, are left out of the trie but
not out of the score.

1. Encode each clip once and keep the encoder frames in `outputs/`.
2. Decode with the original model, with the default settings, with `--variants`, and with one merged list of all
   705 names. The bonus is added in the loop, 64 clips at a time.
3. Decode again, one clip at a time, with the loop of section 10. Every clip must give the same tokens.
4. Compile a model for each list, with the default options, and decode the clips of that list with it. Every
   clip must give the same tokens as the loop.

The default settings were fixed before the test clips were used. The clips only decided what to leave out, see
section 14. Of the 9 calls in the dev file, 8 are also in the test file, so the benchmark also reports the 755
test clips from the other 46 calls.

**Words.** Both texts are put in lower case, every character outside a-z and 0-9 becomes a space, and "uh",
"um", "inaudible" and "unk" are dropped.

**Names.** The scorer walks through the words of a text and takes the longest name of the call that starts at
each word, so "Toshiba Corporation" is not also counted as "Toshiba". With $r_c(w)$ and $h_c(w)$ the number of
times that name $w$ is in the reference and in the output of clip $c$:

$$
\text{found} = \sum_{c, w} \min(r_c(w), h_c(w)) \qquad \text{false} = \sum_{c, w} \max(0, h_c(w) - r_c(w))
$$

**Errors.** WER on all words is the usual one. WER on other words counts the wrong and missing reference words
that are not part of a name, plus all inserted words, and divides by the number of reference words that are
not part of a name.

**Intervals.** Clips of one call are not independent, because they share speakers, a topic and most of the
list. So whole calls are drawn with replacement, 2,000 times with a fixed seed. The interval holds the middle
95% of the differences between two systems.

These rules are our own, so the numbers cannot be compared with papers that score differently.

## 14. What did not work

**A bonus for blank while a name is in progress.** It was meant to stop repeats such as "PostgreSQL SQL",
but on the 772 real test clips a blank bonus of 5 lowered the names found from 906 to 884 of 1,397, measured
before names with digits were accepted. It also raised WER from 19.46 to 20.25 on all words and from 18.59 to
19.32 on other words, so it was removed.

**Other ways to split a name into pieces.** The model can write the same name with different pieces, so a
prototype also added other splits of each name to the trie. It gave no clear gain on the same clips, so it is
not in the compiler.
