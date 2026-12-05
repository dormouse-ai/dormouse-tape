# dormouse-tape

A single GRU controller with a 256-cell tape generalises to four times the longest length it
trained on: 100% exact match at 32 and 82.4% at 64. It does not reverse strings: under the
same curriculum, reverse is 0% at every length. The skill that generalises is scan-and-emit,
not general tape reasoning.

Paper: [`paper/main.pdf`](paper/main.pdf).

![length generalisation](figures/length_generalisation.png)

A transformer with fixed depth and a fixed window cannot copy a string longer than its window
at any parameter count: its computation is bounded. A tape removes the bound. This is the
smallest demonstration we have: one GRU cell, a 256-cell tape, about 51k parameters.

## Result

Trained on a curriculum of lengths 4-16, greedy decoding, exact match:

| length | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| exact match | 100% | 100% | **100%** | **82.4%** |

Trained on length 8 alone, the same architecture gives 100% / 39.5% / 0% at 8 / 16 / 32. The
curriculum is what moves the horizon: 2x becomes 4x, and the 32 result is exact. The 64-length
result is 4x the largest training length.

## The negative result

| task | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| copy | 100% | 100% | 100% | 82.4% |
| reverse | 0% | 0% | 0% | 0% |

Reversal needs a direction switch the copy task never requires. Under the same curriculum,
4000 steps did not learn it. What generalised is a scan-and-emit loop, not a general purpose
tape computer.

## What this does not show

- One task that generalises, one seed, one model size.
- The controller is a GRU, not a block from a transformer stack. Nothing here says a tape helps
  language modelling.
- 64 is 4x the largest training length, not unbounded. Whether the curve keeps climbing is
  open.
- No comparison against a transformer at matched parameters. The claim is about the fixed-window
  bound, not a benchmark win.

## Prior art

The tape, read/write heads and content addressing come from the Neural Turing Machine:

- *Neural Turing Machines*, Graves, Wayne and Danihelka,
  [arXiv:1410.5401](https://arxiv.org/abs/1410.5401).
- *Hybrid computing using a neural network with dynamic external memory*, Graves et al.,
  Nature 538, 471-476 (2016),
  [doi:10.1038/nature20101](https://doi.org/10.1038/nature20101).

This repository is a small reproduction on a copy task, not a new architecture.

## Run

```bash
pip install torch
python src/turing.py --train 16 --test 8 16 32 64 --steps 6000 --curriculum --device cpu
```

## Files

| path | what |
|---|---|
| `src/tape.py` | the tape: read, write, move, content addressing |
| `src/turing.py` | the one-layer controller, the copy task, training and evaluation |
| `figures/make.py` | the figure in this README |
| `research/REPORT.md` | the write-up, including the negative result |
