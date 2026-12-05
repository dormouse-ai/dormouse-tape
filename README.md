# dormouse-tape

A one-layer controller with a tape copies strings far beyond the length it was trained on.

![length generalisation](figures/length_generalisation.png)

A transformer with fixed depth and a fixed window cannot copy a string longer than its
window at **any** parameter count: its computation is bounded. A tape removes the bound.
This repository is the smallest demonstration we have: one GRU cell, a 256-cell tape, and
about 200k parameters in total.

## Results

Trained on a curriculum of lengths 4-16, greedy decoding, exact match:

| length | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| exact match | 100% | 100% | **100%** | **82.4%** |

Trained on length 8 alone, the same model gives 100% / 39.5% / 0% at 8 / 16 / 32. The
curriculum is what moves the horizon: 2x becomes 4x, and the 32 result is exact.

## Why it works

The controller is a finite automaton; the tape is the unbounded part. Copying is a loop over
cells, and the number of loop iterations is data-dependent rather than fixed by the
architecture. Content addressing lets the head find the next symbol instead of counting.

## Run it

```bash
pip install torch
python src/turing.py --train 16 --test 8 16 32 64 --steps 6000 --curriculum --device cuda
```

## What is not shown

- One task generalises. Reverse is 0% at every length under the same curriculum, so the
  mechanism is task-specific until a direction switch is learned.
- One seed.
- 64 is 4x the largest training length, not unbounded. Whether the curve keeps climbing is
  an open question.

## Files

| path | what |
|---|---|
| `src/tape.py` | the tape: read, write, move, content addressing |
| `src/turing.py` | the one-layer controller, the copy task, training and evaluation |
| `figures/make.py` | the figure in this README |
| `research/REPORT.md` | the write-up, including what would refute the claim |
