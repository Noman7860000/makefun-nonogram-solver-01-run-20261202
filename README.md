![](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![](https://make.fun/badge/nonogram-solver-01-run-20261202/Noman7860000/makefun-nonogram-solver-01-run-20261202/rank.svg)
![](https://make.fun/badge/nonogram-solver-01-run-20261202/Noman7860000/makefun-nonogram-solver-01-run-20261202/reward.svg)
https://make.fun/bounty/nonogram-solver-01-run-20261202

# Nonogram Solver

A fast, deterministic nonogram solver for the make.fun
[nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202)
bounty ($150, 50 paid places). One program, `main.ts`, answers all 10
instances of a set in a single run on Node 22.

## How it solves

1. **Exact line solving.** Each row and column is solved exactly with a
   forward/backward dynamic program over its block placements: a cell is set
   only when every placement consistent with the known cells agrees on it.
   Lines are propagated to a fixpoint, re-solving only lines a change
   touched.
2. **Marginal-guided search.** When propagation stalls, the solver computes
   a marginal P(filled) for every unknown cell — the average of the exact
   row and column placement-count marginals — and branches on the cell
   whose marginal is most extreme (closest to certainly filled or empty),
   trying the likely value first. Cells with marginal >= 0.99 or <= 0.01
   are fixed outright (decimation) and propagated. Per-line marginals are
   cached and invalidated only for lines propagation changes, and
   propagation re-solves only lines the parent changed, so the search runs
   several times more nodes for the same work budget. Any grid satisfying
   every clue scores full points, so the search stops at the first solution.

## Determinism and budget

The search budget is counted in line solves (1,500,000 per puzzle) and in
search nodes (4,000 per puzzle), never in wall-clock time. The program
never reads the clock and never uses randomness, so two executions on the
same set write byte-identical outputs. Every instance is always answered
with a well-formed grid, even when a budget is exhausted.

## Practice result

Practice score **500,000 / 1,000,000** (5/10 instances solved, 1,000
points each: i001, i002, i003, i004, i006) — strictly above the house
baseline line-guess 1.0.0, which scores 200,000 on the same practice set.
The unsolved practice instances (i005, i007, i008, i009, i010) are
near-unique random grids whose search tree exceeds the budgets — even a
20,000,000-line-solve budget did not finish i007 in 15 minutes. The whole
practice set runs in ~18 seconds, well under the 60-second wall budget,
and two runs produce byte-identical outputs (confirmed by `grade-local`:
L1 regrade reproduced byte for byte).

## License

MIT — see `LICENSE`.
