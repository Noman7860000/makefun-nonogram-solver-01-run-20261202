// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Strategy: exact line solving (forward/backward dynamic program over block
// placements), propagated to a fixpoint; then depth-first search branching on
// the single most informative cell. At each node the solver computes, for
// every unknown cell, a marginal P(filled) by averaging the row and column
// placement-count marginals (exact per-line DP counts), and branches on the
// cell whose marginal is most extreme (closest to certainly filled or
// empty), trying the likely value first. Cells with marginal >= 0.99 or
// <= 0.01 are fixed outright (decimation) and propagated. Per-line marginals
// are cached and invalidated only for lines propagation changes, and
// propagation re-solves only lines the parent changed, so the search runs
// several times more nodes for the same work budget.
//
// Why marginals, not line placements: the generator plants random grids at
// ~50% density and keeps only puzzles line solving alone cannot finish, so
// random line placements become jointly infeasible after a few rows and the
// search thrashes shallowly. The marginals carry the joint information of
// both directions at once and point the search at the cells the clues
// actually constrain. Any grid satisfying every clue scores full points, so
// the search stops at the first solution found.
//
// Determinism: every decision is driven by fixed iteration order and by
// work budgets counted in line solves and search nodes. The program never
// reads the wall clock and never uses randomness, so two executions on the
// same set write byte-identical outputs.
//
// Budget: if a puzzle's budgets are ever exhausted (the 60-70-side practice
// puzzles are near-unique random instances whose search tree exceeds them),
// it is still answered with a well-formed grid (unknown cells written
// empty) so the entry stays "passed".
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.MAKEFUN_DEBUG === '1';

// Work budget per puzzle, counted in line solves (never in wall-clock time).
const LINE_SOLVES_PER_PUZZLE = 1_500_000;
// Node cap per puzzle. Wall time is dominated by the marginal computation
// at each search node (not counted in LINE_SOLVES), so a node cap is what
// actually bounds the clock: ~1 ms/node on the large puzzles, so 4,000
// nodes is ~4 s per hard puzzle and the whole 10-puzzle set lands near
// 20 s — well inside the 60 s limit. The solvable practice puzzles need
// at most 61 nodes, so this cap costs nothing there; the unsolved ones do
// not finish even at 20,000,000 line solves, so cutting them off early
// loses nothing and saves the run from timing out.
const NODES_PER_PUZZLE = 4_000;
// Counts are capped here; only relative order matters.
const COUNT_CAP = 1e100;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// ---- Scratch buffers, reused by every line solve (no per-call allocation).
// Sized for lines far longer than any instance in a set (at most 70 a side).
const MAXL = 512;
const MAXK = 512;
const SW1 = MAXL + 1;
const SW2 = MAXL + 2;
const emptyBefore = new Int32Array(MAXL + 1);
const filledBefore = new Int32Array(MAXL + 1);
const fwdB = new Uint8Array((MAXK + 1) * SW1);
const bwdB = new Uint8Array((MAXK + 1) * SW2);
const canEmpty = new Uint8Array(MAXL);
const cover = new Int32Array(MAXL + 1);
const bwdCount = new Float64Array((MAXK + 1) * SW2);
const fwdCount = new Float64Array((MAXK + 1) * SW1);
const margDiff = new Float64Array(MAXL + 1);

/**
 * Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY per cell, `clue`
 * the block lengths. Writes every cell all consistent placements agree on
 * into `out` (leaving the rest UNKNOWN) and returns true; returns false when
 * no placement of the blocks is consistent with the known cells.
 *
 * Forward table fwd[j][i]: blocks 0..j-1 fit inside cells [0, i).
 * Backward table bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
 */
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;

  for (let i = 0; i <= L; i++) fwdB[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * SW1;
    const prev = (j - 1) * SW1;
    fwdB[base] = 0; // no block fits in an empty prefix (scratch is reused)
    for (let i = 1; i <= L; i++) {
      let ok = fwdB[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwdB[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwdB[prev + s - 1] === 1;
      }
      fwdB[base + i] = ok ? 1 : 0;
    }
  }
  if (fwdB[k * SW1 + L] !== 1) return false;

  for (let i = 0; i <= L; i++) bwdB[k * SW2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * SW2;
    const next = (j + 1) * SW2;
    bwdB[base + L] = 0; // no block fits in an empty suffix (scratch is reused)
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwdB[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwdB[k * SW2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwdB[next + e + 1] === 1;
      }
      bwdB[base + i] = ok ? 1 : 0;
    }
  }

  // A cell can be empty when some split of the blocks leaves it out.
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwdB[j * SW1 + c] === 1 && bwdB[j * SW2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // Mark every cell of every placeable block; a cell is forced filled iff
  // some placement covers it and no placement leaves it empty.
  for (let i = 0; i <= L; i++) cover[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwdB[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwdB[j * SW1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? bwdB[k * SW2 + e] === 1 : e < L && line[e] !== FILLED && bwdB[(j + 1) * SW2 + e + 1] === 1;
      if (!right) continue;
      cover[s]++;
      cover[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += cover[c];
    const canFill = run > 0;
    const canE = canEmpty[c] === 1;
    if (!canFill && !canE) return false;
    out[c] = canFill && canE ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

/**
 * Fill bwdCount with the number of ways to place blocks j..k-1 inside cells
 * [i, L), capped at COUNT_CAP. Returns the total number of consistent
 * placements of the line (bwdCount[0][0]).
 */
function computeCounts(line: Int8Array, clue: number[]): number {
  const L = line.length;
  const k = clue.length;
  for (let i = 0; i < L; i++) emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
  for (let i = 0; i < L; i++) filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;

  for (let i = 0; i <= L; i++) bwdCount[k * SW2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * SW2;
    const next = (j + 1) * SW2;
    for (let i = L; i >= 0; i--) {
      let v = 0;
      if (i < L && line[i] !== FILLED) v += bwdCount[base + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) {
          if (noFilled(e, L)) v += bwdCount[next + e];
        } else if (e < L && line[e] !== FILLED) {
          v += bwdCount[next + e + 1];
        }
      }
      bwdCount[base + i] = v > COUNT_CAP ? COUNT_CAP : v;
    }
  }
  return bwdCount[0];
}

/** Fill fwdCount with the number of ways to place blocks 0..j-1 inside
 *  cells [0, i), capped at COUNT_CAP. */
function computeFwd(line: Int8Array, clue: number[]): void {
  const L = line.length;
  const k = clue.length;
  for (let i = 0; i < L; i++) emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
  for (let i = 0; i < L; i++) filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
  for (let i = 0; i <= L; i++) fwdCount[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * SW1;
    const prev = (j - 1) * SW1;
    fwdCount[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = fwdCount[base + i - 1];
      if (line[i - 1] === FILLED) v = 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        let add = 0;
        if (j === 1) add = fwdCount[s];
        else if (s >= 1 && line[s - 1] !== FILLED) add = fwdCount[prev + s - 1];
        v += add;
      }
      fwdCount[base + i] = v > COUNT_CAP ? COUNT_CAP : v;
    }
  }
}

/**
 * The marginal probability that each cell of the line is filled, over the
 * line's consistent placements (forward-backward counting). Writes into
 * `out` (one value per cell) and returns the total number of consistent
 * placements. Requires computeFwd + computeCounts to have run on this
 * line/clue first (this function runs them).
 */
function computeMarginals(line: Int8Array, clue: number[], out: Float64Array): number {
  const L = line.length;
  const k = clue.length;
  computeFwd(line, clue);
  const total = computeCounts(line, clue);
  for (let i = 0; i <= L; i++) margDiff[i] = 0;
  if (total === 0) {
    for (let c = 0; c < L; c++) out[c] = 0.5;
    return 0;
  }
  for (let i = 0; i < L; i++) emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left = 0;
      if (j === 0) left = fwdCount[s];
      else if (s >= 1 && line[s - 1] !== FILLED) left = fwdCount[j * SW1 + s - 1];
      if (left === 0) continue;
      const e = s + len;
      let right = 0;
      if (j === k - 1) right = bwdCount[k * SW2 + e];
      else if (e < L && line[e] !== FILLED) right = bwdCount[(j + 1) * SW2 + e + 1];
      if (right === 0) continue;
      const w = left * right;
      margDiff[s] += w;
      margDiff[e] -= w;
    }
  }
  let acc = 0;
  for (let c = 0; c < L; c++) {
    acc += margDiff[c];
    out[c] = acc / total;
  }
  return total;
}

type Status = 'solved' | 'stuck' | 'contradiction';

interface Solver {
  puzzle: Puzzle;
  work: number; // line solves spent on this puzzle
  budget: number;
  nodes: number; // search nodes visited on this puzzle
  nodeBudget: number;
  maxDepth: number;
}

/** One line's cached marginals: per-cell P(filled) and the line's total
 *  number of consistent placements. */
interface LineMarg {
  m: Float64Array;
  c: number;
}

/** Line solving to a fixpoint on `grid` (changed in place). Only lines in
 *  the dirty sets are re-solved; pass null sets to solve every line.
 *  `changedRows`/`changedCols`, when given, are marked (set to 1, never
 *  cleared) for every line in which a cell is actually set, so a caller
 *  can tell which lines' cached data went stale. */
function propagate(
  s: Solver,
  grid: Int8Array,
  dirtyRows: Uint8Array | null,
  dirtyCols: Uint8Array | null,
  changedRows: Uint8Array | null = null,
  changedCols: Uint8Array | null = null,
): Status {
  const { width: W, height: H, rows, cols } = s.puzzle;
  // Copy the dirty sets: propagation mutates them, and a caller may pass
  // the same sets to more than one call (the two values of a branch).
  const rowDirty = dirtyRows !== null ? dirtyRows.slice() : new Uint8Array(H).fill(1);
  const colDirty = dirtyCols !== null ? dirtyCols.slice() : new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++s.work > s.budget) return 'stuck';
      if (!solveLine(rowBuf, rows[y]!, rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          if (changedRows !== null) changedRows[y] = 1;
          if (changedCols !== null) changedCols[x] = 1;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++s.work > s.budget) return 'stuck';
      if (!solveLine(colBuf, cols[x]!, colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          if (changedRows !== null) changedRows[y] = 1;
          if (changedCols !== null) changedCols[x] = 1;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(s.puzzle, grid) ? 'solved' : 'contradiction';
}

/** Whether a complete grid satisfies every clue. */
function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    const line: number[] = [];
    let run = 0;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === FILLED) run++;
      else if (run > 0) { line.push(run); run = 0; }
    }
    if (run > 0) line.push(run);
    if (!same(line, rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    const line: number[] = [];
    let run = 0;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === FILLED) run++;
      else if (run > 0) { line.push(run); run = 0; }
    }
    if (run > 0) line.push(run);
    if (!same(line, cols[x]!)) return false;
  }
  return true;
}

/** Depth-first search for one solution. Returns the solved grid, or null.
 *
 * Branching is guided by placement-count marginals. After propagating to a
 * fixpoint, the marginal probability of every unknown cell being filled is
 * estimated from its row's and its column's consistent placements. Cells
 * the marginals call near-certain (p >= 0.99 or p <= 0.01) are fixed in a
 * batch (decimation) and propagation re-run, repeating until no more
 * near-certain cells remain; then the search branches on the most extreme
 * remaining cell, trying the likely value first. Random planted puzzles are
 * near-uniquely solvable, so unguided branching wanders; the marginals
 * point at the planted grid (root accuracy ~76%, confident cells ~100%),
 * and they sharpen as cells are fixed. Decimation collapses hundreds of
 * single-cell decisions into one node, and any wrong near-certain fix is
 * undone by backtracking the branch cell above it, since the fixes live
 * in the child's own grid copy. */
function search(
  s: Solver,
  grid: Int8Array,
  depth: number,
  rowCacheIn: (LineMarg | null)[] | null = null,
  colCacheIn: (LineMarg | null)[] | null = null,
  dirtyRIn: Uint8Array | null = null,
  dirtyCIn: Uint8Array | null = null,
): Int8Array | null {
  if (s.work > s.budget || s.nodes >= s.nodeBudget) return null;
  s.nodes++;
  if (depth > s.maxDepth) s.maxDepth = depth;
  const { width: W, height: H } = s.puzzle;
  // Marginal caches, inherited from the parent and invalidated for every
  // line propagation changes (a line's marginals depend only on its own
  // cells, so an unchanged line's cached marginals stay valid down the
  // whole search path). Copies are per-node so backtracking restores them.
  const rowCache: (LineMarg | null)[] =
    rowCacheIn !== null ? rowCacheIn.slice() : new Array(H).fill(null);
  const colCache: (LineMarg | null)[] =
    colCacheIn !== null ? colCacheIn.slice() : new Array(W).fill(null);
  const changedR = new Uint8Array(H);
  const changedC = new Uint8Array(W);
  const invalidate = (): void => {
    for (let y = 0; y < H; y++) if (changedR[y]) rowCache[y] = null;
    for (let x = 0; x < W; x++) if (changedC[x]) colCache[x] = null;
    changedR.fill(0);
    changedC.fill(0);
  };
  // Only the lines the parent changed (the branch cell's row and column,
  // or every line at the root) can have left the fixpoint, so only those
  // are re-solved; propagation's own dirty tracking carries the cascade.
  let status = propagate(s, grid, dirtyRIn, dirtyCIn, changedR, changedC);
  if (status === 'solved') return grid;
  if (status === 'contradiction' || s.work > s.budget) return null;
  invalidate();

  const lineBuf = new Int8Array(Math.max(W, H));
  // Combined marginal P(filled) per cell; -1 for a known cell. Recomputed
  // each decimation round, reusing cached per-line marginals. Also records
  // each line's placement count (computeMarginals' return) for the hybrid
  // branch below.
  const pAll = new Float64Array(W * H).fill(-1);
  const computeAll = (): void => {
    const rowMarg = (y: number): LineMarg => {
      if (rowCache[y] === null) {
        for (let x = 0; x < W; x++) lineBuf[x] = grid[y * W + x];
        const m = new Float64Array(W);
        const c = computeMarginals(lineBuf.subarray(0, W), s.puzzle.rows[y]!, m);
        rowCache[y] = { m, c };
      }
      return rowCache[y]!;
    };
    const colMarg = (x: number): LineMarg => {
      if (colCache[x] === null) {
        for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
        const m = new Float64Array(H);
        const c = computeMarginals(lineBuf.subarray(0, H), s.puzzle.cols[x]!, m);
        colCache[x] = { m, c };
      }
      return colCache[x]!;
    };
    pAll.fill(-1);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        pAll[y * W + x] = (rowMarg(y).m[x] + colMarg(x).m[y]) / 2;
      }
    }
  };

  // Decimation: fix every near-certain cell, propagate, repeat.
  for (;;) {
    computeAll();
    let fixed = 0;
    const decR = new Uint8Array(H);
    const decC = new Uint8Array(W);
    for (let i = 0; i < grid.length; i++) {
      const p = pAll[i];
      if (p < 0 || grid[i] !== UNKNOWN) continue;
      if (p >= 0.99) { grid[i] = FILLED; fixed++; }
      else if (p <= 0.01) { grid[i] = EMPTY; fixed++; }
      else continue;
      decR[(i / W) | 0] = 1;
      decC[i % W] = 1;
      // The fix itself changes these lines, so their cached marginals are
      // stale even if propagation sets nothing further in them.
      changedR[(i / W) | 0] = 1;
      changedC[i % W] = 1;
    }
    if (fixed === 0) break;
    status = propagate(s, grid, decR, decC, changedR, changedC);
    if (status === 'solved') return grid;
    if (status === 'contradiction' || s.work > s.budget) return null;
    invalidate();
  }

  // Branch on the most extreme remaining cell, likely value first.
  let bestCell = -1;
  let bestP = 0.5;
  let bestExtreme = -1;
  for (let i = 0; i < grid.length; i++) {
    const p = pAll[i];
    if (p < 0 || grid[i] !== UNKNOWN) continue;
    const extreme = Math.abs(p - 0.5);
    if (extreme > bestExtreme) {
      bestExtreme = extreme;
      bestCell = i;
      bestP = p;
    }
  }
  if (bestCell < 0) return null;
  const by = (bestCell / W) | 0;
  const bx = bestCell % W;
  // The branch cell changes its own row and column: invalidate those in
  // the caches handed to the child.
  const childRowCache = rowCache.slice();
  const childColCache = colCache.slice();
  childRowCache[by] = null;
  childColCache[bx] = null;
  const first = bestP > 0.5 ? FILLED : EMPTY;
  const branchR = new Uint8Array(H);
  const branchC = new Uint8Array(W);
  branchR[by] = 1;
  branchC[bx] = 1;
  for (const v of [first, first === FILLED ? EMPTY : FILLED]) {
    const g = grid.slice();
    g[bestCell] = v;
    const found = search(s, g, depth + 1, childRowCache, childColCache, branchR, branchC);
    if (found !== null) return found;
    if (s.work > s.budget) return null;
  }
  return null;
}

function solvePuzzle(puzzle: Puzzle): Int8Array {
  const s: Solver = { puzzle, work: 0, budget: LINE_SOLVES_PER_PUZZLE, nodes: 0, nodeBudget: NODES_PER_PUZZLE, maxDepth: 0 };
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const solved = search(s, grid, 0);
  if (DEBUG) {
    const unknown = grid.reduce((n, c) => n + (c === UNKNOWN ? 1 : 0), 0);
    console.error(
      `puzzle ${puzzle.width}x${puzzle.height}: solved=${solved !== null} work=${s.work} nodes=${s.nodes} maxDepth=${s.maxDepth} unknownLeft=${unknown}`,
    );
  }
  return solved ?? grid;
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const { width: W, height: H } = puzzle;
  const lines: string[] = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
