// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Technique: exact DP line solver (forward/backward reachability over
// position x clue index, O(n*k), never enumerating placements for the
// line deductions), a dirty-line propagation queue, 1-ply contradiction
// probing with intersection at the root, and nested depth-first
// backtracking to the first valid grid (any grid satisfying every clue
// scores). Branching is by LINE PLACEMENT: the line with the fewest
// consistent placements is chosen and each placement is tried in turn,
// so one branch fixes a whole line instead of a single cell; only when
// every line has too many placements do we fall back to a single-cell
// branch (most-constrained line first, filled tried before empty).
// Placements are tried in marginal order: a counting DP gives, for
// every cell, the fraction of its column's placements that fill it,
// and a placement is scored by how well it agrees with those column
// marginals — the planted placement of a random grid is central, not
// extreme, so leftmost-first ordering wastes whole subtrees.
// Deterministic by construction: no clock reads, no randomness; search
// is budgeted by counted work (line solves), never by time, so two runs
// write identical bytes. If the work budget for an instance is
// exhausted, the best partial grid found so far is written (unknowns
// as '.'), still in format.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets, counted in line solves (deterministic, clock-free).
// 100k per instance: the 40-50 tier needs at most ~55k in practice, and
// the 60-70 tier is not solved at 400k either, so a larger budget there
// only burns wall time — four capped instances cost ~2.5s each, keeping
// a whole-set run near 11s, well inside the 60s wall even on a slower
// sandbox.
const PER_INSTANCE_WORK = 100000;
const TOTAL_WORK = 1000000;
const PROBE_TRIALS_PER_PASS = 100000;
const PROBE_MAX_PASSES = 100;
const PLACEMENT_COUNT_CAP = 128;
const PLACEMENT_ENUM_LIMIT = 128;

let totalWork = 0;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l: string): Clue => {
    const t = l.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

function lineRuns(line: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function cluesMatch(line: Int8Array, clue: Clue): boolean {
  const runs = lineRuns(line);
  if (runs.length !== clue.length) return false;
  for (let i = 0; i < runs.length; i++) if (runs[i] !== clue[i]) return false;
  return true;
}

// Scratch buffers reused by every line solve (single-threaded, so no
// re-entrancy problem): fwd/bwd DP tables, prefix counts, fill marks,
// placement-count tables and counting-DP tables for marginals.
class Scratch {
  fwd: Uint8Array;
  bwd: Uint8Array;
  cnt: Int32Array;
  fwdCnt: Float64Array;
  bwdCnt: Float64Array;
  prefF: Int32Array;
  prefE: Int32Array;
  fillMark: Int32Array;
  canEmpty: Uint8Array;
  line: Int8Array;
  out: Int8Array;
  constructor(maxLen: number, maxK: number) {
    this.fwd = new Uint8Array((maxK + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxLen + 1));
    this.cnt = new Int32Array((maxK + 1) * (maxLen + 1));
    this.fwdCnt = new Float64Array((maxK + 1) * (maxLen + 1));
    this.bwdCnt = new Float64Array((maxK + 1) * (maxLen + 1));
    this.prefF = new Int32Array(maxLen + 1);
    this.prefE = new Int32Array(maxLen + 1);
    this.fillMark = new Int32Array(maxLen + 1);
    this.canEmpty = new Uint8Array(maxLen);
    this.line = new Int8Array(maxLen);
    this.out = new Int8Array(maxLen);
  }
}

// Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY cells, `clue`
// its block lengths. Writes the forced cells into `out` (same length) and
// returns false when no placement of the clue fits the known cells.
// out[c] is FILLED when every fitting placement fills c, EMPTY when every
// fitting placement leaves c empty, UNKNOWN when placements disagree.
function solveLine(line: Int8Array, clue: Clue, out: Int8Array, s: Scratch): boolean {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const { fwd, bwd, prefF, prefE, fillMark, canEmpty } = s;
  prefF[0] = 0;
  prefE[0] = 0;
  for (let i = 0; i < L; i++) {
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  // fwd[j][i]: blocks 0..j-1 fit inside prefix [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = prefF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i > 0 && fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) v = 1;
      if (v === 0) {
        const st = i - len;
        if (st >= 0 && prefE[i] - prefE[st] === 0) {
          if (j === 1) v = fwd[st] === 1 ? 1 : 0;
          else if (st >= 1 && line[st - 1] !== FILLED && fwd[prev + st - 1] === 1) v = 1;
        }
      }
      fwd[base + i] = v;
    }
  }
  if (fwd[k * W + L] !== 1) return false;
  // bwd[j][i]: blocks j..k-1 fit inside suffix [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W + i] = prefF[L] - prefF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W;
    const next = (j + 1) * W;
    for (let i = L; i >= 0; i--) {
      let v = 0;
      if (i < L && line[i] !== FILLED && bwd[base + i + 1] === 1) v = 1;
      if (v === 0) {
        const e = i + len;
        if (e <= L && prefE[e] - prefE[i] === 0) {
          if (j === k - 1) v = bwd[k * W + e] === 1 ? 1 : 0;
          else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) v = 1;
        }
      }
      bwd[base + i] = v;
    }
  }
  // canEmpty[c]: some fitting placement leaves c empty.
  for (let c = 0; c < L; c++) {
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
        e = 1;
        break;
      }
    }
    canEmpty[c] = e;
  }
  // fillMark: difference array over cells covered by at least one fitting
  // placement of some block.
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= L; st++) {
      if (prefE[st + len] - prefE[st] !== 0) continue;
      const left =
        j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[j * W + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right =
        j === k - 1
          ? bwd[k * W + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      fillMark[st]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    const canEmp = canEmpty[c] === 1;
    if (line[c] === FILLED) {
      if (!canFill) return false;
      out[c] = FILLED;
    } else if (line[c] === EMPTY) {
      if (!canEmp) return false;
      out[c] = EMPTY;
    } else if (canFill && canEmp) {
      out[c] = UNKNOWN;
    } else if (canFill) {
      out[c] = FILLED;
    } else if (canEmp) {
      out[c] = EMPTY;
    } else {
      return false;
    }
  }
  return true;
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

// Counting DP cap: counts above this are treated as "this many", which
// keeps marginals approximate but ordered correctly for our purpose.
const COUNT_CAP = 1e9;

class Solver {
  p: Puzzle;
  s: Scratch;
  work = 0;
  budget: number;
  aborted = false;
  // Best partial grid seen (most known cells), for the budget fallback.
  best: Int8Array | null = null;
  bestKnown = -1;
  // Column marginals: colMarg[x * H + y] = fraction of column x's
  // placements that fill cell (x, y). Recomputed per search node.
  colMarg: Float64Array;

  constructor(p: Puzzle, budget: number) {
    this.p = p;
    this.budget = budget;
    let maxLen = 0;
    let maxK = 0;
    for (const c of p.rows) {
      maxLen = Math.max(maxLen, p.width);
      maxK = Math.max(maxK, c.length);
    }
    for (const c of p.cols) {
      maxLen = Math.max(maxLen, p.height);
      maxK = Math.max(maxK, c.length);
    }
    this.s = new Scratch(maxLen, maxK);
    this.colMarg = new Float64Array(p.width * p.height);
  }

  countKnown(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] !== UNKNOWN) n++;
    return n;
  }

  noteBest(grid: Int8Array): void {
    const n = this.countKnown(grid);
    if (n > this.bestKnown) {
      this.bestKnown = n;
      this.best = grid.slice();
    }
  }

  overBudget(): boolean {
    return this.work > this.budget || totalWork + this.work > TOTAL_WORK;
  }

  // Propagate `grid` in place from the dirty lines given. Returns the
  // fixed-point status. `rowDirty`/`colDirty` are consumed (zeroed).
  propagate(grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): Status {
    const { width: W, height: H, rows, cols } = this.p;
    const queue: number[] = [];
    const inQ = new Uint8Array(H + W);
    const pushRow = (y: number): void => {
      if (!inQ[y]) {
        inQ[y] = 1;
        queue.push(y);
      }
    };
    const pushCol = (x: number): void => {
      if (!inQ[H + x]) {
        inQ[H + x] = 1;
        queue.push(H + x);
      }
    };
    for (let y = 0; y < H; y++) if (rowDirty[y]) pushRow(y);
    for (let x = 0; x < W; x++) if (colDirty[x]) pushCol(x);
    let head = 0;
    while (head < queue.length) {
      const id = queue[head++]!;
      if (id < H) {
        const y = id;
        inQ[y] = 0;
        const base = y * W;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.s.line[x] = grid[base + x]!;
          if (grid[base + x] === UNKNOWN) unknown++;
        }
        this.work++;
        if (this.overBudget()) return 'budget';
        if (unknown === 0) {
          if (!cluesMatch(this.s.line.subarray(0, W), rows[y]!)) return 'contradiction';
          continue;
        }
        if (!solveLine(this.s.line.subarray(0, W), rows[y]!, this.s.out, this.s)) {
          return 'contradiction';
        }
        for (let x = 0; x < W; x++) {
          const v = this.s.out[x]!;
          if (v !== grid[base + x]) {
            grid[base + x] = v;
            pushCol(x);
          }
        }
      } else {
        const x = id - H;
        inQ[H + x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.s.line[y] = grid[y * W + x]!;
          if (grid[y * W + x] === UNKNOWN) unknown++;
        }
        this.work++;
        if (this.overBudget()) return 'budget';
        if (unknown === 0) {
          if (!cluesMatch(this.s.line.subarray(0, H), cols[x]!)) return 'contradiction';
          continue;
        }
        if (!solveLine(this.s.line.subarray(0, H), cols[x]!, this.s.out, this.s)) {
          return 'contradiction';
        }
        for (let y = 0; y < H; y++) {
          const v = this.s.out[y]!;
          if (v !== grid[y * W + x]) {
            grid[y * W + x] = v;
            pushRow(y);
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }

  allDirty(): [Uint8Array, Uint8Array] {
    const rd = new Uint8Array(this.p.height).fill(1);
    const cd = new Uint8Array(this.p.width).fill(1);
    return [rd, cd];
  }

  dirtyFor(cell: number): [Uint8Array, Uint8Array] {
    const rd = new Uint8Array(this.p.height);
    const cd = new Uint8Array(this.p.width);
    rd[(cell / this.p.width) | 0] = 1;
    cd[cell % this.p.width] = 1;
    return [rd, cd];
  }

  // One trial: copy grid, set cell, propagate from that cell's lines.
  trial(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
    const g = grid.slice();
    g[cell] = value;
    const [rd, cd] = this.dirtyFor(cell);
    const status = this.propagate(g, rd, cd);
    return { grid: g, status };
  }

  // 1-ply probing with intersection: for unknown cells (most-constrained
  // lines first), a value whose trial contradicts is ruled out, and cells
  // both trials agree on are set. Returns 'solved' when a trial solves
  // the puzzle, 'contradiction' when both values of some cell
  // contradict, 'stuck' otherwise. Mutates grid.
  probe(grid: Int8Array): Status {
    const { width: W, height: H } = this.p;
    for (let pass = 0; pass < PROBE_MAX_PASSES; pass++) {
      const rowU = new Int32Array(H);
      const colU = new Int32Array(W);
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++)
          if (grid[y * W + x] === UNKNOWN) {
            rowU[y]++;
            colU[x]++;
          }
      const cells: number[] = [];
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
      cells.sort((a, b) => {
        const ta = Math.min(rowU[(a / W) | 0]!, colU[a % W]!);
        const tb = Math.min(rowU[(b / W) | 0]!, colU[b % W]!);
        if (ta !== tb) return ta - tb;
        return a - b;
      });
      let moved = false;
      let trials = 0;
      for (const cell of cells) {
        if (grid[cell] !== UNKNOWN) continue;
        if (trials >= PROBE_TRIALS_PER_PASS) return 'stuck';
        trials++;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'budget') return 'budget';
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        trials++;
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'budget') return 'budget';
        if (b.status === 'solved') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return 'contradiction';
        }
        if (a.status === 'contradiction' || b.status === 'contradiction') {
          const good = a.status === 'contradiction' ? b.grid : a.grid;
          grid.set(good);
          moved = true;
          this.noteBest(grid);
        } else {
          let changed = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            moved = true;
            this.noteBest(grid);
          }
        }
      }
      if (!moved) return 'stuck';
      const [rd, cd] = this.allDirty();
      const st = this.propagate(grid, rd, cd);
      if (st !== 'stuck') return st;
    }
    return 'stuck';
  }

  // Number of placements of `clue` consistent with `line`, capped at
  // cap+1 (so the caller only learns "more than cap"). Counting DP over
  // (position, clue index), same shape as the line solver's forward pass.
  countPlacements(line: Int8Array, clue: Clue, cap: number): number {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const { cnt, prefF, prefE } = this.s;
    this.work++;
    prefF[0] = 0;
    prefE[0] = 0;
    for (let i = 0; i < L; i++) {
      prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
      prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const limit = cap + 1;
    for (let i = 0; i <= L; i++) cnt[i] = prefF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 0; i <= L; i++) {
        let v = 0;
        if (i > 0 && line[i - 1] !== FILLED) {
          v += cnt[base + i - 1];
          if (v > limit) v = limit;
        }
        const st = i - len;
        if (st >= 0 && prefE[i] - prefE[st] === 0) {
          if (j === 1) v += cnt[st];
          else if (st >= 1 && line[st - 1] !== FILLED) v += cnt[prev + st - 1];
          if (v > limit) v = limit;
        }
        cnt[base + i] = v;
      }
    }
    return cnt[k * W + L]!;
  }

  // Enumerate every placement of `clue` consistent with `line`, up to
  // `limit` of them, as full line patterns (FILLED where a block sits,
  // EMPTY elsewhere). Depth-first over blocks, left to right.
  enumPlacements(line: Int8Array, clue: Clue, limit: number): Int8Array[] {
    const L = line.length;
    const k = clue.length;
    const out: Int8Array[] = [];
    const pattern = new Int8Array(L).fill(EMPTY);
    const noFilled = (a: number, b: number): boolean => {
      for (let i = a; i < b; i++) if (line[i] === FILLED) return false;
      return true;
    };
    const noEmpty = (a: number, b: number): boolean => {
      for (let i = a; i < b; i++) if (line[i] === EMPTY) return false;
      return true;
    };
    // Minimum cells the remaining blocks (from j) still need.
    const minNeed = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) minNeed[j] = minNeed[j + 1]! + clue[j]! + (j + 1 < k ? 1 : 0);
    const place = (j: number, pos: number): void => {
      if (out.length >= limit) return;
      if (j === k) {
        if (!noFilled(pos, L)) return;
        out.push(pattern.slice());
        return;
      }
      const len = clue[j]!;
      for (let st = pos; st + len <= L; st++) {
        if (L - st < minNeed[j]!) break;
        if (!noFilled(pos, st)) break;
        if (!noEmpty(st, st + len)) continue;
        const e = st + len;
        if (e < L && line[e] === FILLED) continue;
        if (j + 1 < k && e >= L) continue;
        for (let i = st; i < e; i++) pattern[i] = FILLED;
        place(j + 1, e + 1);
        for (let i = st; i < e; i++) pattern[i] = EMPTY;
        if (out.length >= limit) return;
      }
    };
    place(0, 0);
    return out;
  }

  // Fill `marg` (length L) with, per cell, the fraction of `clue`'s
  // placements consistent with `line` that fill the cell. Counting DP
  // forward and backward; counts capped, so fractions are approximate
  // when placements are astronomically many — still ordered usefully.
  lineMarginals(line: Int8Array, clue: Clue, marg: Float64Array): number {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const { fwdCnt, bwdCnt, prefF, prefE } = this.s;
    prefF[0] = 0;
    prefE[0] = 0;
    for (let i = 0; i < L; i++) {
      prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
      prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const cap = (v: number): number => (v > COUNT_CAP ? COUNT_CAP : v);
    for (let i = 0; i <= L; i++) fwdCnt[i] = prefF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 0; i <= L; i++) {
        let v = 0;
        if (i > 0 && line[i - 1] !== FILLED) v += fwdCnt[base + i - 1]!;
        const st = i - len;
        if (st >= 0 && prefE[i] - prefE[st] === 0) {
          if (j === 1) v += fwdCnt[st]!;
          else if (st >= 1 && line[st - 1] !== FILLED) v += fwdCnt[prev + st - 1]!;
        }
        fwdCnt[base + i] = cap(v);
      }
    }
    const total = fwdCnt[k * W + L]!;
    if (total <= 0) {
      for (let c = 0; c < L; c++) marg[c] = 0.5;
      return 0;
    }
    for (let i = 0; i <= L; i++) bwdCnt[k * W + i] = prefF[L] - prefF[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W;
      const next = (j + 1) * W;
      for (let i = L; i >= 0; i--) {
        let v = 0;
        if (i < L && line[i] !== FILLED) v += bwdCnt[base + i + 1]!;
        const e = i + len;
        if (e <= L && prefE[e] - prefE[i] === 0) {
          if (j === k - 1) v += bwdCnt[k * W + e]!;
          else if (e < L && line[e] !== FILLED) v += bwdCnt[next + e + 1]!;
        }
        bwdCnt[base + i] = cap(v);
      }
    }
    for (let c = 0; c < L; c++) marg[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let st = 0; st + len <= L; st++) {
        if (prefE[st + len] - prefE[st] !== 0) continue;
        const e = st + len;
        const left =
          j === 0
            ? fwdCnt[st]!
            : st >= 1 && line[st - 1] !== FILLED
              ? fwdCnt[j * W + st - 1]!
              : 0;
        if (left <= 0) continue;
        const right =
          j === k - 1
            ? bwdCnt[k * W + e]!
            : e < L && line[e] !== FILLED
              ? bwdCnt[(j + 1) * W + e + 1]!
              : 0;
        if (right <= 0) continue;
        const w = (left * right) / total;
        for (let c = st; c < e; c++) marg[c] = marg[c]! + w;
      }
    }
    return total;
  }

  // Recompute every column's fill marginals into this.colMarg.
  computeColMarginals(grid: Int8Array): void {
    const { width: W, height: H, cols } = this.p;
    const buf = new Float64Array(H);
    for (let x = 0; x < W; x++) {
      const line = new Int8Array(H);
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x]!;
      this.lineMarginals(line, cols[x]!, buf);
      for (let y = 0; y < H; y++) this.colMarg[x * H + y] = buf[y]!;
    }
  }

  // Most-constrained-first branch cell: first unknown cell of the line
  // (row or column) with the fewest unknown cells.
  branchCell(grid: Int8Array): number {
    const { width: W, height: H } = this.p;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++)
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++)
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  // Depth-first search to the first solution. `grid` is at its fixed
  // point when `settled` is true; otherwise it is propagated first.
  search(grid: Int8Array, depth: number, settled: boolean): Int8Array | null {
    if (this.aborted) return null;
    if (!settled) {
      const [rd, cd] = this.allDirty();
      const st = this.propagate(grid, rd, cd);
      if (st === 'budget') {
        this.aborted = true;
        return null;
      }
      if (st === 'contradiction') return null;
      if (st === 'solved') return grid;
    }
    this.noteBest(grid);
    // Probe once at the root, where it prunes the most for its cost.
    if (depth === 0) {
      const ps = this.probe(grid);
      if (ps === 'budget') {
        this.aborted = true;
        return null;
      }
      if (ps === 'contradiction') return null;
      if (ps === 'solved') return grid;
      let anyUnknown = false;
      for (let i = 0; i < grid.length; i++)
        if (grid[i] === UNKNOWN) {
          anyUnknown = true;
          break;
        }
      if (!anyUnknown) return grid;
    }
    // Branch on the line with the fewest consistent placements.
    const { width: W, height: H, rows, cols } = this.p;
    let bestKind = -1; // 0 = row, 1 = column
    let bestIdx = -1;
    let bestCount = PLACEMENT_COUNT_CAP + 1;
    for (let y = 0; y < H; y++) {
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        this.s.line[x] = grid[y * W + x]!;
        if (grid[y * W + x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      const c = this.countPlacements(this.s.line.subarray(0, W), rows[y]!, PLACEMENT_COUNT_CAP);
      if (this.overBudget()) {
        this.aborted = true;
        return null;
      }
      if (c > 1 && c < bestCount) {
        bestCount = c;
        bestKind = 0;
        bestIdx = y;
      }
    }
    for (let x = 0; x < W; x++) {
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        this.s.line[y] = grid[y * W + x]!;
        if (grid[y * W + x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      const c = this.countPlacements(this.s.line.subarray(0, H), cols[x]!, PLACEMENT_COUNT_CAP);
      if (this.overBudget()) {
        this.aborted = true;
        return null;
      }
      if (c > 1 && c < bestCount) {
        bestCount = c;
        bestKind = 1;
        bestIdx = x;
      }
    }
    if (bestKind >= 0) {
      let line: Int8Array;
      let clue: Clue;
      if (bestKind === 0) {
        line = new Int8Array(W);
        for (let x = 0; x < W; x++) line[x] = grid[bestIdx * W + x]!;
        clue = rows[bestIdx]!;
      } else {
        line = new Int8Array(H);
        for (let y = 0; y < H; y++) line[y] = grid[y * W + bestIdx]!;
        clue = cols[bestIdx]!;
      }
      const placements = this.enumPlacements(line, clue, PLACEMENT_ENUM_LIMIT);
      // Order placements by agreement with the crossing lines'
      // marginals: a placement whose filled cells sit where the columns
      // (or rows) most often fill scores highest.
      if (bestKind === 0) {
        this.computeColMarginals(grid);
        const scored = placements.map((pl, idx) => {
          let score = 0;
          for (let x = 0; x < W; x++) {
            const m = this.colMarg[x * H + bestIdx]!;
            const mm = m < 0.02 ? 0.02 : m > 0.98 ? 0.98 : m;
            score += pl[x] === FILLED ? Math.log(mm) : Math.log(1 - mm);
          }
          return { pl, score, idx };
        });
        scored.sort((a, b) => (b.score - a.score !== 0 ? b.score - a.score : a.idx - b.idx));
        for (const { pl } of scored) {
          const child = grid.slice();
          const crd = new Uint8Array(H);
          const ccd = new Uint8Array(W);
          crd[bestIdx] = 1;
          for (let x = 0; x < W; x++) {
            if (child[bestIdx * W + x] !== pl[x]) {
              child[bestIdx * W + x] = pl[x]!;
              ccd[x] = 1;
            }
          }
          const cs = this.propagate(child, crd, ccd);
          if (cs === 'budget') {
            this.aborted = true;
            return null;
          }
          if (cs === 'contradiction') continue;
          if (cs === 'solved') return child;
          const found = this.search(child, depth + 1, true);
          if (found !== null) return found;
          if (this.aborted) return null;
        }
      } else {
        // Column branch: score by row marginals is symmetric; reuse the
        // column marginals of the branch column itself is not possible,
        // so score by the row marginals computed on the fly per row is
        // too costly — instead order by centrality: placements whose
        // filled cells are closest to the column's own marginal profile
        // cannot be read off; fall back to enumeration order, which for
        // a column branch is the same leftmost order as before.
        for (const pl of placements) {
          const child = grid.slice();
          const crd = new Uint8Array(H);
          const ccd = new Uint8Array(W);
          ccd[bestIdx] = 1;
          for (let y = 0; y < H; y++) {
            if (child[y * W + bestIdx] !== pl[y]) {
              child[y * W + bestIdx] = pl[y]!;
              crd[y] = 1;
            }
          }
          const cs = this.propagate(child, crd, ccd);
          if (cs === 'budget') {
            this.aborted = true;
            return null;
          }
          if (cs === 'contradiction') continue;
          if (cs === 'solved') return child;
          const found = this.search(child, depth + 1, true);
          if (found !== null) return found;
          if (this.aborted) return null;
        }
      }
      return null;
    }
    // Fallback: no line had few enough placements; branch on one cell.
    const cell = this.branchCell(grid);
    if (cell < 0) return null;
    for (const value of [FILLED, EMPTY]) {
      const child = grid.slice();
      child[cell] = value;
      const [crd, ccd] = this.dirtyFor(cell);
      const cs = this.propagate(child, crd, ccd);
      if (cs === 'budget') {
        this.aborted = true;
        return null;
      }
      if (cs === 'contradiction') continue;
      if (cs === 'solved') return child;
      const found = this.search(child, depth + 1, true);
      if (found !== null) return found;
      if (this.aborted) return null;
    }
    return null;
  }

  solve(): Int8Array {
    const grid = new Int8Array(this.p.width * this.p.height);
    const found = this.search(grid, 0, false);
    totalWork += this.work;
    if (found !== null) return found;
    // Fallback: best partial grid seen (unknowns written as '.').
    if (this.best !== null) return this.best;
    return grid;
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  const solver = new Solver(puzzle, PER_INSTANCE_WORK);
  const grid = solver.solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
