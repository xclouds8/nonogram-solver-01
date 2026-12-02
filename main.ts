// Nonogram solver — variant A (line propagation + DFS branching).
// Written from scratch for the make.fun nonogram-solver-01 bounty.
// Cell states: 0 = unknown, 1 = filled, 2 = empty. Grid is row-major Int8Array.
// Deterministic: no clock, no randomness; work is bounded by a node budget
// derived only from the grid size.
import * as fs from "node:fs";
import * as path from "node:path";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  id: string;
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.trim().split("\n");
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => {
    const t = l.trim();
    return t === "0" || t === "" ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? "0"));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? "0"));
  return { id, width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solver.
// Given a line's known cells and its clue, compute for every cell whether it
// must be FILLED, must be EMPTY, or is still undetermined, using forward and
// backward placement-feasibility tables. Returns false on contradiction.
// `cells` holds the current known states; `forced` is filled with the result
// (UNKNOWN where the cell is not forced).
// ---------------------------------------------------------------------------
function solveLine(
  cells: Int8Array,
  clue: number[],
  forced: Int8Array,
  fwd: Int8Array,
  bwd: Int8Array,
  prefEmpty: Int32Array,
  canFillBuf: Uint8Array,
  canEmptyBuf: Uint8Array,
): boolean {
  const n = cells.length;
  const k = clue.length;
  const stride = n + 1;
  // Prefix counts let every "block fits here" test run in O(1).
  for (let i = 0; i < n; i++) prefEmpty[i + 1] = prefEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
  const blockFits = (s: number, len: number): boolean =>
    prefEmpty[s + len] - prefEmpty[s] === 0;
  // fwd[j][i]: first j blocks fit inside cells [0, i).
  // fwd[0][i]: no block yet, so every cell before i must be emptiable.
  fwd[0 * stride + 0] = 1;
  for (let i = 1; i <= n; i++) {
    fwd[0 * stride + i] = cells[i - 1] !== FILLED && fwd[0 * stride + i - 1] ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    fwd[j * stride + 0] = 0;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      // Leave cell i-1 empty and keep the first j blocks inside [0, i-1).
      if (cells[i - 1] !== FILLED && fwd[j * stride + i - 1]) ok = 1;
      // Or end block j-1 exactly at i.
      if (!ok && i >= len && blockFits(i - len, len)) {
        const s = i - len;
        if (s === 0) {
          if (fwd[(j - 1) * stride + 0]) ok = 1;
        } else if (cells[s - 1] !== FILLED && fwd[(j - 1) * stride + s - 1]) {
          ok = 1;
        }
      }
      fwd[j * stride + i] = ok;
    }
  }
  // bwd[k][i]: no blocks left, every cell from i on must be emptiable.
  bwd[k * stride + n] = 1;
  for (let i = n - 1; i >= 0; i--) {
    bwd[k * stride + i] = cells[i] !== FILLED && bwd[k * stride + i + 1] ? 1 : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    bwd[j * stride + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      // Leave cell i empty and place blocks j.. inside [i+1, n).
      if (cells[i] !== FILLED && bwd[j * stride + i + 1]) ok = 1;
      // Or start block j exactly at i.
      if (!ok && i + len <= n && blockFits(i, len)) {
        const e = i + len;
        if (e === n) {
          if (bwd[(j + 1) * stride + n]) ok = 1;
        } else if (cells[e] !== FILLED && bwd[(j + 1) * stride + e + 1]) {
          ok = 1;
        }
      }
      bwd[j * stride + i] = ok;
    }
  }
  if (!fwd[k * stride + n]) return false;

  const canFill = canFillBuf.subarray(0, n);
  const canEmpty = canEmptyBuf.subarray(0, n);
  canFill.fill(0);
  canEmpty.fill(0);
  // A cell can be empty when some split of the blocks around it is feasible.
  for (let p = 0; p < n; p++) {
    if (cells[p] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * stride + p] && bwd[j * stride + p + 1]) { canEmpty[p] = 1; break; }
    }
  }
  // A cell can be filled when some block covers it in a feasible placement.
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (!blockFits(s, len)) continue;
      const beforeOk =
        s === 0
          ? fwd[j * stride + 0] === 1
          : cells[s - 1] !== FILLED && fwd[j * stride + s - 1] === 1;
      if (!beforeOk) continue;
      const e = s + len;
      const afterOk =
        e === n
          ? bwd[(j + 1) * stride + n] === 1
          : cells[e] !== FILLED && bwd[(j + 1) * stride + e + 1] === 1;
      if (!afterOk) continue;
      for (let t = s; t < e; t++) canFill[t] = 1;
    }
  }
  for (let p = 0; p < n; p++) {
    if (cells[p] !== UNKNOWN) {
      forced[p] = cells[p];
    } else if (canFill[p] && !canEmpty[p]) {
      forced[p] = FILLED;
    } else if (canEmpty[p] && !canFill[p]) {
      forced[p] = EMPTY;
    } else {
      forced[p] = UNKNOWN;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Per-puzzle solver state.
// ---------------------------------------------------------------------------
class Nonogram {
  p: Puzzle;
  grid: Int8Array;
  lineBuf: Int8Array;
  forcedBuf: Int8Array;
  fwdBuf: Int8Array;
  bwdBuf: Int8Array;
  prefEmptyBuf: Int32Array;
  canFillBuf: Uint8Array;
  canEmptyBuf: Uint8Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  rowQueue: number[];
  colQueue: number[];
  changedBuf: Int32Array;
  nodesUsed: number;
  nodeBudget: number;
  lineSolves: number;
  probeTrials: number;

  constructor(p: Puzzle) {
    this.p = p;
    this.grid = new Int8Array(p.width * p.height);
    const maxLen = Math.max(p.width, p.height);
    const maxBlocks =
      Math.max(
        ...p.rows.map((c) => c.length),
        ...p.cols.map((c) => c.length),
      ) + 1;
    this.lineBuf = new Int8Array(maxLen);
    this.forcedBuf = new Int8Array(maxLen);
    this.fwdBuf = new Int8Array(maxBlocks * (maxLen + 1));
    this.bwdBuf = new Int8Array(maxBlocks * (maxLen + 1));
    this.prefEmptyBuf = new Int32Array(maxLen + 1);
    this.canFillBuf = new Uint8Array(maxLen);
    this.canEmptyBuf = new Uint8Array(maxLen);
    this.rowDirty = new Uint8Array(p.height);
    this.colDirty = new Uint8Array(p.width);
    this.rowQueue = [];
    this.colQueue = [];
    this.changedBuf = new Int32Array(maxLen);
    this.nodesUsed = 0;
    this.lineSolves = 0;
    this.probeTrials = 0;
    // Node budget scales with grid size only (deterministic, no clock).
    this.nodeBudget = 500 + 3 * p.width * p.height;
  }

  // Solve one row or column in place. Returns the number of cells newly
  // determined (their positions along the line are in `changedOut`), or -1
  // on contradiction.
  applyLine(isRow: boolean, idx: number, changedOut: Int32Array): number {
    const { width, height } = this.p;
    const len = isRow ? width : height;
    const clue = isRow ? this.p.rows[idx] : this.p.cols[idx];
    const cells = this.lineBuf.subarray(0, len);
    for (let i = 0; i < len; i++) {
      cells[i] = isRow ? this.grid[idx * width + i] : this.grid[i * width + idx];
    }
    const forced = this.forcedBuf.subarray(0, len);
    this.lineSolves++;
    if (
      !solveLine(
        cells,
        clue,
        forced,
        this.fwdBuf,
        this.bwdBuf,
        this.prefEmptyBuf,
        this.canFillBuf,
        this.canEmptyBuf,
      )
    ) {
      return -1;
    }
    let nChanged = 0;
    for (let i = 0; i < len; i++) {
      if (forced[i] !== UNKNOWN && cells[i] === UNKNOWN) {
        if (isRow) this.grid[idx * width + i] = forced[i];
        else this.grid[i * width + idx] = forced[i];
        changedOut[nChanged++] = i;
      }
    }
    return nChanged;
  }

  // Propagate to a fixed point with dirty-line queues, starting only from
  // the seeded lines. Returns "solved" | "stuck" | "contradiction".
  propagate(seedRows: number[], seedCols: number[]): string {
    const { width, height } = this.p;
    const rowDirty = this.rowDirty;
    const colDirty = this.colDirty;
    const rowQueue = this.rowQueue;
    const colQueue = this.colQueue;
    rowDirty.fill(0);
    colDirty.fill(0);
    rowQueue.length = 0;
    colQueue.length = 0;
    for (const y of seedRows) {
      if (!rowDirty[y]) { rowDirty[y] = 1; rowQueue.push(y); }
    }
    for (const x of seedCols) {
      if (!colDirty[x]) { colDirty[x] = 1; colQueue.push(x); }
    }
    const changed = this.changedBuf;
    while (rowQueue.length > 0 || colQueue.length > 0) {
      while (rowQueue.length > 0) {
        const y = rowQueue.pop()!;
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        const nChanged = this.applyLine(true, y, changed);
        if (nChanged < 0) return "contradiction";
        for (let k = 0; k < nChanged; k++) {
          const x = changed[k];
          if (!colDirty[x]) { colDirty[x] = 1; colQueue.push(x); }
        }
      }
      while (colQueue.length > 0) {
        const x = colQueue.pop()!;
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        const nChanged = this.applyLine(false, x, changed);
        if (nChanged < 0) return "contradiction";
        for (let k = 0; k < nChanged; k++) {
          const y = changed[k];
          if (!rowDirty[y]) { rowDirty[y] = 1; rowQueue.push(y); }
        }
      }
    }
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === UNKNOWN) return "stuck";
    }
    return "solved";
  }

  countUnknownsInRow(y: number): number {
    let c = 0;
    const { width } = this.p;
    for (let x = 0; x < width; x++) if (this.grid[y * width + x] === UNKNOWN) c++;
    return c;
  }

  countUnknownsInCol(x: number): number {
    let c = 0;
    const { width, height } = this.p;
    for (let y = 0; y < height; y++) if (this.grid[y * width + x] === UNKNOWN) c++;
    return c;
  }

  // Depth-first search with cell branching. `seedRows`/`seedCols` are the
  // lines that may have become inconsistent after the branch that led here;
  // the root call seeds every line. Returns a solved grid copy, or null
  // when the budget is exhausted or the branch is contradictory.
  // The budget is this.nodeBudget; reset this.nodesUsed before each search.
  search(seedRows: number[], seedCols: number[]): Int8Array | null {
    this.nodesUsed++;
    if (this.nodesUsed > this.nodeBudget) return null;
    const status = this.propagate(seedRows, seedCols);
    if (status === "contradiction") return null;
    if (status === "solved") return this.grid.slice();
    // Pick the line with the fewest unknown cells; branch on its first
    // unknown cell. Ties break by lowest line index, rows before columns.
    const { width, height } = this.p;
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestIdx = 0;
    for (let y = 0; y < height; y++) {
      const c = this.countUnknownsInRow(y);
      if (c > 0 && c < bestCount) { bestCount = c; bestIsRow = true; bestIdx = y; }
    }
    for (let x = 0; x < width; x++) {
      const c = this.countUnknownsInCol(x);
      if (c > 0 && c < bestCount) { bestCount = c; bestIsRow = false; bestIdx = x; }
    }
    let cell = -1;
    if (bestIsRow) {
      for (let x = 0; x < width; x++) {
        if (this.grid[bestIdx * width + x] === UNKNOWN) { cell = bestIdx * width + x; break; }
      }
    } else {
      for (let y = 0; y < height; y++) {
        if (this.grid[y * width + bestIdx] === UNKNOWN) { cell = y * width + bestIdx; break; }
      }
    }
    const saved = this.grid.slice();
    const branchY = Math.floor(cell / width);
    const branchX = cell % width;
    for (const value of [FILLED, EMPTY]) {
      this.grid = saved.slice();
      this.grid[cell] = value;
      const result = this.search([branchY], [branchX]);
      if (result !== null) return result;
      if (this.nodesUsed > this.nodeBudget) {
        this.grid = saved;
        return null;
      }
    }
    this.grid = saved;
    return null;
  }

  countUnknowns(): number {
    let c = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) c++;
    return c;
  }

  // Probing fallback (runs only when cell-DFS exhausts its budget).
  // Repeated passes: for every unknown cell, try FILLED and EMPTY on a
  // scratch copy and propagate. A value that contradicts is ruled out, so
  // the cell is forced to the other value. Passes repeat until a pass
  // forces nothing, the grid is solved, or the trial budget is spent.
  // Work is bounded by trial count only (deterministic, no clock).
  // Returns "solved" | "stuck" | "contradiction".
  probe(trial: Nonogram, trialBudget: number): string {
    const { width, height } = this.p;
    const allRows: number[] = [];
    const allCols: number[] = [];
    for (let y = 0; y < height; y++) allRows.push(y);
    for (let x = 0; x < width; x++) allCols.push(x);
    let trials = 0;
    for (let pass = 0; pass < 60; pass++) {
      if (trials >= trialBudget) break;
      let forced = 0;
      // Incremental: each trial reads the live grid, so forcings made
      // earlier in this same pass are visible to later trials in the pass.
      for (let cell = 0; cell < width * height; cell++) {
        if (this.grid[cell] !== UNKNOWN) continue;
        if (trials + 2 > trialBudget) break;
        const y = Math.floor(cell / width);
        const x = cell % width;
        let contraFilled = false;
        let contraEmpty = false;
        for (const value of [FILLED, EMPTY]) {
          trial.grid = this.grid.slice();
          trial.grid[cell] = value;
          trials++;
          const st = trial.propagate([y], [x]);
          if (st === "contradiction") {
            if (value === FILLED) contraFilled = true;
            else contraEmpty = true;
          }
        }
        if (contraFilled && contraEmpty) {
          this.probeTrials = trials;
          return "contradiction";
        }
        if (contraFilled) { this.grid[cell] = EMPTY; forced++; }
        else if (contraEmpty) { this.grid[cell] = FILLED; forced++; }
      }
      const st = this.propagate(allRows, allCols);
      this.probeTrials = trials;
      if (st !== "stuck") return st;
      if (forced === 0) break;
    }
    this.probeTrials = trials;
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === UNKNOWN) return "stuck";
    }
    return "solved";
  }

  solve(): { grid: Int8Array; solved: boolean } {
    const allRows: number[] = [];
    const allCols: number[] = [];
    for (let y = 0; y < this.p.height; y++) allRows.push(y);
    for (let x = 0; x < this.p.width; x++) allCols.push(x);
    // 1. Root propagation.
    const rootStatus = this.propagate(allRows, allCols);
    if (rootStatus === "solved") return { grid: this.grid.slice(), solved: true };
    if (rootStatus === "contradiction") {
      return { grid: this.grid.slice(), solved: false };
    }
    // 2. Cell-DFS with a modest first budget (solves the easy puzzles fast
    // and fails fast on the hard ones; a medium puzzle that needs more
    // gets a second chance after probing, below).
    const fullBudget = 500 + 3 * this.p.width * this.p.height;
    this.nodeBudget = Math.min(600, fullBudget);
    this.nodesUsed = 0;
    const first = this.search(allRows, allCols);
    if (first !== null) return { grid: first, solved: true };
    // 3. Probing fallback: tighten the grid, then DFS again — but only if
    // probing actually tightened it (otherwise the second DFS is wasted).
    const unknownsBefore = this.countUnknowns();
    const trial = new Nonogram(this.p);
    const probeStatus = this.probe(trial, 400000);
    if (probeStatus === "solved") return { grid: this.grid.slice(), solved: true };
    if (probeStatus !== "contradiction") {
      const unknownsAfter = this.countUnknowns();
      if (unknownsBefore - unknownsAfter >= Math.max(20, unknownsBefore / 10)) {
        this.nodeBudget = Math.min(fullBudget, 3000);
        this.nodesUsed = 0;
        const second = this.search(allRows, allCols);
        if (second !== null) return { grid: second, solved: true };
      }
    }
    // 4. Budget exhausted: output the best-known grid (the probed grid if
    // probing ran, else the propagation result). Unknowns become '.'.
    // If probing proved a contradiction, fall back to a fresh propagation.
    if (probeStatus === "contradiction") {
      this.grid = new Int8Array(this.p.width * this.p.height);
      this.nodesUsed = 0;
      this.propagate(allRows, allCols);
    }
    return { grid: this.grid.slice(), solved: false };
  }
}

function render(grid: Int8Array, width: number, height: number): string {
  const out: string[] = [];
  for (let y = 0; y < height; y++) {
    let row = "";
    for (let x = 0; x < width; x++) {
      row += grid[y * width + x] === FILLED ? "#" : ".";
    }
    out.push(row);
  }
  return out.join("\n") + "\n";
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const ids = fs
    .readdirSync(inputDir, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort();
  for (const id of ids) {
    const text = fs.readFileSync(path.join(inputDir, id, "puzzle.txt"), "utf8");
    const puzzle = parsePuzzle(id, text);
    const solver = new Nonogram(puzzle);
    const { grid } = solver.solve();
    const outDir = path.join(outputDir, id);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, "solution.txt"), render(grid, puzzle.width, puzzle.height));
  }
}

main();
