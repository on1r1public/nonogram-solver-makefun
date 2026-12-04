// Nonogram solver v3.
//
// Techniques (learned from the published solver literature and
// reimplemented here from scratch):
//  - Exact line solving by forward/backward DP over a clue automaton
//    (the LalaFrogKK approach: DP line solving, O(states * length)).
//  - A counting variant of the same DP gives, per line, the number of
//    completions and per-cell filled counts (marginals), used to pick
//    branch lines/cells and to order values.
//  - Line-solution caching (pbnsolve, after the BGU solver): the forced
//    result of solving a line is memoised by (line, cell states); search
//    re-solves the same line states constantly, so most calls hit.
//  - Probing at every search node (pbnsolve's probing, LalaFrogKK's
//    fully probing): candidate cells are tentatively set both ways and
//    propagated. A value that contradicts forces the other value; a
//    value that solves the puzzle ends the search; cells forced to the
//    same value by both branches are merged in for free; otherwise the
//    probe ratings (cells determined per branch) choose the branch cell
//    and the value order. Probing is mostly contradiction hunting:
//    on hard puzzles most probes end in contradiction or solution.
//  - Depth-first search underneath, with snapshots per level.
//  - For the large puzzles (planted iid random grids, where the line
//    constraints are individually weak and plain search thrashes):
//    belief propagation with decimation. Rows and columns are factors
//    of a factor graph; a factor's message to a cell is computed by a
//    weighted forward/backward DP over the same line automaton.
//    Iterating the messages makes row and column opinions consistent
//    (far stronger than single-line marginals); the most biased cells
//    are then fixed in batches, exact propagation harvests the
//    consequences, and a contradicted batch is retried with its least
//    confident cell flipped, else the exact search takes over.
//
// All budgets are counted in work units (weighted line solves), never
// in time, and no randomness or clock is read anywhere, so two runs
// write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;
const SOLVED = 1, UNSAT = 0, BUDGET = -1;

// ---------- parsing (same form the checker reads) ----------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' || l.trim() === '' ? [] : l.trim().split(' ').map(Number));
  return {
    W, H,
    rowClues: lines.slice(1, 1 + H).map(clue),
    colClues: lines.slice(1 + H, 1 + H + W).map(clue),
  };
}

// ---------- per-line automaton ----------
// State (j, r): j = current block index, r = cells of block j already
// placed (r = 0 means "in the gap before block j"). Encoded j*(maxB+1)+r.
function buildLine(blocks) {
  const m = blocks.length;
  let maxB = 0;
  for (const b of blocks) if (b > maxB) maxB = b;
  const stride = maxB + 1;
  const nStates = (m + 1) * stride;
  const tF = new Int32Array(nStates).fill(-1); // state after a filled cell
  const tE = new Int32Array(nStates).fill(-1); // state after an empty cell
  for (let j = 0; j <= m; j++) {
    const s0 = j * stride;
    tE[s0] = s0; // in a gap, an empty cell stays in the gap
    if (j < m) {
      tF[s0] = j * stride + 1;
      for (let r = 1; r < blocks[j]; r++) tF[j * stride + r] = j * stride + r + 1;
      tE[j * stride + blocks[j]] = (j + 1) * stride; // block done: empty moves on
    }
  }
  const accept = new Uint8Array(nStates);
  accept[m * stride] = 1;
  if (m > 0) accept[(m - 1) * stride + blocks[m - 1]] = 1;
  return { blocks, m, nStates, tF, tE, accept };
}

// ---------- solver for one puzzle ----------
function solvePuzzle(P, workBudget) {
  const { W, H } = P;
  const N = W * H;
  const grid = new Int8Array(N); // row-major: 0 unknown / 1 filled / 2 empty
  const rowLines = P.rowClues.map(buildLine);
  const colLines = P.colClues.map(buildLine);
  const nLines = H + W;
  let maxStates = 1;
  const maxLen = Math.max(W, H);
  for (const L of rowLines.concat(colLines)) if (L.nStates > maxStates) maxStates = L.nStates;

  // --- boolean DP scratch (active-state lists, as in v1) ---
  const AF = new Int32Array((maxLen + 1) * maxStates);
  const AFcnt = new Int32Array(maxLen + 1);
  const Bset = new Uint8Array((maxLen + 1) * maxStates);
  const seen = new Uint8Array(maxStates);
  const lineCells = new Int8Array(maxLen);
  // --- counting DP scratch ---
  const FC = new Float64Array((maxLen + 1) * maxStates);
  const BC = new Float64Array((maxLen + 1) * maxStates);
  const CAP = 1e15;

  let work = 0; // weighted line solves spent
  const cache = new Map(); // lineId|states -> Int8Array forced | null
  const countCache = new Map(); // lineId|states -> {count, filled} | null
  const CACHE_MAX = 400000;
  let lastChanged = []; // cells set by the most recent propagate()

  // Solve one line of grid `g` exactly (boolean DP). Returns a forced
  // array (values for every cell of the line), or null on contradiction.
  function solveLineBool(L, isRow, idx, g) {
    const n = isRow ? W : H;
    let unknowns = 0;
    for (let i = 0; i < n; i++) {
      const v = isRow ? g[idx * W + i] : g[i * W + idx];
      lineCells[i] = v;
      if (v === UNKNOWN) unknowns++;
    }
    const lineId = isRow ? idx : H + idx;
    if (unknowns === 0) {
      // Fast path: a finished line only needs its runs checked.
      let bi = 0, run = 0;
      for (let i = 0; i < n; i++) {
        if (lineCells[i] === FILLED) run++;
        else if (run > 0) { if (L.blocks[bi++] !== run) return null; run = 0; }
      }
      if (run > 0) { if (L.blocks[bi++] !== run) return null; }
      if (bi !== L.m) return null;
      return Int8Array.from(lineCells.subarray(0, n));
    }
    // Cache lookup (pbnsolve/BGU line-solution caching).
    let key = lineId + '|';
    for (let i = 0; i < n; i++) key += lineCells[i];
    const hit = cache.get(key);
    if (hit !== undefined) { work += 1; return hit; }
    work += 10;
    const S = L.nStates;
    AF[0] = 0;
    AFcnt[0] = 1;
    for (let i = 0; i < n; i++) {
      const c = lineCells[i];
      const base = i * S, next = (i + 1) * S;
      let cnt = 0;
      for (let a = 0; a < AFcnt[i]; a++) {
        const s = AF[base + a];
        if (c !== EMPTY) { const t = L.tF[s]; if (t >= 0 && !seen[t]) { seen[t] = 1; AF[next + cnt++] = t; } }
        if (c !== FILLED) { const t = L.tE[s]; if (t >= 0 && !seen[t]) { seen[t] = 1; AF[next + cnt++] = t; } }
      }
      AFcnt[i + 1] = cnt;
      for (let a = 0; a < cnt; a++) seen[AF[next + a]] = 0;
      if (cnt === 0) { cacheSet(key, null); return null; }
    }
    Bset.fill(0, 0, (n + 1) * S);
    const nBase = n * S;
    let anyAccept = 0;
    for (let a = 0; a < AFcnt[n]; a++) {
      const s = AF[nBase + a];
      if (L.accept[s]) { Bset[nBase + s] = 1; anyAccept = 1; }
    }
    if (!anyAccept) { cacheSet(key, null); return null; }
    const forced = new Int8Array(n);
    for (let i = n - 1; i >= 0; i--) {
      const c = lineCells[i];
      const base = i * S, next = (i + 1) * S;
      for (let a = 0; a < AFcnt[i]; a++) {
        const s = AF[base + a];
        if (c !== EMPTY) { const t = L.tF[s]; if (t >= 0 && Bset[next + t]) { Bset[base + s] = 1; continue; } }
        if (c !== FILLED) { const t = L.tE[s]; if (t >= 0 && Bset[next + t]) Bset[base + s] = 1; }
      }
    }
    for (let i = 0; i < n; i++) {
      if (lineCells[i] !== UNKNOWN) { forced[i] = lineCells[i]; continue; }
      const base = i * S, next = (i + 1) * S;
      let canF = 0, canE = 0;
      for (let a = 0; a < AFcnt[i]; a++) {
        const s = AF[base + a];
        if (!Bset[base + s]) continue;
        const tf = L.tF[s]; if (tf >= 0 && Bset[next + tf]) canF = 1;
        const te = L.tE[s]; if (te >= 0 && Bset[next + te]) canE = 1;
        if (canF && canE) break;
      }
      if (!canF && !canE) { cacheSet(key, null); return null; }
      forced[i] = canF && canE ? UNKNOWN : canF ? FILLED : EMPTY;
    }
    cacheSet(key, forced);
    return forced;
  }
  function cacheSet(key, val) {
    if (cache.size >= CACHE_MAX) { cache.clear(); countCache.clear(); }
    cache.set(key, val);
  }
  function lineKey(lineId, n) {
    let key = lineId + '|';
    for (let i = 0; i < n; i++) key += lineCells[i];
    return key;
  }

  // Counting DP for one line of `g`: {count, filled} or null. `count` is
  // the (capped) number of completions; filled[i] how many of them fill
  // cell i. Used only for branch heuristics, a few lines per node.
  function solveLineCount(L, isRow, idx, g) {
    const n = isRow ? W : H;
    const S = L.nStates;
    for (let i = 0; i < n; i++) lineCells[i] = isRow ? g[idx * W + i] : g[i * W + idx];
    const lineId = isRow ? idx : H + idx;
    const key = lineKey(lineId, n);
    const hit = countCache.get(key);
    if (hit !== undefined) { work += 2; return hit; }
    work += 25;
    FC.fill(0, 0, (n + 1) * S);
    FC[0] = 1;
    for (let i = 0; i < n; i++) {
      const c = lineCells[i];
      const base = i * S, next = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        const f = FC[base + s];
        if (f === 0) continue;
        if (c !== EMPTY) { const t = L.tF[s]; if (t >= 0) { const v = FC[next + t] + f; FC[next + t] = v > CAP ? CAP : v; } }
        if (c !== FILLED) { const t = L.tE[s]; if (t >= 0) { const v = FC[next + t] + f; FC[next + t] = v > CAP ? CAP : v; } }
      }
    }
    let total = 0;
    const nBase = n * S;
    for (let s = 0; s < S; s++) if (L.accept[s]) total += FC[nBase + s];
    if (total === 0) { countCache.set(key, null); return null; }
    BC.fill(0, 0, (n + 1) * S);
    for (let s = 0; s < S; s++) if (L.accept[s]) BC[nBase + s] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const c = lineCells[i];
      const base = i * S, next = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        let v = 0;
        if (c !== EMPTY) { const t = L.tF[s]; if (t >= 0) v += BC[next + t]; }
        if (c !== FILLED) { const t = L.tE[s]; if (t >= 0) v += BC[next + t]; }
        BC[base + s] = v > CAP ? CAP : v;
      }
    }
    const filled = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      if (lineCells[i] !== UNKNOWN) { filled[i] = lineCells[i] === FILLED ? total : 0; continue; }
      const base = i * S, next = (i + 1) * S;
      let f = 0;
      for (let s = 0; s < S; s++) {
        const fw = FC[base + s];
        if (fw === 0) continue;
        const t = L.tF[s];
        if (t >= 0) f += fw * BC[next + t];
      }
      filled[i] = f > CAP ? CAP : f;
    }
    const out = { count: total > CAP ? CAP : total, filled };
    if (countCache.size >= CACHE_MAX) { cache.clear(); countCache.clear(); }
    countCache.set(key, out);
    return out;
  }

  // Incremental propagation of grid `g` from seed lines. `g` must be at
  // a fixpoint outside the seeded lines' consequences. Returns false on
  // contradiction. Records cells changed into `lastChanged`.
  const inQueue = new Uint8Array(nLines);
  const queue = new Int32Array(nLines + N + 1);
  function propagate(g, seeds) {
    inQueue.fill(0);
    let qh = 0, qt = 0;
    for (const id of seeds) if (!inQueue[id]) { queue[qt++] = id; inQueue[id] = 1; }
    lastChanged = [];
    while (qh < qt) {
      const id = queue[qh++];
      inQueue[id] = 0;
      const isRow = id < H;
      const idx = isRow ? id : id - H;
      const forced = solveLineBool(isRow ? rowLines[idx] : colLines[idx], isRow, idx, g);
      if (forced === null) return false;
      const n = isRow ? W : H;
      for (let i = 0; i < n; i++) {
        if (forced[i] === UNKNOWN) continue;
        const pos = isRow ? idx * W + i : i * W + idx;
        if (g[pos] === UNKNOWN) {
          g[pos] = forced[i];
          lastChanged.push(pos);
          const cross = isRow ? H + i : i;
          if (!inQueue[cross]) { queue[qt++] = cross; inQueue[cross] = 1; }
        } else if (g[pos] !== forced[i]) return false;
      }
    }
    return true;
  }

  const allLines = [];
  for (let i = 0; i < nLines; i++) allLines.push(i);
  const cellSeeds = (cell) => [(cell / W) | 0, H + (cell % W)];

  function countKnown(g) {
    let k = 0;
    for (let i = 0; i < N; i++) if (g[i] !== UNKNOWN) k++;
    return k;
  }
  function countUnknown(g) { return N - countKnown(g); }

  // Known-neighbour count for an unknown cell (outside the grid counts
  // as known, following pbnsolve's candidate rule).
  function knownNeighbours(g, cell) {
    const x = cell % W, y = (cell / W) | 0;
    let k = 0;
    if (y === 0 || g[cell - W] !== UNKNOWN) k++;
    if (y === H - 1 || g[cell + W] !== UNKNOWN) k++;
    if (x === 0 || g[cell - 1] !== UNKNOWN) k++;
    if (x === W - 1 || g[cell + 1] !== UNKNOWN) k++;
    return k;
  }

  // Candidate cells for probing (pbnsolve section 3.4): unknown cells
  // with >= 2 known neighbours, unknown neighbours of cells changed by
  // the last propagation, and unknown cells of the most constrained
  // line. Deterministic order: more known neighbours first, then index.
  function pickCandidates(g, cap) {
    const cand = new Set();
    for (let i = 0; i < N; i++) {
      if (g[i] === UNKNOWN && knownNeighbours(g, i) >= 2) cand.add(i);
    }
    for (const c of lastChanged) {
      const x = c % W, y = (c / W) | 0;
      if (y > 0 && g[c - W] === UNKNOWN) cand.add(c - W);
      if (y < H - 1 && g[c + W] === UNKNOWN) cand.add(c + W);
      if (x > 0 && g[c - 1] === UNKNOWN) cand.add(c - 1);
      if (x < W - 1 && g[c + 1] === UNKNOWN) cand.add(c + 1);
    }
    // Most constrained line (fewest completions) contributes its cells.
    let bestLine = -1, bestCount = Infinity;
    for (let id = 0; id < nLines; id++) {
      const isRow = id < H;
      const idx = isRow ? id : id - H;
      const r = solveLineCount(isRow ? rowLines[idx] : colLines[idx], isRow, idx, g);
      if (r === null) continue;
      const n = isRow ? W : H;
      let u = 0;
      for (let i = 0; i < n; i++) if ((isRow ? g[idx * W + i] : g[i * W + idx]) === UNKNOWN) u++;
      if (u === 0) continue;
      if (r.count < bestCount) { bestCount = r.count; bestLine = id; }
    }
    if (bestLine >= 0) {
      const isRow = bestLine < H;
      const idx = isRow ? bestLine : bestLine - H;
      const n = isRow ? W : H;
      for (let i = 0; i < n; i++) {
        const pos = isRow ? idx * W + i : i * W + idx;
        if (g[pos] === UNKNOWN) cand.add(pos);
      }
    }
    const arr = [...cand];
    arr.sort((a, b) => (knownNeighbours(g, b) - knownNeighbours(g, a)) || (a - b));
    return arr.slice(0, cap);
  }

  // One probing round on `g` (already propagated). Outcomes:
  //  SOLVED: g now holds a full solution.
  //  UNSAT: g is contradictory.
  //  BUDGET: work budget exhausted.
  //  {progress:true}: forced cells were set (and propagated) into g.
  //  {progress:false, best}: nothing forced; `best` = the highest-rated
  //    branch {cell, first, second, copyFirst}, with the propagated
  //    grid of the first value kept so the caller need not redo it.
  function probingRound(g, candCap) {
    const candidates = pickCandidates(g, candCap);
    let best = null;
    for (const cell of candidates) {
      if (work > workBudget) return BUDGET;
      if (g[cell] !== UNKNOWN) continue;
      const seeds = cellSeeds(cell);
      const res = [null, null, null]; // indexed by value
      for (const v of [FILLED, EMPTY]) {
        const copy = Int8Array.from(g);
        copy[cell] = v;
        if (propagate(copy, seeds)) res[v] = { grid: copy, det: countKnown(copy) };
        if (work > workBudget) return BUDGET;
      }
      if (res[FILLED] === null && res[EMPTY] === null) return UNSAT;
      if (res[FILLED] === null || res[EMPTY] === null) {
        const good = res[FILLED] !== null ? res[FILLED] : res[EMPTY];
        g.set(good.grid);
        if (good.det === N) return SOLVED;
        return { progress: true };
      }
      if (res[FILLED].det === N) { g.set(res[FILLED].grid); return SOLVED; }
      if (res[EMPTY].det === N) { g.set(res[EMPTY].grid); return SOLVED; }
      // Merging (two-way logic): a cell set to the same value by both
      // branches is forced. Apply all such cells, then propagate.
      let merged = false;
      const aff = new Set();
      for (let i = 0; i < N; i++) {
        if (g[i] === UNKNOWN && res[FILLED].grid[i] !== UNKNOWN && res[FILLED].grid[i] === res[EMPTY].grid[i]) {
          g[i] = res[FILLED].grid[i];
          aff.add((i / W) | 0); aff.add(H + (i % W));
          merged = true;
        }
      }
      if (merged) {
        if (!propagate(g, [...aff])) return UNSAT;
        if (countUnknown(g) === 0) return SOLVED;
        return { progress: true };
      }
      // Rating: maximise the worse branch's determined count (the guess
      // that gets us furthest even when wrong), pbnsolve-style.
      const detMin = Math.min(res[FILLED].det, res[EMPTY].det);
      const detSum = res[FILLED].det + res[EMPTY].det;
      const first = res[FILLED].det >= res[EMPTY].det ? FILLED : EMPTY;
      if (best === null || detMin > best.detMin || (detMin === best.detMin && detSum > best.detSum)) {
        best = {
          cell, detMin, detSum, first, second: first === FILLED ? EMPTY : FILLED,
          copyFirst: first === FILLED ? res[FILLED].grid : res[EMPTY].grid,
        };
      }
    }
    return { progress: false, best };
  }

  // Fallback branch choice when probing produced no rating: the unknown
  // cell of the most constrained line whose filled marginal is closest
  // to half of the line's completions; majority value first.
  function heuristicBranch(g) {
    let bestLine = -1, bestCount = Infinity, bestRes = null;
    for (let id = 0; id < nLines; id++) {
      const isRow = id < H;
      const idx = isRow ? id : id - H;
      const r = solveLineCount(isRow ? rowLines[idx] : colLines[idx], isRow, idx, g);
      if (r === null) return null;
      const n = isRow ? W : H;
      let u = 0;
      for (let i = 0; i < n; i++) if ((isRow ? g[idx * W + i] : g[i * W + idx]) === UNKNOWN) u++;
      if (u > 0 && r.count < bestCount) { bestCount = r.count; bestLine = id; bestRes = r; }
    }
    if (bestLine < 0) return null;
    const isRow = bestLine < H;
    const idx = isRow ? bestLine : bestLine - H;
    const n = isRow ? W : H;
    let bestPos = -1, bestDist = Infinity, bestFirst = FILLED;
    for (let i = 0; i < n; i++) {
      const pos = isRow ? idx * W + i : i * W + idx;
      if (g[pos] !== UNKNOWN) continue;
      const dist = Math.abs(bestRes.filled[i] * 2 - bestRes.count);
      if (dist < bestDist) {
        bestDist = dist; bestPos = pos;
        bestFirst = bestRes.filled[i] * 2 >= bestRes.count ? FILLED : EMPTY;
      }
    }
    if (bestPos < 0) return null;
    return { cell: bestPos, first: bestFirst, second: bestFirst === FILLED ? EMPTY : FILLED, copyFirst: null };
  }

  function dfs(g, seeds, depth) {
    if (!propagate(g, seeds)) return UNSAT;
    if (countUnknown(g) === 0) return SOLVED;
    if (work > workBudget) return BUDGET;
    let branch = null;
    const r = probingRound(g, depth === 0 ? 400 : 48);
    if (r === SOLVED || r === UNSAT || r === BUDGET) return r;
    if (r.progress) return dfs(g, [], depth); // forced cells already propagated
    branch = r.best;
    if (branch === null) {
      branch = heuristicBranch(g);
      if (branch === null) return UNSAT;
    }
    const saved = Int8Array.from(g);
    // First value: reuse the probe's propagated grid when available.
    if (branch.copyFirst !== null && branch.copyFirst !== undefined) {
      g.set(branch.copyFirst);
      const rr = dfs(g, [], depth + 1);
      if (rr !== UNSAT) return rr;
    } else {
      g[branch.cell] = branch.first;
      const rr = dfs(g, cellSeeds(branch.cell), depth + 1);
      if (rr !== UNSAT) return rr;
    }
    if (work > workBudget) return BUDGET;
    g.set(saved);
    g[branch.cell] = branch.second;
    const r2 = dfs(g, cellSeeds(branch.cell), depth + 1);
    if (r2 === UNSAT) g.set(saved);
    return r2;
  }

  // ---------- belief propagation with decimation (large puzzles) ----
  // msgR[i] / msgC[i]: P(filled) of the message from cell i's row /
  // column factor to the cell. fixedB mirrors grid's known cells.
  const msgR = new Float64Array(N).fill(0.5);
  const msgC = new Float64Array(N).fill(0.5);
  const fixedB = new Int8Array(N);
  const FW = new Float64Array((maxLen + 1) * maxStates);
  const BW = new Float64Array((maxLen + 1) * maxStates);
  const wF = new Float64Array(maxLen);
  const outLine = new Float64Array(maxLen);

  // Weighted DP over one line: incoming weight of a cell value is the
  // message from the crossing factor (a delta for fixed cells). Writes
  // the factor's message P(filled) per position into outLine.
  function lineMessages(L, isRow, idx) {
    work += 8;
    const n = isRow ? W : H;
    const S = L.nStates;
    for (let i = 0; i < n; i++) {
      const pos = isRow ? idx * W + i : i * W + idx;
      if (fixedB[pos] === FILLED) wF[i] = 1;
      else if (fixedB[pos] === EMPTY) wF[i] = 0;
      else wF[i] = isRow ? msgC[pos] : msgR[pos];
    }
    FW.fill(0, 0, (n + 1) * S);
    FW[0] = 1;
    for (let i = 0; i < n; i++) {
      const base = i * S, next = (i + 1) * S;
      const wf = wF[i], we = 1 - wf;
      let sum = 0;
      for (let s = 0; s < S; s++) {
        const f = FW[base + s];
        if (f === 0) continue;
        if (wf > 0) { const t = L.tF[s]; if (t >= 0) FW[next + t] += f * wf; }
        if (we > 0) { const t = L.tE[s]; if (t >= 0) FW[next + t] += f * we; }
      }
      for (let s = 0; s < S; s++) sum += FW[next + s];
      if (sum > 0) { const inv = 1 / sum; for (let s = 0; s < S; s++) FW[next + s] *= inv; }
    }
    BW.fill(0, 0, (n + 1) * S);
    const nBase = n * S;
    for (let s = 0; s < S; s++) if (L.accept[s]) BW[nBase + s] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const base = i * S, next = (i + 1) * S;
      const wf = wF[i], we = 1 - wf;
      let sum = 0;
      for (let s = 0; s < S; s++) {
        let v = 0;
        if (wf > 0) { const t = L.tF[s]; if (t >= 0) v += wf * BW[next + t]; }
        if (we > 0) { const t = L.tE[s]; if (t >= 0) v += we * BW[next + t]; }
        BW[base + s] = v;
        sum += v;
      }
      if (sum > 0) { const inv = 1 / sum; for (let s = 0; s < S; s++) BW[base + s] *= inv; }
    }
    for (let i = 0; i < n; i++) {
      const base = i * S, next = (i + 1) * S;
      let mf = 0, me = 0;
      for (let s = 0; s < S; s++) {
        const f = FW[base + s];
        if (f === 0) continue;
        const tf = L.tF[s]; if (tf >= 0) mf += f * BW[next + tf];
        const te = L.tE[s]; if (te >= 0) me += f * BW[next + te];
      }
      const tot = mf + me;
      outLine[i] = tot > 0 ? mf / tot : 0.5;
    }
  }

  // One damped sweep over all factors; returns the largest message
  // change. Damping 0.5 in probability space (geometric mean).
  function bpSweep() {
    let maxDelta = 0;
    for (let y = 0; y < H; y++) {
      lineMessages(rowLines[y], true, y);
      for (let x = 0; x < W; x++) {
        const pos = y * W + x;
        if (fixedB[pos]) continue;
        const old = msgR[pos];
        const a = Math.sqrt(old * outLine[x]), b = Math.sqrt((1 - old) * (1 - outLine[x]));
        const nv = a + b > 0 ? a / (a + b) : 0.5;
        msgR[pos] = nv;
        const d = Math.abs(nv - old); if (d > maxDelta) maxDelta = d;
      }
      if (work > workBudget) return maxDelta;
    }
    for (let x = 0; x < W; x++) {
      lineMessages(colLines[x], false, x);
      for (let y = 0; y < H; y++) {
        const pos = y * W + x;
        if (fixedB[pos]) continue;
        const old = msgC[pos];
        const a = Math.sqrt(old * outLine[y]), b = Math.sqrt((1 - old) * (1 - outLine[y]));
        const nv = a + b > 0 ? a / (a + b) : 0.5;
        msgC[pos] = nv;
        const d = Math.abs(nv - old); if (d > maxDelta) maxDelta = d;
      }
      if (work > workBudget) return maxDelta;
    }
    return maxDelta;
  }
  function belief(i) {
    const a = msgR[i], b = msgC[i];
    const pf = a * b, pe = (1 - a) * (1 - b);
    return pf + pe > 0 ? pf / (pf + pe) : 0.5;
  }
  function syncFixed() {
    for (let i = 0; i < N; i++) fixedB[i] = grid[i];
  }

  // BP + decimation phase. Mutates grid (and the message arrays).
  // Returns SOLVED, or 0 to hand over to exact search with the grid in
  // its most-determined consistent state reached.
  function bpPhase(batchFrac, stopFrac, sweepCap) {
    syncFixed();
    const stopFree = Math.max(100, Math.floor(N * stopFrac));
    let rounds = 0;
    while (countUnknown(grid) > stopFree && rounds < 90) {
      rounds++;
      for (let s = 0; s < sweepCap; s++) {
        const delta = bpSweep();
        if (delta < 2e-3 || work > workBudget) break;
      }
      if (work > workBudget) return 0;
      if (countUnknown(grid) === 0) return SOLVED;
      // Rank free cells by belief bias (ties: lower index first).
      const cand = [];
      for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) cand.push(i);
      cand.sort((a, b) => (Math.abs(belief(b) - 0.5) - Math.abs(belief(a) - 0.5)) || (a - b));
      const k = Math.max(1, Math.min(120, Math.round(cand.length * batchFrac)));
      const batch = cand.slice(0, k);
      const snapG = Int8Array.from(grid);
      const snapR = Float64Array.from(msgR);
      const snapC = Float64Array.from(msgC);
      const seeds = new Set();
      for (const i of batch) {
        grid[i] = belief(i) >= 0.5 ? FILLED : EMPTY;
        seeds.add((i / W) | 0); seeds.add(H + (i % W));
      }
      syncFixed();
      if (propagate(grid, [...seeds])) {
        syncFixed();
        continue;
      }
      // Batch contradicted: restore, flip only its least confident
      // cell (a sound retry only if the rest of the batch was right,
      // but as a heuristic it rescues most bad batches).
      grid.set(snapG); msgR.set(snapR); msgC.set(snapC);
      syncFixed();
      const weak = batch[batch.length - 1];
      grid[weak] = belief(weak) >= 0.5 ? EMPTY : FILLED;
      fixedB[weak] = grid[weak];
      if (propagate(grid, cellSeeds(weak))) {
        syncFixed();
        continue;
      }
      // Even the flip failed: keep the pre-batch state and let exact
      // search take over from there.
      grid.set(snapG); msgR.set(snapR); msgC.set(snapC);
      syncFixed();
      return 0;
    }
    return countUnknown(grid) === 0 ? SOLVED : 0;
  }

  // ---------- main flow ----------
  if (!propagate(grid, allLines)) return { grid, solved: false, work };
  if (countUnknown(grid) === 0) return { grid, solved: true, work };
  if (N > 2000) {
    // BP attempts: a decimation batch can fix a wrong cell that mere
    // propagation never contradicts, leaving a consistent but
    // unsatisfiable state, which the exact search then proves UNSAT.
    // Retry with different deterministic batch parameters (smaller
    // batches guess less per round; an earlier stop commits less).
    const baseGrid = Int8Array.from(grid);
    const attempts = [
      { f: 0.04, stop: 0.04, sw: 12 },
      { f: 0.015, stop: 0.04, sw: 16 },
      { f: 0.04, stop: 0.12, sw: 12 },
    ];
    for (const at of attempts) {
      grid.set(baseGrid);
      msgR.fill(0.5); msgC.fill(0.5);
      syncFixed();
      if (bpPhase(at.f, at.stop, at.sw) === SOLVED) return { grid, solved: true, work };
      if (work > workBudget) return { grid, solved: false, work };
      const rr = dfs(grid, allLines, 0);
      if (rr === SOLVED) return { grid, solved: true, work };
      if (rr === BUDGET || work > workBudget) return { grid, solved: false, work };
      // rr === UNSAT: this attempt's decimation guessed wrong somewhere;
      // fall through to the next attempt from the base state.
    }
    return { grid, solved: false, work };
  }
  const r = dfs(grid, allLines, 0);
  return { grid, solved: r === SOLVED, work };
}

// ---------- driver ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// One work allowance shared by the whole set, spent in a fixed order,
// with a per-puzzle cap as well, so no early puzzle can starve the
// later ones. Work is counted in weighted line solves (cache miss 10,
// hit 1); the caps are sized from measured cost so the whole set stays
// well inside the 60-second wall even if some puzzles spend fully.
let globalWorkLeft = 3600000;
const ids = readdirSync(I).sort();
for (let k = 0; k < ids.length; k++) {
  const id = ids[k];
  const P = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const cells = P.W * P.H;
  const reserve = 200000 * (ids.length - k - 1);
  const budget = Math.max(0, Math.min(globalWorkLeft - reserve, Math.max(120000, Math.min(1150000, cells * 300))));
  const { grid, work } = solvePuzzle(P, budget);
  globalWorkLeft -= work;
  const rows = [];
  for (let y = 0; y < P.H; y++) {
    let s = '';
    for (let x = 0; x < P.W; x++) s += grid[y * P.W + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
