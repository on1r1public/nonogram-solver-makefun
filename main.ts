// Nonogram solver: exact line solving by forward/backward DP over a clue
// automaton (active-state lists, so only reachable states are touched),
// incremental propagation (only lines touched by a change are re-solved),
// and deterministic depth-first search branching on the most constrained
// line. All budgets are counted in search nodes, never in time, and no
// randomness or clock is read anywhere, so two runs write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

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
// State (j, r): j = next/current block index, r = cells of block j already
// placed (r = 0 means "in the gap before block j"). Encoded j * (maxB + 1) + r.
function buildLine(blocks) {
  const m = blocks.length;
  let maxB = 0;
  for (const b of blocks) if (b > maxB) maxB = b;
  const stride = maxB + 1;
  const nStates = (m + 1) * stride;
  const tF = new Int32Array(nStates).fill(-1); // state after placing a filled cell
  const tE = new Int32Array(nStates).fill(-1); // state after placing an empty cell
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
function solvePuzzle(P, nodeBudget) {
  const { W, H } = P;
  const N = W * H;
  const grid = new Int8Array(N); // row-major: 0 unknown / 1 filled / 2 empty
  const rowLines = P.rowClues.map(buildLine);
  const colLines = P.colClues.map(buildLine);
  let maxStates = 1;
  const maxLen = Math.max(W, H);
  for (const L of rowLines.concat(colLines)) if (L.nStates > maxStates) maxStates = L.nStates;
  // Active-state DP scratch: AF holds, per position, the reachable states.
  const AF = new Int32Array((maxLen + 1) * maxStates);
  const AFcnt = new Int32Array(maxLen + 1);
  const Bset = new Uint8Array((maxLen + 1) * maxStates); // backward-reachable membership
  const seen = new Uint8Array(maxStates);
  const lineCells = new Int8Array(maxLen);
  const forced = new Int8Array(maxLen);
  let nodes = 0;

  // Solve one line of grid `g` exactly. On success `forced` holds the line's
  // cells with every forced value set; returns false on contradiction.
  function solveLine(L, isRow, idx, g) {
    const n = isRow ? W : H;
    let unknowns = 0;
    for (let i = 0; i < n; i++) {
      const v = isRow ? g[idx * W + i] : g[i * W + idx];
      lineCells[i] = v;
      if (v === UNKNOWN) unknowns++;
    }
    if (unknowns === 0) {
      // Fast path: a finished line only needs its runs checked.
      let bi = 0, run = 0;
      for (let i = 0; i < n; i++) {
        if (lineCells[i] === FILLED) run++;
        else if (run > 0) { if (L.blocks[bi++] !== run) return false; run = 0; }
      }
      if (run > 0) { if (L.blocks[bi++] !== run) return false; }
      if (bi !== L.m) return false;
      for (let i = 0; i < n; i++) forced[i] = lineCells[i];
      return true;
    }
    const S = L.nStates;
    // Forward pass over active states only.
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
      if (cnt === 0) return false;
    }
    // Backward pass: mark states that can still reach an accept state.
    Bset.fill(0, 0, (n + 1) * S);
    const nBase = n * S;
    let anyAccept = 0;
    for (let a = 0; a < AFcnt[n]; a++) {
      const s = AF[nBase + a];
      if (L.accept[s]) { Bset[nBase + s] = 1; anyAccept = 1; }
    }
    if (!anyAccept) return false;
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
      if (!canF && !canE) return false;
      forced[i] = canF && canE ? UNKNOWN : canF ? FILLED : EMPTY;
    }
    return true;
  }

  // Incremental propagation of grid `g` from a seed set of dirty lines
  // (ids 0..H-1 rows, H..H+W-1 columns). `g` must already be at a fixpoint
  // outside the seeded lines and their consequences.
  const inQueue = new Uint8Array(H + W);
  const queue = new Int32Array(H + W + N + 1); // enqueues <= seeds + cells changed
  function propagate(g, seeds) {
    inQueue.fill(0); // a contradiction exit can leave stale flags behind
    let qh = 0, qt = 0;
    for (const id of seeds) if (!inQueue[id]) { queue[qt++] = id; inQueue[id] = 1; }
    while (qh < qt) {
      const id = queue[qh++];
      inQueue[id] = 0;
      const isRow = id < H;
      const idx = isRow ? id : id - H;
      if (!solveLine(isRow ? rowLines[idx] : colLines[idx], isRow, idx, g)) return false;
      const n = isRow ? W : H;
      for (let i = 0; i < n; i++) {
        if (forced[i] === UNKNOWN) continue;
        const pos = isRow ? idx * W + i : i * W + idx;
        if (g[pos] === UNKNOWN) {
          g[pos] = forced[i];
          const cross = isRow ? H + i : i;
          if (!inQueue[cross]) { queue[qt++] = cross; inQueue[cross] = 1; }
        } else if (g[pos] !== forced[i]) return false;
      }
    }
    return true;
  }

  // First unknown cell of the line (row or column) with the fewest unknowns.
  function branchCell() {
    let best = -1, bestUnknowns = Infinity;
    for (let y = 0; y < H; y++) {
      let u = 0, first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) { u++; if (first < 0) first = y * W + x; }
      }
      if (u > 0 && u < bestUnknowns) { bestUnknowns = u; best = first; if (u === 1) return best; }
    }
    for (let x = 0; x < W; x++) {
      let u = 0, first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) { u++; if (first < 0) first = y * W + x; }
      }
      if (u > 0 && u < bestUnknowns) { bestUnknowns = u; best = first; if (u === 1) return best; }
    }
    return best;
  }

  const cellSeeds = (cell) => [(cell / W) | 0, H + (cell % W)];
  const allLines = [];
  for (let i = 0; i < H + W; i++) allLines.push(i);
  function dfs(seeds) {
    if (!propagate(grid, seeds)) return false;
    const cell = branchCell();
    if (cell < 0) return true; // no unknowns left: solved
    if (nodes >= nodeBudget) return false;
    const saved = new Int8Array(grid); // per-level snapshot
    const seeds2 = cellSeeds(cell);
    for (const v of [FILLED, EMPTY]) {
      nodes++;
      grid.set(saved);
      grid[cell] = v;
      if (dfs(seeds2)) return true;
      if (nodes >= nodeBudget) { grid.set(saved); return false; }
    }
    grid.set(saved);
    return false;
  }
  const solved = dfs(allLines);
  return { grid, solved, nodes };
}

// ---------- driver ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// One node allowance shared by the whole set, spent in a fixed order, with a
// per-puzzle cap as well, so no early puzzle can starve the later ones. The
// caps are sized from measured node cost so the whole set stays well inside
// the 60-second wall even if some puzzles spend their full cap.
let globalNodesLeft = 16000;
const ids = readdirSync(I).sort();
for (let k = 0; k < ids.length; k++) {
  const id = ids[k];
  const P = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const cells = P.W * P.H;
  // Waterfall: cap this puzzle, but always keep a reserve for the rest.
  const reserve = 900 * (ids.length - k - 1);
  const budget = Math.max(0, Math.min(globalNodesLeft - reserve, Math.max(3000, Math.min(6000, cells * 3))));
  const { grid, nodes } = solvePuzzle(P, budget);
  globalNodesLeft -= nodes;
  const rows = [];
  for (let y = 0; y < P.H; y++) {
    let s = '';
    for (let x = 0; x < P.W; x++) s += grid[y * P.W + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
