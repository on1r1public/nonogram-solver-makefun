# Nonogram solver v3

A single-file solver (`main.ts`, plain JavaScript in a `.ts` file, Node
builtins only) for make.fun's nonogram bounty. It reads every
`/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`).

Techniques (learned from the published solver literature — Jan Wolter's
pbnsolve and the LalaFrogKK line of work — and reimplemented here):

- Exact line solving by a forward/backward DP over a clue automaton
  (states are block index + run length), walking only reachable states.
  A cell is forced when every completion of its line agrees on it.
- Line-solution caching (after the BGU solver, as used by pbnsolve):
  forced line results are memoised by (line, cell states); search
  re-solves the same line states constantly, so most calls are hits.
- A counting variant of the DP gives per-line completion counts and
  per-cell filled marginals, used to pick branch cells and order values.
- Probing at every search node (pbnsolve / LalaFrogKK fully probing):
  candidate cells are tentatively set both ways and propagated.
  Contradictions force the other value, both-ways agreement is merged
  in for free, and probe ratings choose the branch cell.
- For large puzzles — planted random grids where line constraints are
  individually weak and exact search thrashes — belief propagation with
  decimation: rows/columns are factors of a factor graph, factor
  messages come from a weighted version of the same DP, and iterating
  them makes row and column opinions consistent. The most biased cells
  are fixed in batches, exact propagation harvests the consequences, a
  contradicted batch is retried with its least confident cell flipped,
  and the exact search finishes (or refutes) the residual grid. If a
  decimation attempt is refuted, the phase restarts with different
  deterministic batch parameters.
- Depth-first search underneath everything, with snapshots per level.

Budgets are counted in weighted work units (line solves) — never in
time, with no randomness anywhere — shared across the whole set with a
per-puzzle cap and a reserve per remaining puzzle, so the run is fully
deterministic (two runs write byte-identical outputs) and always
answers every instance in valid format, solved or not.
