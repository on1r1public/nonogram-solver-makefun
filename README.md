# Nonogram solver

A single-file solver (`main.ts`, plain JavaScript in a `.ts` file, Node
builtins only) for make.fun's nonogram bounty. It reads every
`/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`).

How it works:

- Each row and column is solved exactly by a forward/backward DP over a
  clue automaton (states are block index + run length), walking only
  reachable states. A cell is forced when every completion of its line
  agrees on it.
- Propagation is incremental: after a guess, only the lines it touched are
  re-solved, cascading until a fixpoint or a contradiction.
- Search is depth-first, branching on the first unknown cell of the line
  with the fewest unknowns, with per-level grid snapshots.
- Budgets are counted in search nodes — never in time — and are shared
  across the whole set with a reserve per remaining puzzle, so the run is
  fully deterministic (two runs write byte-identical outputs) and always
  answers every instance in valid format, solved or not.
