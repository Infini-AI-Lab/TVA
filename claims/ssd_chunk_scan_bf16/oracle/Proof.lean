import Proof.Main

/-!
# `ssd_chunk_scan_bf16`: the proof of the claim

Program `(pid0, k, h)` of the grid owns one `64 × 64` tile of `out`: rows of the `k`-th logical chunk
(the part of a physical chunk that belongs to one request), channels of head `h`. It only reads the
inputs, so the proof is the independent-programs route (`correct_of_safe`):

1. `Proof.Vals`, `Proof.Defs`, `Proof.Geom`, `Proof.Lens`, `Proof.Bounds`, `Proof.PreFacts`,
   `Proof.Reads`: the proof's own bookkeeping over the initial memory (`Vals.lean`: the
   value-level arithmetic `yRef`, `tol`, `Vals` of the derivation, reached from the generated defs by
   `Proof.Bridge`), the program index, the logical chunks of the launch (the host's metadata:
   `pcount`, `sBeg`, `hostIdx`, `hostOff` of the generated claim), a tile's footprints and
   post-condition, the storages' extents from the generated `*_fits`, and the loads' read footprints
   (`out`'s elements are disjoint from every input's tensor: the generated `out_*_disj`);
2. `Proof.NumState`, `Proof.NumLoop`, `Proof.NumFinal`: the numeric facts behind `tol`: the scale of
   the entering state, the state term, one weight, the accumulation loop, the epilogue;
3. `Proof.PhaseB`, `Proof.PhaseBStep`, `Proof.Loop`: the loop's invariant, one trip of the generated
   `gen_<sig>_L397` and the loop itself (`loop_none`, `loop_some`);
4. `Proof.SafeProg`, written by `gen_safeprog.py` from the tactic scripts of `walk/`: one walk theorem
   per signature of the generated body, `safe_{none,some}_{16,32,64,128}`;
5. `Proof.Index`, `Proof.Footprint`, `Proof.Post`, `Proof.Bridge`, `Proof.Main`: distinct programs write
   disjoint tiles, each element of `out` is in its owner's tile, the tiles' results give the generated
   `Post` (the value functions are the initial memory's reads), the launch is valid.
-/
