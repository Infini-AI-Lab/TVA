import Proof.Main

/-!
# The proof of `chunk_delta_h_bf16`

The launch's programs each own the columns of one block of `32` value columns of one value head of
one sequence (`Proof.Defs`): they read nothing the launch writes and write disjoint cells
(`Proof.Foot`). `correct_of_safe` (`Proof.Main`) composes the programs, once each is `Safe` with the
post-condition `Q`.

1. `Proof.Seg`, `Proof.Seg2`: rules for the segments of a trip and of the prologue and epilogue (the
   stores of the state, the `w` dots, the difference and the `v_new` store, the gate, the `k` dots,
   the `h0` loads and the `ht` stores), each for an arbitrary rest of the program;
2. `Proof.Trip`, `Proof.TripVf`: a trip of the main loop (the generated loop bodies
   `gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_*_L175`, `_L175_2`, `_L175_3`, `_L175_4`: `[K, V]` or `[V, K]` layout, variable or
   fixed length; the `cu64` bodies are the same text) walked with those rules, ending in the loop
   invariant (`Proof.Inv`) after one more chunk (`Proof.Goff`: the gate's offset);
3. the numerics of a trip, one value column (`Proof.NumV`, `NumG`, `NumS` and the `Glue*`, `Lane`
   modules): the bounds on the new values, on the gated values and on one step of the state;
4. `Proof.Loop`, `Proof.Init`, `Proof.Final`, `Proof.Body`: the loop's trips (`tl.forRange`), the
   state entering it, the stores of the final state and the facts about the pointers and lanes;
5. `Proof.Compat`, `Proof.View`: the generated claim read through the proof's value readers (the
   tensors' elements of a memory), the facts of `Inst.ok` the walk uses, and where a program's reads lie;
6. `Proof.CoreVarNonvf`, `CoreVarVf`, `CoreFixNonvf`, `CoreFixVf`: the generated kernel's program from
   `program_id` through the final stores, walked from the generated text (the 48 signatures'
   `gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_*`); `Proof.Program`: one program of the launch;
7. `Proof.PostOk`, `Proof.Post`, `Proof.Main`: the finiteness conditions of the generated `Post` (from `Vals` and
   `StOk`), the programs' columns giving `Post` (every element of `h` and `v_new` lies in a sequence's chunk
   and token), and the launch.
-/
