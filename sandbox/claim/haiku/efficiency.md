## Fast builds, small context

Most lost time in earlier runs went to slow builds and long waits, not to hard mathematics.

- **Keep every file fast to build.** Each fix waits for its build, so a file that takes more than about 3
  minutes costs you most of your iterations. Split it: modules of a few hundred lines, each imported by the
  next (`lake` rebuilds only what changed and what imports it). Find the slow declaration with
  `set_option profiler true in` in front of it, and replace a slow `simp`, `omega` or `decide` on a large goal
  with a stated lemma or `simp only [...]`.
- **Your context is summarized now and then.** What you need after a summary must be on disk: `/tmp/plan.md`
  names each lemma with its file, its status, the approach that works and the ones that failed. Update it
  before each long build.
- **Read and print only what you need.** Read the lines you need of a large file (`grep -n`, `sed -n 'A,Bp'`)
  rather than the whole file; filter build output (`2>&1 | grep -E -A8 'error' | head -60`) rather than printing
  all of it. Give subagents the exploration: their reading does not fill your context.
- **A refutation finishes the task.** Once `refute` builds, the check still reads every file under
  `/app/claim/Proof/`: delete the files of an abandoned `main` (or anything `Proof.lean` no longer imports) that
  still hold a `sorry`, rather than finishing them.
