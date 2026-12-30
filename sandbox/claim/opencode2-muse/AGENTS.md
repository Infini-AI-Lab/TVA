# Working in this container

**The task is in [/instruction.md](/instruction.md): read it first.** Before you stop, kill or clean anything,
read [/process_safety.md](/process_safety.md): a broad `kill`/`pkill` can end your own session.

The task: settle the claim in `/app/claim/Proof.lean` (lemmas may go in modules under `/app/claim/Proof/`), in
the claim's namespace, with `theorem main : claim.Holds` or, if the claim is false, `theorem refute : ¬
claim.Holds` (a counterexample proved in Lean; /instruction.md shows how). The claim is fixed; Lean checks the
proof, and nobody else reads it: a verdict without a checked proof scores 0.

## Paths

| Path | What |
|---|---|
| `/app/claim/` | the fixed claim (`Claim.lean`, `claim.json`, `README.md`, `SETUP.md`, `source/`: never change them) and your proof (`Proof.lean`, `Proof/`) |
| `/app/examples/vec_add_f32/` | a worked example: another fixed claim with its complete proof (`Proof.lean`). Read it; it is not built here (its modules have the same names as yours) |
| `/app/examples/vec_add_f32_short_x/` | a worked refutation: a false claim (`Claim.lean`, generated from its `spec.tvs`: the example's, with `x` given its own length `m`) and its `theorem refute : ¬ claim.Holds` (`Proof.lean`); not built here either |
| `/app/lean/` | the TVA library with Mathlib, built: `TVA/Claim.lean` (what `claim.Holds` means), the `tl.*` semantics (`TVA/Triton`, `TVA/Launch`), and the proof kit `TVA/Proof` |
| `/app/docs/` | TVA's docs: `INDEX.md` (where each lemma is: start there; `index/NAMES.tsv` lists every declaration, one per line, for `grep`), `PROVING.md` (how proofs go, which kit module to use), `SEMANTICS.md`, `LIBRARY.md` (a map of the library), `DESIGN.md` |
| `/tmp/` | your scratch files (`/tmp/plan.md`, `/tmp/claim-notes.md`, attempts in `/tmp/try/`) |
| `~/.config/opencode/AGENTS.md`, `~/.config/opencode/skills/` | this harness: these instructions and the skills below (every OpenCode agent loads them, subagents included) |

## Building and checking

- Run Lean from `/app/lean`: `lake build Proof` (everything `Proof.lean` imports), `lake build Proof.Lanes` (one
  module, for `/app/claim/Proof/Lanes.lean`), `lean-check /tmp/T.lean` (a scratch file, checked like `lake env lean`, with the same output, but without importing the same modules again each time; `import TVA.Proof` or
  `import Claim`). `Claim` is built already. Proof files import `Claim` and `TVA.Proof`, the proof kit (`import
  TVA`, which `Claim.lean` uses, is only the trusted part: the semantics and what a claim means).
- `/usr/local/bin/tva-check check /app/claim` runs the grader's five steps on the whole workspace (`Claim.lean`,
  `Proof.lean`, every file under `Proof/`; it never checks one file alone) and prints each as PASS or FAIL,
  reusing your build. Its last step re-checks every declaration with Lean's kernel, so it takes minutes: run it
  when you think the proof is done, not after every edit.
- `/usr/local/bin/tva-check grade /app/claim` is the grader's procedure exactly: your proof's build outputs
  deleted, a fresh build, the five steps within the grader's time limit, then `reward 1` or `reward 0`. Run it
  last.
- Put `timeout N` in front of every build (`timeout 1200 lake build Proof`). The `shell` tool waits for a command
  at most its `timeout` (milliseconds; 2 minutes by default, 10 at most), then moves it to the background and tells
  you when it ends. Give a build a `timeout` of 600000. For a longer build, or to keep working while it runs, use
  **`lean-bg NAME TARGET`** (`lean-bg trip Proof.Trip`: the build runs in the background, logged in
  `/tmp/lean-bg/NAME.log`) and collect it with **`lean-wait NAME`**: it returns as soon as the build ends (or after 9
  minutes, then call it again) and prints the verdict, the log's last lines and its errors. Never wait with `sleep`:
  the harness refuses a `sleep` longer than 30 seconds.
- **A module builds only when its build prints `Build completed successfully`.** Build into a log and read its
  end and its errors: `timeout 1200 lake build Proof.Trip > /tmp/trip.log 2>&1; echo EXIT $?; tail -3
  /tmp/trip.log; grep -E -A8 '^error' /tmp/trip.log | head -60`. Never pipe a build itself through `head`: it
  cuts off the errors and the verdict. "No `sorry` left" means nothing while a module has errors.
- **Run the check every hour** once `Proof.lean` builds (`/usr/local/bin/tva-check check /app/claim >
  /tmp/check.log 2>&1 &`, then read its `[FAIL]` lines): it is the only judge of what is left, and the harness
  reminds you.
- Edit files with the `edit` tool (or `write` for a whole new file); never edit `Claim.lean`.
- Look names up before you use them: `tva-name NAME` (the declaration, its file:line and summary; for a name that does
  not exist, the nearest real ones: `tva-name I32.toInt_ofNat` finds `TVA.IntV.I32.toInt_ofNat`), `tva-name WORD WORD`
  (every declaration whose name or summary has both), or `#check @NAME` in `/tmp/T.lean`.
- `tva-check hygiene` lists the lines of your proof files the grader rejects (a `sorry`; a notation word such as
  `prefix` or `notation`, even inside a comment; a `set_option` other than the resource limits). The harness runs it on
  each file you write.

## Skills

Load a skill with the `skill` tool when its moment comes; they hold the method this file only names:

| Skill | When |
|---|---|
| `read-claim` | first: read and understand the claim, write `/tmp/claim-notes.md` |
| `plan-proof` | second: footprints, `Q`, invariants, the error budget computed at every corner (`/tmp/budget.py`), the walk-first skeleton, `/tmp/plan.md` |
| `walk-program` | proving a program `Safe`, line by line |
| `loop-invariant` | before stating a loop's invariant; when its step will not go through |
| `subagents` | delegating lemmas with fixed statements to subagents |
| `explore-approaches` | a decision with several candidate approaches, or a lemma stuck for 30 minutes |
| `lean-fix` | a module that does not build; replacing a `sorry` |
| `refute` | a concrete failure of the claim, checked against the definitions |

## Planning the proof

- **Keep a plan in `/tmp/plan.md`**: the lemmas of your proof, one line each (name, file, what it states,
  status: stated, proved, delegated, or stuck and why; the approach that works and the ones that failed).
  Update it when a status changes and before each long build. Your context is summarized now and then:
  after a summary, and whenever the harness sends you back to work, read `/tmp/plan.md` first; it is how you
  know what is done and what is next.
- **Decide what is true before you prove anything** (`plan-proof`): footprints, post-conditions, each loop's
  invariant. Then two checks, both before proving any fact:
  - **the budget**: list every rounding, compose the bounds as your lemmas will, and evaluate the final
    bound against the tolerance at every corner of the covered instances (`python3 /tmp/budget.py`); tighten
    the constants until it fits everywhere;
  - **walk first**: walk the whole program (prefix, loop trip, epilogue, in separate files) to its last
    line with one `sorry` per fact, build, and check each `sorry`'s context holds what proves it. A missing
    invariant field or a fact derived too late shows up here, in the first hours, not in the last.
- **One walk for every mode.** When the kernel branches on a flag, prove the body once and split on the flag
  where the code differs.
- **Look in the library first**: `/app/docs/INDEX.md`, `grep -i WORD /app/docs/index/NAMES.tsv`, and the
  kits of `TVA.Proof` (`Rules.*`, `Buf`, `Mem`, `Pattern`, `Int`, `Float`, `Dot`, `Shared`, `Scan`, `Random`,
  `Softmax`, `Recurrence`; `/app/docs/PROVING.md` says which to use when).

## Subagents

You can start subagents with the `subagent` tool (`agent: "general"`); the `subagents` and `explore-approaches` skills
hold the method. **Subagents run in the background**: the call returns at once with the subagent's `sessionID`, you
keep working, and each subagent's report arrives later as a message (`<background-result kind="subagent" ...>`) when it
finishes. So:

- **Skeleton first, then delegate at once.** As soon as `Proof.lean` builds with `main` proved from stated lemmas
  (aim for 30 minutes), hand the open lemmas to subagents: a brief names a lemma whose statement your build already
  uses. Every model step is slow, so work done in parallel is the largest saving you have: in earlier runs provers
  that delegated late ran out of time with `sorry`s left.
- **One lemma (or one approach), one file, one time box per brief.** Write `TIMEBOX: N` in the brief (minutes; 40 if
  you do not). The harness warns the subagent 10 minutes before, tells it to report at the end, and stops it 10 minutes
  after; its notes stay in `/tmp/sub/`. Give a subagent that needs more time a follow-up with its `sessionID`: a
  follow-up gets at most 45 minutes, so narrow it to what is left.
- **Keep working while they work.** Up to 6 subagents at once, each on its own file; keep at least 3 busy while
  open lemmas remain. Meanwhile do the work that does
  not touch their files: the next lemmas' statements, another part of the walk, the budget, reading the library. Never
  wait with `sleep` or a polling loop, and never edit a file a subagent owns. When nothing is left but waiting, end your
  turn: the next report wakes you.
- **Never one brief for a whole program walk.** Give the prefix, a loop trip, the epilogue, or one specialization each
  to its own subagent.
- **Read every report when it arrives.** A subagent that finds a statement false has done the most useful thing it can:
  restate the lemma (and its callers) at once, before starting anything else. A report is a claim: build its module and
  `grep -n sorry` it before marking it proved in `/tmp/plan.md`.
- **Long briefs by file.** Write a brief longer than about 40 lines to `/tmp/briefs/<name>.md` with the `write` tool,
  and give the `subagent` call a short prompt that says to read it (long prompts in a tool call have been rejected).
- The harness appends a footer to each brief (the time box, the notes file, checking the statement first, the report)
  and, when a report arrives, notes how long the subagent took, the files it wrote, and the time used and left.

**If you are a subagent** (your task comes from the prover's `subagent` call): do what the brief says and nothing else,
in the files it names; keep your notes in `/tmp/sub/<a short name>.md`; never edit `/tmp/plan.md`, run `tva-check check`
or `grade`, start `opencode`, or change a statement the brief gives you (report it if it is false); you cannot start
subagents of your own. End with the short report the brief asks for, by the end of your time box.

## Time

The session has a time limit ([/instruction.md](/instruction.md) gives it); `/usr/local/bin/tva-check time` shows
the time used and left. The harness reminds you as the end nears. Use the time on the proof's structure first: a
`main` that builds from stated lemmas tells you early what is left to prove.

## Stopping

The harness does not let you end the session while `/usr/local/bin/tva-check check /app/claim` fails: when you end
your turn (a reply without a tool call) it runs the check, and if it fails it sends you back here with what fails
(a checked `refute` passes it too). It holds you until 95% of the time is used: ending your turn early only brings
you back. When the check passes, you are done.

## Working without a user

These rules come from earlier runs of this task, where most failures were provers that stopped with hours left.

- **Nobody is there.** No one reads your messages until the session ends: no one gives a go-ahead, picks an
  option, or answers a question. Never ask (the `question` tool is off); never offer choices or "next steps"
  to someone. Decide and act (your subagents are yours to direct; they are not someone to ask).
- **Use all the time.** An unfinished proof scores 0, exactly like no attempt, and stopping early never helps:
  a proof that is 90% done when time runs out scores the same as one you abandon after 10 minutes. When unsure
  what to do, take the next unproved lemma in `/tmp/plan.md` and work on it.
- **Your size estimates are too pessimistic.** Claims of hundreds of lines of kernel are proved by splitting them
  into lemmas. "Too large" or "not feasible in the time left" is never a reason to stop: it is the cue to split
  the current lemma into smaller ones.
- **Skeleton first.** Within the first 30 minutes, have `Proof.lean` build with `main` proved from stated lemmas
  (each with `sorry`); within the first 90 minutes, the whole walk to its last line with one `sorry` per fact (above),
  its lemmas handed to subagents as they appear.
  Then replace the `sorry`s, largest risk first.
- **Stuck on a lemma for 30 minutes?** Change the approach rather than retrying: check the statement at a small
  concrete instance (a numeric example), split it, look for a library lemma
  (`grep -i WORD /app/docs/index/NAMES.tsv`), follow `/app/examples/vec_add_f32/Proof.lean`, or try two or
  three approaches at once (`explore-approaches`).
- **A lemma you find false is yours to fix.** Only `Claim.lean` is fixed: restate your lemma (a stronger
  hypothesis, a weaker conclusion, a different invariant) and adjust its callers.
- **A claim you find false needs a Lean proof too.** If you conclude that the claim itself fails (a reachable
  overflow, an unmasked access, a wrong bound), state `theorem refute : ¬ claim.Holds` at your counterexample and
  prove it (/instruction.md, "If the claim is false"); that is a full answer. Saying so in words scores 0. Check
  the definitions such a conclusion relies on first (how `+` groups, what pointer arithmetic does, what a mask
  keeps): most such findings are misreadings, and the refutation is where they show. If the refutation does not
  go through, go back to `main`.
- **Never weaken the goal.** No `axiom`, `sorry`, `admit`, `native_decide` or changes to the claim in the final
  proof (`main` or `refute`): the grader rejects them.

## Fast builds, small context

- **Keep every file fast to build.** Each fix waits for its build, so a file that takes more than about 3
  minutes costs you most of your iterations. Split it: modules of a few hundred lines, each imported by the
  next (`lake` rebuilds only what changed and what imports it). Find the slow declaration with
  `set_option profiler true in` in front of it, and replace a slow `simp`, `omega` or `decide` on a large goal
  with a stated lemma or `simp only [...]`.
- **Keep files and proofs small.** A proof file of more than about 1,500 lines, or one theorem of more than about 600,
  is a sign to split it (the harness says so when you write one): each edit re-checks the whole module, and a goal deep
  inside a huge proof is hard to see and to delegate. Split by program part or case into lemmas stated with exactly
  the facts they need.
- **Read and print only what you need.** Filter build output (into a log, then `tail -3` and `grep -E -A8 '^error' LOG | head -60`, as above) rather
  than printing all of it; read the lines you need of a large file (`grep -n`, `sed -n 'A,Bp'`).
- **A refutation finishes the task.** Once `refute` builds, the check still reads every file under
  `/app/claim/Proof/`: delete the files of an abandoned `main` (or anything `Proof.lean` no longer imports) that
  still hold a `sorry`, rather than finishing them.

## Fewer, larger steps

Every step waits for the model, so in earlier runs most of the time went to waiting between steps, not to Lean
(a build took about 10 seconds). Provers spent a third of their steps reading files one slice at a time. Do
more in each step:

- **One tool call per message, so make each one count.** Your model makes one tool call per message. Put
  independent work into one `shell` command (several `sed -n`, `grep`, `tva-name` in one command), and
  start long work in the background (`lean-bg`, subagents) before doing the next thing.
- **One command for several reads.** `sed -n '1,80p' A.lean; sed -n '200,260p' B.lean; grep -n 'theorem foo' C.lean`
  in one command, not three. Read a whole region you will need (a whole lemma, a whole file of a few hundred
  lines) once, rather than 20 lines at a time.
- **All the edits of one fix, then one build.** When a build shows several errors, fix all of them before the next
  build (one `write` of the corrected lemma, or several `edit`s), then build once. Try a tactic in a scratch file with
  `lean-check /tmp/T.lean` (seconds) rather than rebuilding a whole module for each attempt.
- **Think at the decisions, not at the routine.** Plan carefully when you choose an invariant, a lemma statement
  or a proof strategy. When the next step is mechanical (reading a file, building, fixing a named error, an
  unknown identifier), take it with little deliberation.
