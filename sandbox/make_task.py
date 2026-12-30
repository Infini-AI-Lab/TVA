#!/usr/bin/env python3
"""Write the Harbor task in which an agent proves one of TVA's fixed claims (claims/<kernel>/), or the claim of a
spec (a folder with a `spec.tvs`, spec/README.md).

  sandbox/make_task.py KERNEL|SPEC_DIR... [--out DIR] [--image IMAGE] [--oracle] [--agent-timeout S] [--model M]
               [--budget USD] [--context-window N] [--cpus N] [--memory-mb N] [--harness default|haiku]

writes, for each KERNEL, OUT/tva3-claim-KERNEL/:

  task.toml, instruction.md                      Harbor's task; its prompt points to /instruction.md
  environment/Dockerfile, environment/claim/,    the prover's image: the claim image, Claude Code, this claim
  environment/instruction.md                     in /app/claim, and the task at /instruction.md
  environment/docker-compose.yaml,               the prover's network: sealed, its one way out a relay to the
  environment/meter_relay.py                     credit meter
  tests/Dockerfile, tests/claim/, tests/test.sh  the verifier's image: the same, with its own copy of the claim
  solution/                                      with --oracle: the claim's oracle proof (claims/KERNEL/oracle/,
                                                 or a spec folder's oracle/)

With --harness haiku, the prover's harness moves to Claude Code's managed directory /etc/claude-code (loaded by
every Claude Code process in the container, whatever its working directory, subagents included): CLAUDE.md is
claim/CLAUDE.md with the Stopping section of claim/haiku/stopping.md and the rules of claim/haiku/rules.md;
managed-settings.json is claim/settings.json with high effort and a Stop hook that holds the prover until 95% of
the time is used (TVA_STOP_*, read by tva-check; Claude Code's own cap on blocked stops is off); the lean-fixer
agent is in /etc/claude-code/.claude/agents; the /app copies of all three are removed. --harness haiku-advisor adds
Claude Code's server-side advisor tool (advisorModel = --advisor, default claude-sonnet-5-5) and
claim/haiku/advisor.md, when to consult it. --harness ds (DeepSeek V4.1 Flash) is haiku2 with claim/ds/steps.md.
--harness codex-ds runs Codex CLI (0.171.0) in place of Claude Code, with its harness at the container's root, which
Codex reads from every directory below it (so subagents load it too, whatever their directory): claim/codex/AGENTS.md
at /AGENTS.md and the skills claim/codex/skills/ at /.agents/skills/ (reading the claim, planning, walking, loops,
subagents, exploring several approaches, fixing a module, refuting); claim/codex/hooks.json (tva-check's hooks) and
claim/codex/models.json (DeepSeek V4.1 Flash's catalog entry: apply_patch; its context window is --context-window,
500k by default, compacting 40k below it) in /etc/codex; claim/codex/process_safety.md; the haiku stop policy in the
environment. Subagents are on (harness/codex_agent.py, which Harbor runs, caps them).
--harness opencode2-ds is the same harness on OpenCode 2.6.7 (the GitHub release binary; subagents run in the background):
claim/opencode2/ (AGENTS.md, the skills subagents and explore-approaches, and the V2 plugin plugins/tva/index.js) over
claim/opencode/ and the Codex skills; run with harness/opencode2_agent.py.
--harness opencode-ds runs OpenCode (1.19.6) in place of Claude Code: claim/opencode/AGENTS.md and the Codex harness's
skills (claim/opencode/skills/ replacing those that name agent tools or build commands) as OpenCode's global rules and
skills of the user `prover` (~/.config/opencode/, read-only), with the plugin claim/opencode/plugin/tva.js (time
reminders and check nudges after tool calls, a note on a build that does not end with `Build completed successfully`,
the plan in each compaction), claim/opencode/process_safety.md, the haiku stop policy in the environment;
harness/opencode_agent.py, which Harbor runs, writes the meter provider's config and applies the stop policy after
each OpenCode run.

A SPEC_DIR argument (a folder holding `spec.tvs`, its `Model.lean`, its `source/`, and optionally `SETUP.md`)
gives the task OUT/tva3-spec-NAME (NAME the spec's name): the claim is the `Claim.lean` that `tva-spec lean` generates
from the spec (the folder's own `Claim.lean`, if any, must be that file: regenerate it after editing the spec), its
`README.md` holds the spec itself and how to read it, its `claim.json` the spec's sha256 too; then everything is as
for a fixed claim (spec_task.py).

and OUT/run-tva3-claim-KERNEL.sh (run-tva3-spec-NAME.sh), which runs the task once on the host: the credit meter (meter.py, with
--budget), then Harbor with the claim agent (harness/cc_agent.py) on --model, then the meter's report.

Both images start from the claim image tva3-claim:<tag> (claim/build.sh; by default the newest one), whose /app
holds the library (lean/), the docs, the worked example and the tool `tva-check`. Each image gets only the claim's
own files (claim_files.py), never a claim's oracle proof, which goes only to solution/. The agent writes only the
proof (`/app/claim/Proof.lean`, `/app/claim/Proof/`); Harbor hands only those files to the verifier, a machine
check (`tva-check verify`) whose reward is 1 or 0.
"""
import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
TVA = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from claim_files import copy_claim  # noqa: E402
from lean_hash import lean_hash  # noqa: E402
from spec_task import spec_claim  # noqa: E402

SPECS = {}  # kernel name -> the claim folder built from its spec (spec_task.py)
SPEC_ORACLES = {}  # kernel name -> its spec folder's oracle/ (with --oracle)

EXAMPLE = "vec_add_f32"  # the claim image's worked example: not a task
CLAUDE_CODE = """RUN apt-get update && apt-get install -y --no-install-recommends nodejs npm \\
    && rm -rf /var/lib/apt/lists/* \\
    && npm install -g @anthropic-ai/claude-code@2.1.316 && npm cache clean --force"""
CODEX = """RUN apt-get update && apt-get install -y --no-install-recommends nodejs npm \\
    && rm -rf /var/lib/apt/lists/* \\
    && npm install -g @openai/codex@0.171.0 && npm cache clean --force"""
# the Codex harness (--harness codex-ds): AGENTS.md and the skills at the root (Codex reads AGENTS.md and
# .agents/skills in every directory from its project root to its working directory; /.tva-root marks / as the
# project root, harness/codex_agent.py sets project_root_markers; without a marker only the working directory counts), the hooks and the model catalog in Codex's
# system directory /etc/codex, process_safety.md for Codex's process tree, the stop policy for the hooks
CODEX_LAYER = """# the Codex harness: /AGENTS.md and /.agents/skills (Codex reads them from any directory), /etc/codex/hooks.json
# (tva-check's hooks), /etc/codex/models.json (the model's catalog entry), /process_safety.md; the stop policy
ENV TVA_STOP_RELEASE=8 TVA_STOP_HOLD_FRAC=0.95 TVA_STOP_ALONE=1 TVA_STOP_PAUSE_SEC=60
COPY harness/AGENTS.md /AGENTS.md
COPY harness/skills/ /.agents/skills/
COPY harness/hooks.json harness/models.json /etc/codex/
COPY harness/process_safety.md /process_safety.md
RUN chmod -R a+rX,go-w /etc/codex /.agents && chmod 444 /AGENTS.md /process_safety.md \\
    && touch /.tva-root && rm -rf /app/CLAUDE.md /app/.claude /app/AGENTS.md
"""
# OpenCode (--harness opencode-ds): one native binary (the npm package picks the platform's); the image is sealed,
# so nothing is fetched at run time (harness/opencode_agent.py turns off model lists, updates and LSP downloads)
# ripgrep: OpenCode's `skill` tool lists skills with `rg` and, without it on PATH, tries to download it, which fails in
# the sealed container ("ripgrep execution failed": every skill call of the first DeepSeek runs failed)
OPENCODE = """RUN apt-get update && apt-get install -y --no-install-recommends nodejs npm ripgrep \\
    && rm -rf /var/lib/apt/lists/* \\
    && npm install -g opencode-ai@1.19.6 && npm cache clean --force && opencode --version"""
# OpenCode 2 (--harness opencode2-ds): the release binary from GitHub (the npm package stops at 1.19.6), checked
# against its published sha256; ripgrep as for OpenCode 1
OPENCODE2_VERSION = "2.6.7"
OPENCODE2_SHA256 = "528ca8f31e1260ac12e3a1898227637fec5254fd0286f0b56dbe740b8ba87217"
OPENCODE2 = f"""RUN apt-get update && apt-get install -y --no-install-recommends ripgrep curl ca-certificates \\
    && rm -rf /var/lib/apt/lists/* \\
    && curl -fsSL -o /tmp/oc.tgz https://github.com/anomalyco/opencode/releases/download/v{OPENCODE2_VERSION}/opencode-linux-x64.tar.gz \\
    && echo "{OPENCODE2_SHA256}  /tmp/oc.tgz" | sha256sum -c - \\
    && tar -xzf /tmp/oc.tgz -C /usr/local/bin opencode && rm /tmp/oc.tgz && chmod 755 /usr/local/bin/opencode \\
    && opencode --version"""
# the OpenCode harness: OpenCode's global rules and skills of the user `prover` (every OpenCode agent loads them,
# subagents included), root's and read-only; process_safety.md for OpenCode's process tree; the stop policy, which
# harness/opencode_agent.py applies after each run through tva-check's Stop hook
OPENCODE_LAYER = """# the OpenCode harness: ~prover/.config/opencode/AGENTS.md and skills/ (read-only), /process_safety.md; the stop policy
ENV TVA_STOP_RELEASE=8 TVA_STOP_HOLD_FRAC=0.95 TVA_STOP_ALONE=1 TVA_STOP_PAUSE_SEC=60
COPY harness/AGENTS.md /home/prover/.config/opencode/AGENTS.md
COPY harness/skills/ /home/prover/.config/opencode/skills/
COPY harness/plugin/ /home/prover/.config/opencode/plugin/
COPY harness/process_safety.md /process_safety.md
RUN chown -R root:root /home/prover/.config && chmod -R a+rX,go-w /home/prover/.config \\
    && chmod 444 /process_safety.md && rm -rf /app/CLAUDE.md /app/.claude /app/AGENTS.md
"""
# OpenCode 2 loads plugins from plugins/<name>/ (a directory with index.js)
OPENCODE2_LAYER = OPENCODE_LAYER.replace("COPY harness/plugin/ /home/prover/.config/opencode/plugin/",
                                         "COPY harness/plugins/ /home/prover/.config/opencode/plugins/")
# The Muse variant (--harness opencode2-muse): the OpenCode 2 harness with claim/opencode2-muse/AGENTS.md (one tool call
# per message, skeleton in 30 min, early delegation to up to 6 subagents), its helpers lean-bg / lean-wait, and the
# plugin's settings for it (skeleton check-ins at 25, 60 and 120 min; the subagent cap it names; no `sleep` over 30 s).
OPENCODE2_MUSE_LAYER = OPENCODE2_LAYER + """ENV TVA_SKELETON_CHECKINS=25,60,120 TVA_SUBAGENT_MAX=6 TVA_SLEEP_MAX=30
COPY harness/bin/ /usr/local/bin/
RUN chmod 755 /usr/local/bin/lean-bg /usr/local/bin/lean-wait
"""
CHECK = "/usr/local/bin/tva-check check /app/claim"
GRADE = "/usr/local/bin/tva-check grade /app/claim"
TIME = "/usr/local/bin/tva-check time"
VERIFIER_TIMEOUT = 3600


# The prover's network (environment/docker-compose.yaml, merged by Harbor with its own compose files).
COMPOSE = """# The prover reaches nothing but the credit meter. `main` (the prover's container) is only on `sealed`, an
# internal network with no route out: not the internet, not the host. Its one other member is `meter`
# (meter_relay.py), which is also on an ordinary network and relays one port, 8080, to the meter at
# TVA_METER_HOST:TVA_METER_PORT (set by the task's run script; unset, it relays nothing).
services:
  main:
    networks: [sealed]
    depends_on: [meter]
  meter:
    image: {image}
    command: ["python3", "-I", "/opt/meter_relay.py"]
    volumes: ["./meter_relay.py:/opt/meter_relay.py:ro"]
    environment:
      TARGET_HOST: "${{TVA_METER_HOST:-}}"
      TARGET_PORT: "${{TVA_METER_PORT:-}}"
      LISTEN_PORT: "8080"
    networks: [sealed, egress]
networks:
  sealed:
    internal: true
  egress: {{}}
"""
LEAN_REMOTE_ANCHOR = "networks:\n  sealed:"
# --lean-remote: the prover's Lean work runs in `lean`, a sidecar built from the prover's own Dockerfile (the same
# files, paths and build), on the sealed network only; it asks the host's Lean CPU pool (a Unix socket in
# TVA_LEAN_POOL_DIR) before each job. The prover's commands (lake, lean, lean-check, tva-check) send their work there.
LEAN_REMOTE_COMPOSE = """  lean:
    build:
      context: .
    command: ["python3", "-I", "/usr/local/lib/lean-infra/lean_remote.py", "serve", "--listen", "0.0.0.0:7070",
              "--sync", "/app/claim", "--pool", "/pool/sock"]
    environment:
      LEAN_REMOTE_TOKEN: "${{TVA_LEAN_TOKEN:-}}"
    volumes: ["${{TVA_LEAN_POOL_DIR:-/tmp/tva-lean-pool-none}}:/pool:z"]
    cpus: {cpus}
    mem_limit: {mem}g
    networks: [sealed]
networks:
  sealed:"""
LEAN_REMOTE_MAIN_ENV = """    environment:
      LEAN_REMOTE: "lean:7070"
      LEAN_REMOTE_TOKEN: "${TVA_LEAN_TOKEN:-}"
      LEAN_REMOTE_SYNC: "/app/claim"
"""


def write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


def claim_copy(src, dst):
    """The claim's own files (claim_files.py's allow list: never its GPU check or its oracle proof), with Claim.lean's
    sha256 in claim.json."""
    return copy_claim(src, dst)


def hm(s):
    return f"{s // 3600} h" + (f" {s % 3600 // 60} min" if s % 3600 else "")


def newest_image():
    r = subprocess.run(["docker", "images", "tva3-claim", "--format", "{{.CreatedAt}}\t{{.Repository}}:{{.Tag}}"],
                       capture_output=True, text=True, check=True)
    rows = sorted(l.split("\t") for l in r.stdout.splitlines() if l.strip() and not l.endswith(":<none>"))
    if not rows:
        sys.exit("no tva3-claim image: build one with sandbox/claim/build.sh")
    return rows[-1][1]


def instruction(k, cj, readme, a_timeout, harness="default"):
    ns = cj["namespace"]
    md = ("/AGENTS.md" if harness == "codex-ds" else "~/.config/opencode/AGENTS.md" if harness in ("opencode-ds", "opencode2-ds", "opencode2-muse")
          else "/etc/claude-code/CLAUDE.md" if managed(harness) else "/app/CLAUDE.md")
    agent = "Codex" if harness == "codex-ds" else "OpenCode" if harness in ("opencode-ds", "opencode2-ds", "opencode2-muse") else "Claude Code"
    topics = ("paths, builds, skills, subagents, planning" if harness in ("codex-ds", "opencode-ds", "opencode2-ds", "opencode2-muse")
              else "paths, builds, subagents, planning")
    bg = ("run it in the background (`setsid timeout 4000 {GRADE} > /tmp/grade.log 2>&1 &`) and read /tmp/grade.log "
          "when it ends" if harness in ("codex-ds", "opencode-ds", "opencode2-ds", "opencode2-muse") else
          "run it with the Bash tool's `run_in_background` and read its output when it ends, when no subagent is "
          "building").replace("{GRADE}", GRADE)
    return f"""# Prove a fixed claim about the Triton kernel `{k}`, or refute it

{cj['title']}.

## What to do

Settle the claim with a proof Lean checks, one way or the other:

- **the claim holds**: a Lean 4 proof of `theorem {ns}.main : {ns}.claim.Holds`; or
- **the claim is false**: a Lean 4 proof of `theorem {ns}.refute : ¬ {ns}.claim.Holds`, a counterexample made
  formal (see **If the claim is false** below).

1. Read `/app/claim/Claim.lean` and the section **Your claim** below.
2. Write the proof in `/app/claim/Proof.lean` (and, if you want, more modules under `/app/claim/Proof/`). It
   holds exactly one of the two theorems.
3. Run `{CHECK}` until it ends with `PASS: {ns}.claim.Holds is proved` (or `PASS: {ns}.claim is refuted`).
4. Run `{GRADE}` (in the background: it rebuilds your proof from scratch) and see `reward 1`.

You have {hm(a_timeout)}. Grading is all or nothing: the reward is 1 if the check passes, with either verdict,
and 0 otherwise. An argument in words that the claim is false scores 0, like an unfinished proof: only a
checked `refute` counts. You may not change the claim. [{md}]({md}) explains how to work in this container
({topics}); {agent} loads it for you.
**Read [/process_safety.md](/process_safety.md) before you stop or kill any process**: a broad `kill` or
`pkill` can end your own session, and the task then fails.

## The commands

Run them exactly like this, from any directory:

```
{CHECK}   # the grader's five steps, reusing your build (takes minutes)
{GRADE}   # the grader's procedure, from a fresh build of your proof
{TIME}               # the time used and left
```

`check` and `grade` take the workspace `/app/claim` as their one argument and check all of it: the fixed
`Claim.lean` and your proof, `Proof.lean` and every file under `Proof/`. To build while you work, run `lake`
from `/app/lean`: `timeout 1200 lake build Proof`, or one module with `lake build Proof.Lanes`.

You work as the user `prover`. Everything in this container is read-only to you except your proof
(`/app/claim/Proof.lean` and `/app/claim/Proof/`), the library's build folder (your builds add to it) and `/tmp`.

## What the theorem says

`Claim.lean` defines the model (the kernel transcribed into TVA's `tl.*` vocabulary), the instances it covers
(`Inst`, `Inst.ok`), the launch (`launch`), the initial memories covered (`Pre`) and the specification (`Post`),
and packs them as `def claim : TVA.Claim`. `TVA.Claim.Holds` (`/app/lean/TVA/Claim.lean`) is

```lean
∀ P, Device P → ∀ d, claim.ok d → ∀ init, claim.Pre d init →
  Correct ((claim.launch d).env P) (claim.kernel d) (claim.launch d) init (claim.Post d init)
```

`Correct`: the launch is valid and well behaved from `init` (no undefined behaviour, no race), and every way it
can end is a normal end whose final memory satisfies `Post`. `Device P` gives the device facts (accuracy of
`exp`, `tl.dot`, conversions, …) about the platform `P`. The proof kit `TVA.Proof` reduces `Correct` to one
proof per program (`Safe`, walked line by line with the rules of `TVA.Proof.Rules`), disjoint footprints, and
how the programs' results give `Post`: `correct_of_safe` (`/app/lean/TVA/Proof/Correct.lean`; its docstring
shows the skeleton of `main`). `/app/examples/vec_add_f32/Proof.lean` is a complete proof of another claim.

`Claim.lean` also proves `claim_satisfiable` and the `setup_*_ok` theorems (`inst_*_ok` in a claim generated
from a spec): the claim covers the source's real launches. They are done: `main` does not need them.

## If the claim is false

Then `Holds` fails at some platform, instance and initial memory, and `refute` proves it. `TVA.Device.refPlatform`
is a platform with the device facts (`TVA.Device.ref_ok : Device refPlatform`), `claim_satisfiable` and the
`setup_*_ok` (or `inst_*_ok`) theorems give covered instances, and `Correct` (`/app/lean/TVA/Launch/WellBehaved.lean`) is
`L.Valid ∧ WellBehaved … ∧ ∀ o, Outcomes … o → ∃ fin, o = .ok fin ∧ Post fin`: refute one part at your
counterexample (an outcome that is undefined behaviour, a final memory that breaks `Post`, …).

```lean
theorem refute : ¬ claim.Holds := by
  intro h
  have hc := h Device.refPlatform Device.ref_ok d hd init hinit   -- your instance and memory
  ...   -- derive `False` from `hc : Correct …`
```

`/app/examples/vec_add_f32_short_x/` is a worked refutation: `spec.tvs` is the example's claim with one
condition left out (that `x` holds `n` elements: `x` has its own length `m`), `Claim.lean` is generated from it, and `Proof.lean` proves `refute` at a launch whose `x` is
shorter than `n`, where a masked load reads past `x`'s end (undefined behaviour at the launch's first step).

Prove it, do not just argue it: a belief that the claim is false often comes from a misreading of the semantics
(how `+` groups, what a pointer offset is, which lanes a mask keeps), and the Lean proof is where such a reading
fails. Look at the definitions you rely on (`#check`, `#print`, the library's source) before you build a
refutation on them.

## Your claim

This is `/app/claim/README.md`. In it, "line N" is a line of `/app/claim/Claim.lean`, and "source line N" a
line of the kernel's source in `/app/claim/source/`. It may mention a GPU check (`check_gpu.py`): it was run
when the claim was written, and it is not in this container.

{readme}
## The proof file

```lean
-- /app/claim/Proof.lean
import Claim
import TVA.Proof

namespace {ns}

open TVA   -- the opens of Claim.lean do not carry over: open what you use

theorem main : claim.Holds := by
  ...

end {ns}
```

Your proof may use several files: `/app/claim/Proof/Lanes.lean` is the module `Proof.Lanes`, imported with
`import Proof.Lanes`. Proof files may import only `TVA`, `Mathlib`, `Claim` and `Proof` modules. A module that
`Proof.lean` does not import (directly or through another module) is not built, but it is still checked for the
forbidden constructs below.

## Grading

Only `/app/claim/Proof.lean` and `/app/claim/Proof/` are graded. The grader starts a fresh container from the
same image (no agent tools), with its own copy of the claim, copies those files into it, and runs `{CHECK}`,
the command you can run. Nothing else of yours reaches it: not your files elsewhere (`/tmp`, scratch modules),
not your build state. The grader's whole check must finish within {hm(VERIFIER_TIMEOUT)}: a proof whose build
takes much longer (heavy `decide` or `simp`, very large `maxHeartbeats`) scores 0. The reward is 1 when every
step passes, and 0 otherwise:

1. `Claim.lean` is the claim, unchanged (its sha256).
2. The proof files pass the hygiene list. It is matched on the **whole text, comments and strings included**,
   so do not write these words even in a comment:
   - proof escapes: `sorry`, `admit`, `native_decide`, `ofReduceBool`, `ofReduceNat`, `axiom`;
   - kernel or compiler bypasses: `implemented_by`, `extern`, `unsafe`, `skipKernelTC`, `addDecl`, `modifyEnv`,
     `setEnv`, the word `Environment`;
   - meta code: `#eval`, `#exit`, `run_cmd`, `run_tac`, `elab`, `macro`, `syntax`, `initialize`, `simproc`,
     `delab`, ..., and meta types (`IO`, `CoreM`, `MetaM`, `TacticM`, `Lean.Elab`, `Lean.Meta`, ...);
   - attributes that install handlers (`@[tactic ...]`, `@[norm_num ...]`, `@[aesop ...]`, `@[init]`, ...);
   - `notation`, `infix`, `prefix`, `postfix`, `export`, `renaming`, `unif_hint`;
   - `local` or `scoped` instances, attributes or notation, `@[instance]`, `@[default_instance]`, `@[coe]`, and
     attribute erasure (`attribute [-simp] ...`);
   - `set_option` other than the resource limits `maxHeartbeats`, `maxRecDepth`, `synthInstance.maxHeartbeats`;
   - a string literal holding `{{`, and a line break other than a line feed.

   They import only `TVA`, `Mathlib`, `Claim` and `Proof` modules. `{CHECK}` names the file and line of each
   match.
3. `lake build Claim Proof` succeeds.
4. Exactly one of `{ns}.main` and `{ns}.refute` exists, and `theorem tva_check : TVA.Claim.Holds {ns}.claim :=
   {ns}.main` (or `theorem tva_check : ¬ TVA.Claim.Holds {ns}.claim := {ns}.refute`) elaborates, and it depends
   on no axioms other than Lean's `propext`, `Classical.choice` and `Quot.sound`.
5. `leanchecker` re-checks every declaration of `Claim` and `Proof`.

## Time

You have {hm(a_timeout)} from the start of the session; then the session ends, whatever state the proof is in. A
proof that does not pass `{CHECK}` scores 0, however close it is. So plan: get `main` building early, as a
skeleton that states the lemmas it needs, and fill the lemmas in afterwards (a placeholder proof is fine while
you work, but none may be left at the end). `{TIME}` shows the time used and left; the harness also tells you at
the start, at half time, at 75% and 90%, and with 30 and 10 minutes left.

**Check yourself exactly as the grader will**, before you finish: `{GRADE}` deletes your proof's build outputs
(the grader has none), builds `Proof.lean` and `Proof/` from scratch, runs the five steps within the grader's
{hm(VERIFIER_TIMEOUT)}, and ends with `reward 1` or `reward 0`. It takes as long as a fresh build of your proof:
{bg}.

The harness does not let you end the session while `{CHECK}` fails; when it passes, you are done.
"""


RUN = """#!/bin/bash
# Run the task {task} once: the credit meter (budget ${budget}), Harbor with the claim agent on {model}, then the
# meter's report. Everything goes to {runs}/{task}/: meter.jsonl (the ledger), meter.log, harbor.log, jobs/.
# The endpoint's key stays on the host (the meter reads KEY_FILE); the containers get only the meter's client key.
# The prover's container reaches nothing but the meter: it is on a sealed network whose one other member, `meter`
# (environment/docker-compose.yaml, meter_relay.py), relays to the meter at $METER_HOST:$PORT.
#   KEY_FILE=<file with the endpoint's key> {out}/run-{task}.sh
set -euo pipefail
: "${{KEY_FILE:?set KEY_FILE to the file that holds the endpoint key}}"
UPSTREAM=${{UPSTREAM:-{upstream}}}
PRICE=${{PRICE:-{price}}}
PORT=${{PORT:-18800}}
METER_HOST=${{TVA_METER_HOST:-$(hostname -I | awk '{{print $1}}')}}   # the host's address, as the relay reaches it
HARBOR=${{HARBOR:-harbor}}
d={runs}/{task}
mkdir -p "$d"
python3 -I {sandbox}/meter.py serve --upstream "$UPSTREAM" --key-file "$KEY_FILE" --price "$PRICE" \\
  --ledger "$d/meter.jsonl" --budget {budget} --port "$PORT" > "$d/meter.log" 2>&1 < /dev/null &
meter=$!
trap 'kill $meter 2>/dev/null || true' EXIT
for i in $(seq 1 30); do [ -s "$d/meter.jsonl.client-key" ] && break; sleep 1; done
TVA_METER_HOST="$METER_HOST" TVA_METER_PORT="$PORT" ANTHROPIC_BASE_URL="http://meter:8080/prover" ANTHROPIC_API_KEY="$(cat "$d/meter.jsonl.client-key")" \\
  PYTHONPATH={sandbox}/harness "$HARBOR" run -p {out}/{task} -a cc_agent:ClaudeCodeClaim \\
  -m anthropic/{model} -e docker -o "$d/jobs" > "$d/harbor.log" 2>&1 || echo "harbor exit $?" >> "$d/harbor.log"
python3 -I {sandbox}/meter.py report "$d/meter.jsonl"
"""


def managed(harness):
    """Whether HARNESS lives in Claude Code's managed directory /etc/claude-code (all but `default`)."""
    return harness.startswith("haiku") or harness == "ds"


def haiku_harness(dst, advisor=None, v2=False, ds=False):
    """The managed harness of --harness haiku (haiku-advisor: ADVISOR as the advisor model; haiku2: V2; ds: V2 and
    DS, the DeepSeek rules of claim/ds/), in DST (copied to /etc/claude-code)."""
    C = os.path.join(HERE, "claim")
    md = open(os.path.join(C, "CLAUDE.md")).read()
    i = md.index("\n## Stopping\n")
    j = md.find("\n## ", i + 1)
    md = md[:i + 1] + open(os.path.join(C, "haiku", "stopping.md")).read() + (md[j:] if j >= 0 else "")
    md = md.rstrip("\n") + "\n\n" + open(os.path.join(C, "haiku", "rules.md")).read()
    if advisor:
        md = md.rstrip("\n") + "\n\n" + open(os.path.join(C, "haiku", "advisor.md")).read()
    if v2:
        md = md.rstrip("\n") + "\n\n" + open(os.path.join(C, "haiku", "efficiency.md")).read()
    if ds:
        md = md.rstrip("\n") + "\n\n" + open(os.path.join(C, "ds", "steps.md")).read()
    write(os.path.join(dst, "CLAUDE.md"), md)
    st = json.load(open(os.path.join(C, "settings.json")))
    st["env"].update({"CLAUDE_CODE_EFFORT_LEVEL": "high", "TVA_STOP_RELEASE": "8", "TVA_STOP_HOLD_FRAC": "0.95",
                      "TVA_STOP_ALONE": "1", "TVA_STOP_PAUSE_SEC": "60",
                      # Claude Code's own cap ends a turn after 8 blocked stops in a row; tva-check's hold decides
                      "CLAUDE_CODE_STOP_HOOK_BLOCK_CAP": "0"})
    st["effortLevel"] = "high"
    if v2:  # a prover that keeps stopping with the proof unchanged gets a fresh session (harness/cc_agent.py)
        st["env"].update({"TVA_STOP_FRESH": "3", "TVA_FRESH_MIN_LEFT_SEC": "900", "TVA_FRESH_MAX": "3",
                          "TVA_FRESH_MIN_AGE_SEC": "1800", "TVA_FRESH_MAX_LEFT_SEC": "9000"})
    if advisor:  # the server-side advisor tool; the experimental switch skips a feature flag the sealed container cannot fetch
        st["advisorModel"] = advisor
        st["env"]["CLAUDE_CODE_ENABLE_EXPERIMENTAL_ADVISOR_TOOL"] = "1"
    write(os.path.join(dst, "managed-settings.json"), json.dumps(st, indent=2) + "\n")
    os.makedirs(os.path.join(dst, "agents"), exist_ok=True)  # -> /etc/claude-code/.claude/agents
    shutil.copy(os.path.join(C, "lean-fixer.md"), os.path.join(dst, "agents", "lean-fixer.md"))


HAIKU_LAYER = """# the Haiku harness: Claude Code's managed CLAUDE.md and settings (every Claude Code process loads them), the
# lean-fixer agent; the /app copies go
COPY harness/CLAUDE.md harness/managed-settings.json /etc/claude-code/
COPY harness/agents/ AGENTS_DIR/
RUN chmod -R a+rX,go-w /etc/claude-code \\
    && rm -f /app/CLAUDE.md /app/.claude/settings.json /app/.claude/agents/lean-fixer.md
"""
AGENTS_DIR = "/etc/claude-code/.claude/agents"  # managed agents: Claude Code loads them in any directory


def claim_dir(k):
    """A claim's folder: claims/<k> (the true claims) or claims-false/<k> (the false ones, refuted by their oracle),
    or the folder built from a spec (SPECS)."""
    if k in SPECS:
        return SPECS[k]
    for top in ("claims", "claims-false"):
        if os.path.isfile(os.path.join(TVA, top, k, "Claim.lean")):
            return os.path.join(TVA, top, k)
    return None


def make(k, a, image):
    cd = claim_dir(k)
    kind = "spec" if k in SPECS else "claim"
    task = f"tva3-{kind}-{k}"
    out = os.path.join(a.out, task)
    if os.path.exists(out):
        shutil.rmtree(out)
    cj = claim_copy(cd, os.path.join(out, "environment", "claim"))
    claim_copy(cd, os.path.join(out, "tests", "claim"))
    if "source" in cj and "source_sha256" in cj:
        src = os.path.join(cd, cj["source"])
        if hashlib.sha256(open(src, "rb").read()).hexdigest() != cj["source_sha256"]:
            sys.exit(f"{src} does not match claim.json's source_sha256")
    rp = os.path.join(cd, "README.md")
    readme = open(rp).read().strip() + "\n" if os.path.isfile(rp) else "(This claim has no README.md.)\n"

    write(os.path.join(out, "environment", "instruction.md"), instruction(k, cj, readme, a.agent_timeout, a.harness))
    write(os.path.join(out, "instruction.md"), f"""Prove a fixed claim about the Triton kernel `{k}` in Lean 4, or refute it.

The task is in `/instruction.md`: read it first, all of it, and follow it. Read it again whenever you are unsure
what is asked. The task succeeds when `{CHECK}` passes.
""")
    write(os.path.join(out, "task.toml"), f'''schema_version = "1.4"

[task]
name = "tva3/{kind}-{k}"
description = "Prove or refute TVA's fixed claim about the Triton kernel {k} in Lean 4; a machine check grades the proof."
keywords = ["lean4", "triton", "formal-verification"]

[metadata]
kernel = "{k}"
image = "{image}"
claim_sha256 = "{cj['claim_sha256']}"
model = "{a.model}"
budget_usd = {a.budget}
harness = "{a.harness}"

[agent]
timeout_sec = {a.agent_timeout}
user = "prover"

[verifier]
timeout_sec = {VERIFIER_TIMEOUT}
environment_mode = "separate"
network_mode = "no-network"

[environment]
build_timeout_sec = 3600
cpus = {a.cpus}
memory_mb = {a.memory_mb}
# the agent runs in /app, where Claude Code loads its harness (/app/CLAUDE.md, /app/.claude)
workdir = "/app"

# only the proof goes to the verifier, whose image has its own copy of the claim
[[artifacts]]
source = "/app/claim/Proof.lean"

[[artifacts]]
source = "/app/claim/Proof"
''')
    compose = COMPOSE.format(image=image)
    if a.lean_remote:
        compose = compose.replace(LEAN_REMOTE_ANCHOR, LEAN_REMOTE_COMPOSE.format(cpus=a.lean_cpus, mem=a.lean_memory_gb), 1)
        compose = compose.replace("    depends_on: [meter]\n", "    depends_on: [meter, lean]\n" + LEAN_REMOTE_MAIN_ENV, 1)
    write(os.path.join(out, "environment", "docker-compose.yaml"), compose)
    shutil.copy(os.path.join(HERE, "meter_relay.py"), os.path.join(out, "environment", "meter_relay.py"))
    write(os.path.join(out, "environment", "Dockerfile"), f"""# The prover's image: the claim image, the agent (Claude Code, or Codex for codex-ds), and the claim in /app/claim.
FROM {image}
{CODEX if a.harness == "codex-ds" else OPENCODE if a.harness == "opencode-ds" else OPENCODE2 if a.harness in ("opencode2-ds", "opencode2-muse") else CLAUDE_CODE}
ENV CLAUDE_CODE_MAX_CONTEXT_TOKENS={a.context_window} CLAUDE_CODE_AUTO_COMPACT_WINDOW={a.context_window} \\
    TVA_AGENT_TIMEOUT_SEC={a.agent_timeout} TVA_VERIFIER_TIMEOUT_SEC={VERIFIER_TIMEOUT}
# this sandbox's tva-check (the contract: `main` or `refute`; the configurable Stop hook), over the image's, and
# the worked refutation (claim/examples/vec_add_f32_short_x: a false claim and its `refute`), until the claim
# image has them
COPY tva-check /usr/local/bin/tva-check
COPY examples/vec_add_f32_short_x/ /app/examples/vec_add_f32_short_x/
RUN chmod 755 /usr/local/bin/tva-check && chmod -R a+rX,go-w /app/examples
{CODEX_LAYER if a.harness == "codex-ds" else OPENCODE_LAYER if a.harness == "opencode-ds" else OPENCODE2_LAYER if a.harness == "opencode2-ds" else OPENCODE2_MUSE_LAYER if a.harness == "opencode2-muse" else HAIKU_LAYER.replace("AGENTS_DIR", AGENTS_DIR) if managed(a.harness) else ""}COPY claim/ /app/claim/
COPY instruction.md /instruction.md
# the claim and the task are root's and read-only to the prover (user `prover`); it may only add files to
# /app/claim (sticky: its Proof.lean and Proof/, never replacing or removing the claim's)
RUN tva-check prepare \\
    && chown -R root:root /app/claim /instruction.md && chmod -R a+rX,go-w /app/claim && chmod 444 /instruction.md \\
    && chmod 1777 /app/claim
WORKDIR /app
""")
    if a.harness == "codex-ds":
        dst = os.path.join(out, "environment", "harness")
        os.makedirs(dst)
        for f in ("AGENTS.md", "hooks.json", "process_safety.md"):
            shutil.copy(os.path.join(HERE, "claim", "codex", f), os.path.join(dst, f))
        shutil.copytree(os.path.join(HERE, "claim", "codex", "skills"), os.path.join(dst, "skills"))
        with open(os.path.join(HERE, "claim", "codex", "models.json")) as f:
            catalog = json.load(f)
        for m in catalog["models"]:  # the window, and compaction 40k below it (256k -> 216k; 400k -> 360k)
            m["context_window"] = m["max_context_window"] = a.context_window
            m["auto_compact_token_limit"] = a.context_window - 40000
        write(os.path.join(dst, "models.json"), json.dumps(catalog, indent=1) + "\n")
    elif a.harness in ("opencode2-ds", "opencode2-muse"):
        # OpenCode 2: claim/opencode2/ (AGENTS.md, its skills, the V2 plugin) over claim/opencode/ and the Codex skills;
        # the Muse variant takes claim/opencode2-muse/AGENTS.md and its bin/ (lean-bg, lean-wait)
        dst = os.path.join(out, "environment", "harness")
        os.makedirs(dst)
        variant = "opencode2-muse" if a.harness == "opencode2-muse" else "opencode2"
        shutil.copy(os.path.join(HERE, "claim", variant, "AGENTS.md"), os.path.join(dst, "AGENTS.md"))
        if a.harness == "opencode2-muse":
            shutil.copytree(os.path.join(HERE, "claim", "opencode2-muse", "bin"), os.path.join(dst, "bin"))
        shutil.copy(os.path.join(HERE, "claim", "opencode", "process_safety.md"), os.path.join(dst, "process_safety.md"))
        shutil.copytree(os.path.join(HERE, "claim", "codex", "skills"), os.path.join(dst, "skills"))
        shutil.copytree(os.path.join(HERE, "claim", "opencode", "skills"), os.path.join(dst, "skills"), dirs_exist_ok=True)
        shutil.copytree(os.path.join(HERE, "claim", "opencode2", "skills"), os.path.join(dst, "skills"), dirs_exist_ok=True)
        shutil.copytree(os.path.join(HERE, "claim", "opencode2", "plugins"), os.path.join(dst, "plugins"))
    elif a.harness == "opencode-ds":
        dst = os.path.join(out, "environment", "harness")
        os.makedirs(dst)
        for f in ("AGENTS.md", "process_safety.md"):
            shutil.copy(os.path.join(HERE, "claim", "opencode", f), os.path.join(dst, f))
        # the Codex harness's skills, with OpenCode's own versions of those that name agent tools
        shutil.copytree(os.path.join(HERE, "claim", "codex", "skills"), os.path.join(dst, "skills"))
        shutil.copytree(os.path.join(HERE, "claim", "opencode", "skills"), os.path.join(dst, "skills"), dirs_exist_ok=True)
        # the harness plugin (claim/opencode/plugin/tva.js): time reminders and check nudges after tool calls, a note on
        # a build without `Build completed successfully`, the plan in each compaction
        shutil.copytree(os.path.join(HERE, "claim", "opencode", "plugin"), os.path.join(dst, "plugin"))
    if a.lean_remote:
        # where Lean runs: a section of the rules, a note in process_safety.md, the skill lean-commands
        if a.harness not in ("opencode-ds", "opencode2-ds", "opencode2-muse", "codex-ds"):
            sys.exit("--lean-remote: only with --harness opencode-ds or codex-ds (their rules and skills get the "
                     "Lean service's section)")
        lr = os.path.join(HERE, "claim", "lean-remote")
        for f, sec in (("AGENTS.md", "AGENTS-section.md"), ("process_safety.md", "process_safety-section.md")):
            with open(os.path.join(dst, f), "a") as g:
                g.write(open(os.path.join(lr, sec)).read())
        shutil.copytree(os.path.join(lr, "skills"), os.path.join(dst, "skills"), dirs_exist_ok=True)
    elif managed(a.harness):
        haiku_harness(os.path.join(out, "environment", "harness"), a.advisor if a.harness == "haiku-advisor" else None,
                      v2=a.harness in ("haiku2", "ds"), ds=a.harness == "ds")
    for side in ("environment", "tests"):  # both images grade with this sandbox's tva-check
        shutil.copy(os.path.join(HERE, "claim", "tva-check"), os.path.join(out, side, "tva-check"))
    ex = os.path.join(out, "environment", "examples", "vec_add_f32_short_x")
    os.makedirs(ex)
    for f in ("spec.tvs", "Claim.lean", "claim.json", "Proof.lean"):  # the worked refutation, for the prover only
        shutil.copy(os.path.join(HERE, "claim", "examples", "vec_add_f32_short_x", f), os.path.join(ex, f))
    write(os.path.join(out, "tests", "Dockerfile"), f"""# The verifier's image: the claim image and its own copy of the claim; the proof arrives as artifacts.
FROM {image}
# this sandbox's tva-check (the contract: `main` or `refute`), over the image's
COPY tva-check /usr/local/bin/tva-check
RUN chmod 755 /usr/local/bin/tva-check
COPY claim/ /app/claim/
RUN tva-check prepare
COPY test.sh /tests/test.sh
""")
    write(os.path.join(out, "tests", "test.sh"), "#!/bin/bash\n# the machine check: reward 1 when the proof "
          "passes, 0 otherwise (/logs/verifier/reward.json)\nexec tva-check verify\n", 0o755)
    if a.oracle:
        S = os.path.join(out, "solution")
        os.makedirs(S)
        if k in SPECS:  # a spec's oracle proof: its folder's oracle/Proof.lean (and oracle/Proof/)
            shutil.copy(os.path.join(SPEC_ORACLES[k], "Proof.lean"), os.path.join(S, "Proof.lean"))
            if os.path.isdir(os.path.join(SPEC_ORACLES[k], "Proof")):
                shutil.copytree(os.path.join(SPEC_ORACLES[k], "Proof"), os.path.join(S, "Proof"))
        else:
            shutil.copy(os.path.join(out, "tests", "claim", "claim.json"), os.path.join(S, "claim.json"))
            subprocess.run([sys.executable, "-I", os.path.join(HERE, "claim", "oracle.py"), k, S], check=True)
            os.remove(os.path.join(S, "claim.json"))
        write(os.path.join(S, "solve.sh"), """#!/bin/bash
# The oracle: the claim's proof (claims/KERNEL/oracle/, written by claim/oracle.py).
set -euo pipefail
cp /solution/Proof.lean /app/claim/Proof.lean
if [ -d /solution/Proof ]; then cp -r /solution/Proof /app/claim/; fi
/usr/local/bin/tva-check check /app/claim
""", 0o755)
    write(os.path.join(a.out, f"run-{task}.sh"), RUN.format(
        task=task, budget=a.budget, model=a.model, out=shlex.quote(os.path.abspath(a.out)),
        runs=shlex.quote(os.path.abspath(a.runs)), sandbox=shlex.quote(HERE), upstream=a.upstream, price=a.price),
        0o755)
    print(f"wrote {out} (from {image})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kernels", nargs="+", metavar="KERNEL")
    ap.add_argument("--out", default="tasks", help="the task folder (outside TVA; default ./tasks)")
    ap.add_argument("--runs", default="runs", help="where run-*.sh puts each run (default ./runs)")
    ap.add_argument("--image", help="the claim image (default: the newest tva3-claim)")
    ap.add_argument("--oracle", action="store_true", help="add the claim's oracle proof (claims/KERNEL/oracle/) as the task's solution")
    ap.add_argument("--agent-timeout", type=int, default=8 * 3600, help="the agent's time limit, seconds (8 h)")
    ap.add_argument("--model", default="accounts/fireworks/models/deepseek-v4p1-flash-1017",
                    help="the model run-*.sh gives Harbor (-m anthropic/MODEL)")
    ap.add_argument("--budget", type=float, default=25, help="the meter's budget for one run, dollars (25)")
    ap.add_argument("--upstream", default="https://api.fireworks.ai/inference",
                    help="the Anthropic-compatible endpoint the meter forwards to")
    ap.add_argument("--price", default="0.30,0.006,1.20",
                    help="the model's dollars per million uncached input, cached input and output tokens")
    ap.add_argument("--context-window", type=int, default=None,
                    help="Claude Code's context window, tokens; Claude Code compacts about 33k below it (640000; haiku2: "
                         "256000, so near 223k; 120000 keeps every request under the long-context price tier above "
                         "100k but compacts every few minutes, which made provers much slower: harness-3); for codex-ds, Codex's "
                         "window (500000; it compacts 40k below it)")
    ap.add_argument("--cpus", type=int, default=None, help="the prover's container's CPUs (16; with --lean-remote 2)")
    ap.add_argument("--memory-mb", type=int, default=None,
                    help="the prover's container's memory, MB (65536; with --lean-remote 8192)")
    ap.add_argument("--lean-remote", action="store_true",
                    help="the prover's Lean work (lake, lean, lean-check, tva-check check/grade) runs in a sidecar "
                         "container, `lean`, on the host's Lean CPU pool (lean-infra's lean_remote.py: run "
                         "`lean_remote.py pool-serve --socket $TVA_LEAN_POOL_DIR/sock` on the host and export "
                         "TVA_LEAN_POOL_DIR and TVA_LEAN_TOKEN); the prover's own container gets --cpus (2)")
    ap.add_argument("--lean-cpus", type=int, default=8, help="the Lean sidecar's CPU limit (with --lean-remote)")
    ap.add_argument("--lean-memory-gb", type=int, default=48, help="the Lean sidecar's memory limit, GB")
    ap.add_argument("--harness", choices=["default", "haiku", "haiku-advisor", "haiku2", "ds", "codex-ds", "opencode-ds", "opencode2-ds", "opencode2-muse"], default="default",
                    help="the prover's harness: default (/app/CLAUDE.md, /app/.claude), haiku (/etc/claude-code), "
                         "haiku-advisor (haiku with --advisor as the server-side advisor tool) or haiku2 (haiku with a "
                         "256k context window, fresh sessions for a prover that keeps stopping, claim/haiku/efficiency.md) or ds "
                         "(haiku2 with claim/ds/steps.md: fewer, larger steps, the error budget and the walk-first skeleton) or codex-ds (Codex CLI in "
                         "place of Claude Code, with claim/codex/: AGENTS.md, hooks, DeepSeek's catalog entry, skills; subagents; "
                         "run with harness/codex_agent.py) or opencode-ds (OpenCode 1.19.6 in place of Claude Code, with claim/opencode/: "
                         "AGENTS.md and the skills in ~prover/.config/opencode; run with harness/opencode_agent.py)")
    ap.add_argument("--advisor", default="claude-sonnet-5-5", help="the advisor model of haiku-advisor")
    a = ap.parse_args()
    a.cpus = a.cpus or (2 if a.lean_remote else 16)
    a.memory_mb = a.memory_mb or (8192 if a.lean_remote else 65536)
    if a.context_window is None:
        a.context_window = 500000 if a.harness == "codex-ds" else 256000 if a.harness in ("haiku2", "ds") else 640000
    for d in (a.out, a.runs):
        r = os.path.realpath(d)
        if r == TVA or r.startswith(TVA + os.sep):
            sys.exit(f"{d} is inside TVA's tree: choose a folder outside it")
    image = a.image or newest_image()
    if not image.startswith(f"tva3-claim:{lean_hash(os.path.join(TVA, 'lean'))}-"):
        print(f"note: {image} was built from another version of lean/ than the one here now", file=sys.stderr)
    kernels = []
    for k in a.kernels:
        if os.path.isdir(k) and os.path.isfile(os.path.join(k, "spec.tvs")):
            name, built = spec_claim(k)
            if a.oracle and not os.path.isfile(os.path.join(k, "oracle", "Proof.lean")):
                sys.exit(f"{k}: no oracle proof (oracle/Proof.lean) for --oracle")
            SPECS[name] = built
            SPEC_ORACLES[name] = os.path.join(os.path.abspath(k), "oracle")
            kernels.append(name)
        else:
            kernels.append(k)
    for k in kernels:
        if k == EXAMPLE and not a.oracle:
            sys.exit(f"{EXAMPLE} is the worked example in every claim image, with its proof: not a task "
                     "(use --oracle to test the pipeline on it)")
        if claim_dir(k) is None:
            sys.exit(f"no claim {k} (claims/{k}/Claim.lean)")
        make(k, a, image)


if __name__ == "__main__":
    main()
