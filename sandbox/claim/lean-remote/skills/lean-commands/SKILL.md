---
name: lean-commands
description: How to run Lean in this task, where Lean runs in a separate Lean service - checking a scratch file, building modules (in the foreground or the background), the whole check, reading errors, stopping a command, and what to do when a Lean command cannot reach the service or seems stuck.
---

# Lean commands in this task

Lean runs in this task's Lean service, not in your container. `lake`, `lean`, `lean-check` and `tva-check check`
are clients: they send `/app/claim` and the files on the command line, run the command there, and print its
output here with its exit status. Run them by name; any directory works.

| to | run |
|---|---|
| check a scratch file | `lean-check /tmp/T.lean` (the same output as `lake env lean /tmp/T.lean`) |
| build one module | `cd /app/lean && timeout 1200 lake build Proof.Foo > /tmp/foo.log 2>&1; echo EXIT $?; tail -3 /tmp/foo.log` |
| build the proof in the background | `cd /app/lean && setsid timeout 3000 lake build Proof > /tmp/build.log 2>&1 &` (the log is written here) |
| run the whole check | `/usr/local/bin/tva-check check /app/claim` (`--json FILE` writes FILE here) |
| stop a Lean command | `kill` its client's pid (`pgrep -f 'lake build'`), or let its `timeout` end it |

To read a build's errors from its log:

```bash
grep -E -A8 '^error' /tmp/foo.log | head -60
```

## When something goes wrong

- `lean-remote: cannot reach the Lean executor`: the Lean service is starting or restarting. Run the command again
  after a few seconds.
- A command prints nothing for a while: it may be waiting for CPUs (short checks go first; builds and whole checks
  share the service's CPUs with other tasks), or Lean is still working. Its `timeout` still holds.
- A build says a file is missing that exists here: it is sent only if it is under `/app/claim` or named on the
  command line. Keep proof files under `/app/claim/Proof/`.
- `ls /app/lean/.lake/build` shows nothing current: the build is in the Lean service. Build to find out whether
  a module builds.
