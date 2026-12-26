
## Lean commands (this task)

Lean runs in a separate Lean service. The `lake`, `lean`, `lean-check` and `tva-check` processes in this container are
clients; `ps` shows no Lean process here. Stopping a client (by its pid, or by its `timeout`) stops its work in the
Lean service; never `pkill lake` or `pkill lean` broadly (it also stops your subagents' commands).
