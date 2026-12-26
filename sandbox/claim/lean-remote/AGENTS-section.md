
## Where Lean runs

Lean does not run in this container (it has 2 CPUs). `lake`, `lean`, `lean-check` and `tva-check check` / `grade`
send their work to this task's Lean service, which has more CPUs, and print its output here, with the same exit
status. Use them exactly as described above. Before each command your files are sent to it: everything under
`/app/claim`, and the files named on the command line (such as `/tmp/T.lean`). The skill `lean-commands` has
recipes and what to do when something goes wrong.

- Call them by name (`lake build Proof`, `lean-check /tmp/T.lean`), never by a full path into `/opt/lean` or
  `/root/.elan`. A full path runs Lean in this container: slowly, and on a build the Lean service does not see.
- The build lives in the Lean service, not in `/app/lean/.lake/build` here. To know whether a module builds,
  build it (`Build completed successfully`); do not look for `.olean` files.
- `ps` and `pkill` here see only the clients. To stop a Lean command, stop its client (`kill` the client's
  pid, or let its `timeout` end it); the work in the Lean service stops with it.
- A command may first wait for CPUs: the Lean service runs short checks first and shares its CPUs with other
  tasks. The wait counts toward the command's `timeout`.
- A file that Lean writes (with `#eval`, say) stays in the Lean service; only `tva-check check --json FILE`
  writes its file here.
