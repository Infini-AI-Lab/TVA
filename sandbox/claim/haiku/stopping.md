## Stopping

The harness does not let you end the session while `/usr/local/bin/tva-check check /app/claim` fails: it runs the
check when you try, and shows you what fails. It lets you stop while a subagent is still running (its report
starts a new turn). Otherwise it holds you until 95% of the time is used: ending a turn early only brings you
back here. When the check passes, you are done.
