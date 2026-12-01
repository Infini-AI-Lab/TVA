"""Harbor agent for a claim task (make_task.py): Harbor's `claude-code` agent, plus a resume after an error exit.

  PYTHONPATH=$TVA/sandbox/harness harbor run -p tasks/tva3-claim-<kernel> -a cc_agent:ClaudeCodeClaim \\
      -m anthropic/<model-id> -e docker

Harbor's agent runs `claude --print` once. When that run ends on an error (a request that failed after Claude
Code's retries, or a crash) rather than with the agent's own last turn, this agent resumes the same session
(`claude --resume`), at most RESUMES times. A run that ends normally is not resumed: the Stop hook has already
decided that the prover may stop. Each run's exit is logged in /logs/agent/cc-runs.txt; the transcript stays
/logs/agent/claude-code.txt, the resumed runs appended to it.

A fresh session: when the Stop hook let a run end with the marker /tmp/.tva-fresh.json (`tva-check`, TVA_STOP_FRESH:
a prover that keeps stopping with the proof unchanged and time left), this agent starts a new session (no
`--resume`: none of the old context) on the same files, with FRESH as its prompt, at most FRESH_MAX times.
"""
import re
import shlex

from harbor.agents.installed.claude_code import ClaudeCode
from harbor.environments.base import BaseEnvironment

RESUMES = 3
FRESH_MAX = 3
FRESH = ("A previous session worked on this task and ended without finishing: it kept stopping while time was left. "
         "You are a new session on the same files, and the work is yours now. Its proof so far is in /app/claim "
         "(`Proof.lean` and `Proof/`), its plan in /tmp/plan.md. Use the plan for what is proved and where each lemma "
         "is; its judgements that something is too large, blocked or impossible in the time left were never tested, "
         "and earlier provers have closed proofs in their last hour: check them yourself. Read /instruction.md (the "
         "task) and /tmp/plan.md, run `/usr/local/bin/tva-check check /app/claim` to see what fails, then take the "
         "smallest open `sorry` first: split it into stated lemmas, hand independent ones to `lean-fixer` subagents, "
         "and when a file takes minutes to build, split that file first. ")
CONTINUE = ("The run stopped on an error (see above). Continue the task where you left off: run "
            "`/usr/local/bin/tva-check check /app/claim` first.")
# Harbor's run line: `... printf "%s" "$VAR" | claude --verbose --output-format=stream-json FLAGS--print 2>&1 | tee LOG`
RUN = re.compile(r'\| (claude --verbose --output-format=stream-json .*?)--print 2>&1 \| tee (\S+)\s*$', re.S)

LOOP = r"""
rc=${{PIPESTATUS[1]:-$?}}
echo "claude run 1 exit $rc $(date -u +%H:%M:%S)" >> /logs/agent/cc-runs.txt
fresh=0
for n in $(seq 2 {last}); do
  if [ -f /tmp/.tva-fresh.json ] && [ $fresh -lt {fresh_max} ]; then
    mv /tmp/.tva-fresh.json /tmp/.tva-fresh-$n.json
    fresh=$((fresh + 1))
    printf '%s' {fresh}"$(/usr/local/bin/tva-check time)" | {claude}--print 2>&1 | tee -a {log}
    rc=${{PIPESTATUS[1]}}
    echo "claude run $n (fresh session $fresh) exit $rc $(date -u +%H:%M:%S)" >> /logs/agent/cc-runs.txt
    continue
  fi
  last=$(grep '"type":"result"' {log} | tail -1)
  case "$last" in *'"is_error":false'*) break;; esac
  sid=$(grep -o '"session_id":"[^"]*"' {log} | tail -1 | cut -d'"' -f4)
  [ -n "$sid" ] || break
  printf '%s' {cont} | {claude}--resume "$sid" --print 2>&1 | tee -a {log}
  rc=${{PIPESTATUS[1]}}
  echo "claude run $n exit $rc $(date -u +%H:%M:%S)" >> /logs/agent/cc-runs.txt
done
true
"""


class ClaudeCodeClaim(ClaudeCode):
    """Harbor's Claude Code agent with a resume after an error exit, for TVA's claim tasks."""

    @staticmethod
    def name() -> str:
        return "tva3-claim-claude-code"

    async def exec_as_agent(self, environment: BaseEnvironment, command: str, *args, **kwargs):
        m = RUN.search(command)
        if m and "--resume" not in m.group(1) and "--continue" not in m.group(1):
            claude, log = m.group(1), m.group(2)
            command = command + LOOP.format(last=RESUMES + FRESH_MAX + 1, log=log, cont=shlex.quote(CONTINUE), claude=claude,
                                            fresh=shlex.quote(FRESH), fresh_max=FRESH_MAX)
        return await super().exec_as_agent(environment, command, *args, **kwargs)
