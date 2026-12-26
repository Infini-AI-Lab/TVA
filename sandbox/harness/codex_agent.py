"""Harbor agent for a claim task with the Codex harness (make_task.py --harness codex-ds): Harbor's `codex` agent,
with the model behind the credit meter, the harness's hooks, and a resume after an error exit.

  OPENAI_BASE_URL=http://meter:8080/<label>/v1 OPENAI_API_KEY=<meter client key> \\
  PYTHONPATH=$TVA/sandbox/harness harbor run -p tasks/tva3-claim-<kernel> -a codex_agent:CodexClaim \\
      -m deepseek-v4.1-flash-1017 -e docker

The config Harbor uploads to $CODEX_HOME/config.toml names one model provider, `meter`, at OPENAI_BASE_URL
(Responses API, no WebSocket: the meter is plain HTTP), the model catalog /etc/codex/models.json (the image's:
the model's context window, its tools, e.g. `apply_patch`), high reasoning effort, no web search, and the
team tools (multi_agent_v2: spawn_agent, wait_agent, followup_task, ...) with at most MAX_SUBAGENTS subagents at once, none of which starts
its own. The harness itself (/AGENTS.md, /.agents/skills) is in the image, at the root, where every Codex process
finds it. The hooks are the image's /etc/codex/hooks.json (`tva-check hook ...`); Codex runs
them with --dangerously-bypass-hook-trust (no one is there to trust them interactively).

When `codex exec` ends on an error (a request that failed after Codex's retries, a crash) rather than with a
completed turn, this agent resumes the same session (`codex exec resume --last`), at most RESUMES times, while at
least MIN_LEFT seconds of the agent's time are left. A run that ends normally is not resumed: the Stop hook has
already decided that the prover may stop. Each run's exit is logged in /logs/agent/codex-runs.txt.
"""
import re
import shlex

from harbor.agents.installed.codex import Codex
from harbor.environments.base import BaseEnvironment

RESUMES = 5
MAX_SUBAGENTS = 3
MIN_LEFT = 300
CONTINUE = ("The run stopped on an error. Continue the task where you left off: read /tmp/plan.md, then run "
            "`/usr/local/bin/tva-check check /app/claim` to see what fails.")
# Harbor's run line: `... codex exec --dangerously-bypass-approvals-and-sandbox ... -- '<instruction>' 2>&1
# </dev/null | tee /logs/agent/codex.txt`
RUN = re.compile(r"(codex exec )(--dangerously-bypass-approvals-and-sandbox .*?)-- (.*?) 2>&1 </dev/null \| tee (\S+)\s*$", re.S)

LOOP = r"""
rc=${{PIPESTATUS[0]:-$?}}
echo "codex run 1 exit $rc $(date -u +%H:%M:%S)" >> /logs/agent/codex-runs.txt
for n in $(seq 2 {last}); do
  last=$(grep -E '"type":"(turn\.completed|turn\.failed|error)"' {log} | tail -1)
  case "$last" in *'"type":"turn.completed"'*) break;; esac
  left=$(python3 -I -c 'import json,time; c=json.load(open("/tmp/.tva-check-clock.json")); print(int(c["start"]+c["limit"]-time.time()))' 2>/dev/null || echo 0)
  [ "${{left:-0}}" -ge {min_left} ] || break
  codex exec resume --last --dangerously-bypass-hook-trust {flags}-- {cont} 2>&1 </dev/null | tee -a {log}
  rc=${{PIPESTATUS[0]}}
  echo "codex run $n (resume) exit $rc $(date -u +%H:%M:%S)" >> /logs/agent/codex-runs.txt
done
true
"""


class CodexClaim(Codex):
    """Harbor's Codex agent for TVA's claim tasks: meter provider, DeepSeek catalog, hooks, resume after errors."""

    @staticmethod
    def name() -> str:
        return "tva3-claim-codex"

    def _build_effective_config(self, openai_base_url=None):
        config = super()._build_effective_config(None)
        config.update({
            "model_provider": "meter",
            "model_reasoning_effort": "high",
            "model_catalog_json": "/etc/codex/models.json",
            "web_search": "disabled",
            "project_doc_max_bytes": 65536,
            "project_root_markers": [".tva-root"],  # the image's /.tva-root: / is the project root, so every Codex
            # process (subagents too, whatever their directory) reads /AGENTS.md and /.agents/skills
            # subagents: Codex's team tools (multi_agent_v2: spawn_agent, wait_agent, followup_task, ...; the v1
            # tools are not offered to a model of a custom catalog), MAX_SUBAGENTS at once besides the prover, and
            # none of their own (max_depth 1)
            "features": {**config.get("features", {}), "goals": False, "multi_agent_v2": True},
            "agents": {"max_threads": MAX_SUBAGENTS, "max_depth": 1},
            "model_providers": {"meter": {"name": "meter", "base_url": openai_base_url or "http://meter:8080/prover/v1",
                                          "env_key": "OPENAI_API_KEY", "wire_api": "responses",
                                          "supports_websockets": False}},
        })
        return config

    async def exec_as_agent(self, environment: BaseEnvironment, command: str, *args, **kwargs):
        m = RUN.search(command)
        if m:
            flags, log = m.group(2), m.group(4)
            command = command[:m.start(1)] + m.group(1) + "--dangerously-bypass-hook-trust " + command[m.end(1):]
            command = command + LOOP.format(last=RESUMES + 1, log=log, min_left=MIN_LEFT, flags=flags,
                                            cont=shlex.quote(CONTINUE))
        return await super().exec_as_agent(environment, command, *args, **kwargs)
