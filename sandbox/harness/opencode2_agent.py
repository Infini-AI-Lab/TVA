"""Harbor agent for a claim task with the OpenCode 2 harness (make_task.py --harness opencode2-ds): OpenCode 2.6.7
(preinstalled in the sealed image) on the model behind the credit meter, held by tva-check's stop policy. The port of
opencode_agent.py (OpenCode 1.19.6): the V2 config (`providers`, ordered `permissions`, `experimental.subagent_depth`),
`opencode run --standalone` (a private server per run, never a background service), background subagents.

  TVA_OC_BASE_URL=http://meter:8080/<label>/v1 TVA_OC_API_KEY=<meter client key> \\
  PYTHONPATH=$TVA/sandbox/harness harbor run -p tasks/tva3-claim-<kernel> -a opencode2_agent:OpenCode2Claim \\
      -m meter/deepseek-v4.1-flash -e docker

In OpenCode 2 subagents run in the background: `opencode run` returns only when the prover's turn has ended and every
subagent is idle (a subagent's report wakes the prover in between).

The image holds the harness, root's and read-only: ~/.config/opencode/AGENTS.md and ~/.config/opencode/skills/ of
the user `prover` (OpenCode's global rules and skills: every OpenCode agent loads them, subagents included). This
agent writes the run's config to /tmp/opencode.json (OPENCODE_CONFIG): one provider, `meter`, an OpenAI-compatible
endpoint at TVA_OC_BASE_URL with the meter's client key; the model's entry (its context window, reasoning in
`reasoning_content`, high effort), so OpenCode fetches no model list; every permission allowed except the web,
questions, code mode and OpenCode's own session, automation and worktree tools; subagents without subagents of their
own (subagent_depth 1).

OpenCode has no Stop hook, so this agent plays it: after each `opencode run` ends, it asks `tva-check hook stop`
(the same policy as the other harnesses: TVA_STOP_* in the image's environment); while the check fails and the
policy holds the prover, it continues the same session (`opencode run --continue`) with the hook's reason as the
message. A run that made no model step (the endpoint failed) counts as a failure: after FAILS of them in a row the
agent stops. Each run's exit is logged in /logs/agent/opencode-runs.txt; OpenCode's events (JSON lines) go to
/logs/agent/opencode.txt and its sessions to /logs/agent/opencode/.
"""
import json
import os
import shlex

from harbor.agents.installed.opencode import OpenCode
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

MAX_SUBAGENTS = 3
MIN_LEFT = 300
FAILS = 8
# The prover's whole process tree (OpenCode, its shells, lake, lean) runs without transparent huge pages:
# prctl(PR_SET_THP_DISABLE) is inherited across fork and exec and needs no privilege. On a host whose memory is
# nearly full and fragmented, a THP page fault goes into direct compaction and reclaim, and Lean builds stalled
# there (kernel "soft lockup - CPU stuck for 22-52 s", 2026-12-24); with THP off they take ordinary pages.
NO_THP = ("python3 -I -c 'import ctypes, os, sys; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0); "
          "os.execvp(\"bash\", [\"bash\", sys.argv[1]])' /tmp/tva-agent.sh")


def config(base_url, api_key, model, context, output, reasoning_field="reasoning_content"):
    deny = ["webfetch", "websearch", "question", "execute", "automation_*", "opencode_*"]
    return {
        "$schema": "https://opencode.ai/config.json",
        "autoupdate": False,
        "share": "disabled",
        "snapshots": False,
        "providers": {"meter": {
            "name": "meter", "package": "@opencode/ai/providers/openai-compatible",
            "settings": {"baseURL": base_url, "apiKey": api_key},
            # DeepSeek's reasoning comes in `reasoning_content` and must be sent back with each assistant message
            # (a vLLM server's comes in `reasoning`: TVA_OC_REASONING_FIELD), and the output limit as `max_tokens`
            # (OpenCode 2 sends `max_completion_tokens` otherwise)
            "compatibility": {"reasoningField": reasoning_field, "maxTokensField": "max_tokens"},
            "models": {model: {
                "name": model,
                "limit": {"context": context, "output": output},
                "settings": {"reasoningEffort": "high"}}}}},
        "enabled_providers": ["meter"],
        "model": f"meter/{model}",
        "small_model": f"meter/{model}",
        "permissions": [{"action": "*", "resource": "*", "effect": "allow"}]
                       + [{"action": a, "resource": "*", "effect": "deny"} for a in deny],
        "experimental": {"subagent_depth": 1},
    }


SCRIPT = r"""
set -o pipefail
cd /app
log=/logs/agent/opencode.txt
runs=/logs/agent/opencode-runs.txt
echo "$(grep THP_enabled /proc/self/status) $(date -u +%H:%M:%S)" >> $runs
steps() {{ grep -c '"type":"step_finish"' $log 2>/dev/null || echo 0; }}
ctx=$(echo '{{"source":"startup","session_id":"opencode"}}' | /usr/local/bin/tva-check hook session-start \
  | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["hookSpecificOutput"]["additionalContext"])')
before=$(steps)
opencode run --standalone --format json --thinking --auto -m {model} --title tva-claim -- "$(printf '%s\n\n%s' {instruction} "$ctx")" \
  2>&1 </dev/null | tee -a $log
echo "opencode run 1 exit ${{PIPESTATUS[0]}} steps $(( $(steps) - before )) $(date -u +%H:%M:%S)" >> $runs
fails=0; [ $(( $(steps) - before )) -gt 0 ] || fails=1
n=1
while :; do
  if [ $fails -ge {fails} ]; then echo "stop: $fails runs in a row without a model step" >> $runs; break; fi
  r=$(echo '{{"session_id":"opencode"}}' | /usr/local/bin/tva-check hook stop)
  if [ -z "$r" ]; then echo "stop allowed $(date -u +%H:%M:%S)" >> $runs; break; fi
  left=$(python3 -I -c 'import json,time; c=json.load(open("/tmp/.tva-check-clock.json")); print(int(c["start"]+c["limit"]-time.time()))' 2>/dev/null || echo 0)
  if [ "${{left:-0}}" -lt {min_left} ]; then echo "stop: ${{left}}s left" >> $runs; break; fi
  [ $fails -gt 0 ] && sleep $(( fails * 60 ))
  reason=$(printf '%s' "$r" | python3 -I -c 'import json,sys; print(json.load(sys.stdin).get("reason",""))')
  n=$((n + 1)); before=$(steps)
  opencode run --standalone --format json --thinking --auto -m {model} --continue -- "$reason" 2>&1 </dev/null | tee -a $log
  rc=${{PIPESTATUS[0]}}; got=$(( $(steps) - before ))
  echo "opencode run $n (continue) exit $rc steps $got $(date -u +%H:%M:%S)" >> $runs
  if [ $got -gt 0 ]; then fails=0; else fails=$((fails + 1)); fi
done
true
"""


class OpenCode2Claim(OpenCode):
    """Harbor's OpenCode agent for TVA's claim tasks: preinstalled OpenCode 2, the meter provider, the stop policy."""

    @staticmethod
    def name() -> str:
        return "tva3-claim-opencode2"

    def get_version_command(self) -> str | None:
        return "opencode --version"

    async def install(self, environment: BaseEnvironment) -> None:
        # the image is sealed (its one way out is the meter): OpenCode is in the image already
        await self.exec_as_agent(environment, command="opencode --version")

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        self._instruction = instruction
        provider, model = self.model_name.split("/", 1)
        assert provider == "meter", "run with -m meter/<model>"
        cfg = config(os.environ["TVA_OC_BASE_URL"], os.environ["TVA_OC_API_KEY"], model,
                     int(os.environ.get("TVA_OC_CONTEXT", "500000")), int(os.environ.get("TVA_OC_OUTPUT", "65536")),
                     os.environ.get("TVA_OC_REASONING_FIELD", "reasoning_content"))
        env = {
            "OPENCODE_CONFIG": "/tmp/opencode.json",
            "OPENCODE_DISABLE_MODELS_FETCH": "1", "OPENCODE_DISABLE_AUTOUPDATE": "1",
            "OPENCODE_DISABLE_CLAUDE_CODE": "1", "OPENCODE_DISABLE_LSP_DOWNLOAD": "1",
            "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1",
            "OPENCODE_FAKE_VCS": "git",
            "XDG_DATA_HOME": "/logs/agent/opencode/xdg-data", "XDG_STATE_HOME": "/logs/agent/opencode/xdg-state",
            "XDG_CACHE_HOME": "/tmp/opencode-cache",
        }
        # the harness plugin's settings (claim/opencode/plugin/tva.js: subagent time boxes, skeleton check-ins), when
        # the run sets them; the plugin's defaults otherwise
        env.update({k: v for k, v in os.environ.items()
                    if k.startswith(("TVA_SUBAGENT_", "TVA_FILE_", "TVA_DECL_")) or k == "TVA_SKELETON_CHECKINS"})
        await self.exec_as_agent(environment, env=env, command=(
            f"umask 077 && printf '%s' {shlex.quote(json.dumps(cfg))} > /tmp/opencode.json"))
        script = SCRIPT.format(model=shlex.quote(self.model_name), instruction=shlex.quote(instruction), fails=FAILS,
                               min_left=MIN_LEFT)
        await self.exec_as_agent(environment, env=env, command=(
            f"printf '%s' {shlex.quote(script)} > /tmp/tva-agent.sh && {NO_THP}"))
