// TVA's OpenCode harness plugin (make_task.py --harness opencode-ds installs it as
// ~prover/.config/opencode/plugin/tva.js; OpenCode loads it once per process and it sees every session: the prover's
// and its subagents').
//
// What the first DeepSeek runs showed (tva-runs/oc-bench/analysis/HARNESS-PLAN.md) and what this plugin does about it:
//  - The prover waited inside `task` calls for most of its time, behind one subagent with no time limit, and learned
//    late that a statement it delegated was false. -> Every subagent gets a time box (TIMEBOX in its brief; default
//    40 min): warned 10 min before, told to report at the end, and its session aborted GRACE min after.
//  - The prover had no clock: time reminders fire after a tool call, and the prover makes none while it waits, so
//    they went to subagents. -> Reminders go to the prover only, and every `task` result carries the time used/left.
//  - Compaction carried the prover's plan into subagents, which then took the whole claim as their goal, edited
//    /tmp/plan.md and started nested provers. -> A subagent's compaction carries its own brief; a subagent may not
//    write /tmp/plan.md, run `tva-check check|grade` or start `opencode`.
//  - Skeletons came late or never. -> Check-ins at 60 and 120 min (and at the first delegation) on Proof.lean and
//    `main`.
//  - Hygiene failures (a notation word in a comment) were found only at the end. -> After each write to a proof file,
//    the grader's hygiene rules (sorry aside) on that file.
// Kept from before: the note after a `lake build` that did not complete, the note on slow checks, the plan in the
// prover's compaction. The plugin adds text to tool results and compactions, refuses the few tool calls above (with
// the reason as the tool's error), and aborts a subagent past its time box; it never changes a tool's input otherwise,
// except that it appends the standard footer to each `task` brief.
import { spawnSync } from "child_process"
import fs from "fs"

const PLAN = "/tmp/plan.md"
const CHECK = "/usr/local/bin/tva-check check /app/claim"
const CLOCK = "/tmp/.tva-check-clock.json"
const LOG = "/tmp/.tva-harness.log"
const MIN = 60000
const BOX_DEFAULT = Number(process.env.TVA_SUBAGENT_BOX_MIN || 40)
const BOX_MAX = Number(process.env.TVA_SUBAGENT_BOX_MAX || 90)
const BOX_FLOOR = Number(process.env.TVA_SUBAGENT_BOX_FLOOR || 5)
const GRACE = Number(process.env.TVA_SUBAGENT_GRACE_MIN || 10)
const RESUME_MAX = Number(process.env.TVA_SUBAGENT_RESUME_MAX || 45) // a resumed subagent's box: at most this
const FILE_MAX = Number(process.env.TVA_FILE_MAX_LINES || 1500) // a proof file longer than this gets the split note
const DECL_MAX = Number(process.env.TVA_DECL_MAX_LINES || 600) // a declaration longer than this gets the split note
const SIZE_STEP = 300 // after a size note, the next one for that file only when it grew this many lines more
const CHECKINS = (process.env.TVA_SKELETON_CHECKINS || "60,120").split(",").map(Number).filter((x) => x > 0)
const SLOW_MS = 150000 // a check slower than this gets the note on splitting files (at most once per SLOW_EVERY_MS)
const SLOW_EVERY_MS = 30 * MIN
const FOOTER_TAG = "[harness footer]"

const commands = new Map() // callID -> {cmd, t0}: a bash command and when it started
const taskCalls = new Map() // callID -> {t0}: a `task` call of the prover
const sessions = new Map() // sessionID -> {parent, created}
const children = new Map() // subagent sessionID -> {start, box, warned, aborted, brief, idle}
const resumes = new Map() // subagent sessionID -> {at, box}: a `task` call that resumes it (task_id)
let rootID = null
const rootNotes = [] // notes for the prover's next tool result (a subagent stopped at its time box)
let slowToldAt = 0
const checkinsDone = new Set()
let firstTaskSeen = false
const sizeNoted = new Map() // proof file -> its line count at the last size note

function log(msg) {
  try {
    fs.appendFileSync(LOG, new Date().toISOString() + " " + msg + "\n")
  } catch {}
}

function clock() {
  try {
    const c = JSON.parse(fs.readFileSync(CLOCK, "utf8"))
    const used = Date.now() / 1000 - c.start
    return { used, left: c.limit - used, limit: c.limit }
  } catch {
    return null
  }
}

function hm(s) {
  s = Math.max(0, Math.round(s))
  return Math.floor(s / 3600) + " h " + String(Math.floor((s % 3600) / 60)).padStart(2, "0") + " min"
}

function timeText() {
  const c = clock()
  return c ? "Time: " + hm(c.used) + " used, " + hm(c.left) + " left." : ""
}

async function info(client, id) {
  if (sessions.has(id)) return sessions.get(id)
  let s = { parent: undefined, created: Date.now(), title: "" }
  try {
    const r = await client.session.get({ path: { id } })
    if (r && r.data) s = { parent: r.data.parentID, created: (r.data.time && r.data.time.created) || Date.now(), title: r.data.title || "" }
  } catch (e) {
    log("session.get failed: " + e)
  }
  sessions.set(id, s)
  if (!s.parent && !rootID) rootID = id
  return s
}

function boxOf(text) {
  const m = /TIMEBOX:\s*(\d+)/.exec(text || "")
  return m ? Math.max(BOX_FLOOR, Math.min(BOX_MAX, Number(m[1]))) : BOX_DEFAULT
}

async function child(client, id) {
  // the state of a subagent session: when its current work began (its creation, or the last resume), its time box,
  // and its brief (the first user message), read once
  let c = children.get(id)
  if (!c) {
    const s = await info(client, id)
    let brief = ""
    try {
      const r = await client.session.messages({ path: { id } })
      const first = ((r && r.data) || []).find((m) => m.info && m.info.role === "user")
      if (first) brief = (first.parts || []).filter((p) => p.type === "text").map((p) => p.text).join("\n")
    } catch (e) {
      log("session.messages failed: " + e)
    }
    c = { start: s.created, box: boxOf(brief), warned: false, aborted: false, brief, idle: false }
    children.set(id, c)
  }
  const r = resumes.get(id)
  if (r && r.at > c.start) {
    Object.assign(c, { start: r.at, box: r.box, warned: false, aborted: false, idle: false })
  }
  return c
}

function postTool() {
  const r = spawnSync("/usr/local/bin/tva-check", ["hook", "post-tool"], { input: "{}", encoding: "utf8", timeout: 20000 })
  if (r.status !== 0 || !r.stdout || !r.stdout.trim()) return null
  try {
    return JSON.parse(r.stdout).hookSpecificOutput.additionalContext
  } catch {
    return null
  }
}

function foreground(cmd) {
  // a build the command waits for: not one started in the background (`... &`, setsid, nohup)
  return /\blake\s+build\b/.test(cmd) && !/&\s*($|;|\n|echo|disown)/.test(cmd) && !/\b(setsid|nohup)\b/.test(cmd)
}

function proofFiles() {
  const out = []
  const walk = (d) => {
    let es = []
    try {
      es = fs.readdirSync(d, { withFileTypes: true })
    } catch {
      return
    }
    for (const e of es) {
      const p = d + "/" + e.name
      if (e.isDirectory()) walk(p)
      else if (e.name.endsWith(".lean")) out.push(p)
    }
  }
  if (fs.existsSync("/app/claim/Proof.lean")) out.push("/app/claim/Proof.lean")
  walk("/app/claim/Proof")
  return out
}

function skeleton() {
  // what the workspace holds: the root file, whether it states main/refute, the sorry count per file
  let root = ""
  try {
    root = fs.readFileSync("/app/claim/Proof.lean", "utf8")
  } catch {}
  const states = /\btheorem\s+(main|refute)\b/.test(root)
  const sorries = []
  for (const f of proofFiles()) {
    let t = ""
    try {
      t = fs.readFileSync(f, "utf8")
    } catch {}
    const n = (t.match(/\bsorry\b/g) || []).length
    if (n) sorries.push([f.replace("/app/claim/", ""), n])
  }
  return { exists: !!root, states, sorries, files: proofFiles().length }
}

function skeletonNote(why) {
  const s = skeleton()
  if (!s.exists || !s.states)
    return why + ": /app/claim/Proof.lean " + (s.exists ? "does not state `main` (or `refute`)" : "does not exist") +
      " yet (" + s.files + " proof files). Write it now: `theorem main : claim.Holds` proved from the lemmas of your " +
      "plan, each stated with `sorry`, and build it (`lake build Proof`). A `main` that builds tells you what is " +
      "left; a proof without Proof.lean scores 0 however much of it is done. Delegate lemmas after that."
  const total = s.sorries.reduce((a, [, n]) => a + n, 0)
  const top = s.sorries.sort((a, b) => b[1] - a[1]).slice(0, 6).map(([f, n]) => f + " " + n).join(", ")
  return why + ": Proof.lean states the answer theorem; " + (total ? total + " `sorry` left (" + top + ")" : "no `sorry` in the proof files") +
    ". Run `" + CHECK + " > /tmp/check.log 2>&1 &` when the build passes; only the check says what is left."
}

function writtenSince(t0) {
  // proof and scratch files changed since t0 (ms), newest first: what a subagent left behind
  const r = spawnSync("bash", ["-c", "find /app/claim/Proof.lean /app/claim/Proof /tmp/try /tmp/sub -type f -newermt @" +
    Math.floor(t0 / 1000) + " -printf '%T@ %s %p\\n' 2>/dev/null | sort -rn | head -12"], { encoding: "utf8", timeout: 10000 })
  return (r.stdout || "").trim().split("\n").filter(Boolean).map((l) => {
    const [, size, p] = l.split(" ")
    return p + " (" + size + " bytes)"
  })
}

function hygieneNote(file) {
  if (!/^\/app\/claim\/Proof(\.lean$|\/)/.test(file || "")) return null
  const r = spawnSync("/usr/local/bin/tva-check", ["hygiene", "--no-sorry", file], { encoding: "utf8", timeout: 20000 })
  if (r.status !== 1 || !r.stdout || !r.stdout.trim()) return null
  return "The grader rejects these lines of " + file + " (its hygiene rules apply to comments too; reword or remove " +
    "them now):\n" + r.stdout.trim().split("\n").slice(0, 12).join("\n")
}

function sizeNote(file) {
  // a proof file past FILE_MAX lines, or with a declaration past DECL_MAX lines: in the pilot runs the last `sorry`s
  // left sat in 600-1,800-line theorems inside 1,800-3,500-line modules, each edit re-checking all of it
  if (!/^\/app\/claim\/Proof(\.lean$|\/.*\.lean$)/.test(file || "")) return null
  let lines
  try {
    lines = fs.readFileSync(file, "utf8").split("\n")
  } catch {
    return null
  }
  const n = lines.length
  let big = null
  let cur = null
  const head = /^(?:@\[[^\]]*\]\s*)?(?:(?:private|protected|noncomputable|nonrec)\s+)*(theorem|lemma|def|abbrev|instance|example|structure)\s+([^\s:({\[]+)?/
  const close = (end) => {
    // a declaration ends at its last code line: blank lines, comments and the next docstring do not count
    if (!cur) return
    let e = end
    while (e > cur.at + 1 && /^\s*($|--|\/-|-\/|\*)/.test(lines[e - 1])) e--
    if (e - cur.at > (big ? big.len : DECL_MAX)) big = { name: cur.name, at: cur.at + 1, len: e - cur.at }
  }
  for (let i = 0; i < n; i++) {
    const m = head.exec(lines[i])
    if (m || /^(end|namespace|section)\b/.test(lines[i])) {
      close(i)
      cur = m ? { name: m[2] || m[1], at: i } : null
    }
  }
  close(n)
  if (n <= FILE_MAX && !big) return null
  const last = sizeNoted.get(file)
  if (last !== undefined && n < last + SIZE_STEP) return null
  sizeNoted.set(file, n)
  const parts = []
  if (n > FILE_MAX) parts.push(file + " has " + n + " lines")
  if (big) parts.push("`" + big.name + "` (line " + big.at + ") is " + big.len + " lines long")
  return parts.join("; ") + ". Split it now, before adding more: modules of a few hundred lines under /app/claim/Proof/ " +
    "(each importing the one before), and a long proof into lemmas of at most ~" + DECL_MAX + " lines, one per step " +
    "or case, each stated with exactly the facts it needs. Each edit re-checks the whole declaration and module, so a " +
    "huge one makes every fix slow; and a goal deep inside it is hard to see and to hand to a subagent."
}

function footer(box) {
  return "\n\n" + FOOTER_TAG + "\nTIMEBOX: " + box + " minutes. The harness warns you 10 minutes before the end and " +
    "stops your session " + GRACE + " minutes after it.\n" +
    "- Work only in the files this brief names; keep your notes in /tmp/sub/<a short name>.md (what is proved, what " +
    "is open, the exact goals left), so that your work is not lost if your session ends early.\n" +
    "- First check that each statement you are given is true: evaluate it at the claim's extreme cases (largest " +
    "sizes, zero lengths, empty or fully masked tiles, worst-case rounding), in Python if it is numeric. If one is " +
    "false, stop at once and report it with the counterexample and a corrected statement: the prover waits for that.\n" +
    "- Never edit /tmp/plan.md (the prover's), never run `tva-check check` or `tva-check grade`, never start `opencode`.\n" +
    "- End with a short report: each lemma and whether its module builds (quote the build's last line), the exact " +
    "goals left (file:line), and any statement you found false."
}

function refuse(msg) {
  log("refused: " + msg)
  throw new Error("[harness] " + msg)
}

export const TvaHarness = async ({ client }) => {
  // a subagent past its time box and grace is aborted, even inside a long tool call or a long reasoning step
  const timer = setInterval(async () => {
    try {
      if (rootID) {
        const r = await client.session.children({ path: { id: rootID } })
        for (const s of (r && r.data) || []) await child(client, s.id)
      }
      for (const [id, c] of children) {
        if (c.aborted || c.idle) continue
        if (Date.now() - c.start > (c.box + GRACE) * MIN) {
          c.aborted = true
          const mins = Math.round((Date.now() - c.start) / MIN)
          log("abort " + id + " after " + mins + " min (box " + c.box + ")")
          const files = writtenSince(c.start)
          const title = (sessions.get(id) || {}).title || id
          rootNotes.push("The subagent \"" + title + "\" (task_id " + id + ") was stopped after " + mins + " min, past its " +
            "time box of " + c.box + " min: its `task` result reads `Task cancelled`. Its notes are in /tmp/sub/; files " +
            "written since it started: " + (files.length ? "\n" + files.join("\n") : "none") + "\nBuild them to see " +
            "their state, then decide: resume it with its task_id and a narrower brief, split its lemma, or restate it.")
          await client.session.abort({ path: { id } })
        }
      }
    } catch (e) {
      log("timer: " + e)
    }
  }, MIN)
  if (timer.unref) timer.unref()

  return {
    event: async ({ event }) => {
      try {
        if (event && event.type === "session.idle" && event.properties && children.has(event.properties.sessionID))
          children.get(event.properties.sessionID).idle = true
      } catch {}
    },

    "tool.execute.before": async (input, output) => {
      const s = await info(client, input.sessionID)
      const sub = !!s.parent
      const args = (output && output.args) || {}
      if (input.tool === "bash" && typeof args.command === "string") {
        const cmd = args.command
        commands.set(input.callID, { cmd, t0: Date.now() })
        if (/(^|[;&|(`]\s*|\b(exec|nohup|setsid|timeout\s+\S+)\s+)opencode(\s|$)/m.test(cmd))
          refuse("Starting `opencode` from a shell is not allowed: a second prover works on the same files as you. " +
            (sub ? "Do your brief's work yourself and report." : "Delegate with the `task` tool (at most 3 at once)."))
        if (sub && /\btva-check\s+(check|grade)\b/.test(cmd))
          refuse("Only the prover runs `tva-check check` and `grade`. Build your own module (`lake build Proof.X`) " +
            "and end with your report.")
        if (sub && /(>>?|\btee\b(\s+-a)?)\s*\/tmp\/plan\.md\b/.test(cmd))
          refuse("/tmp/plan.md is the prover's plan. Keep your notes in /tmp/sub/<a short name>.md.")
      }
      if (sub && (input.tool === "write" || input.tool === "edit") && /^\/tmp\/plan\.md$/.test(args.filePath || ""))
        refuse("/tmp/plan.md is the prover's plan. Keep your notes in /tmp/sub/<a short name>.md.")
      if (!sub && input.tool === "task") {
        taskCalls.set(input.callID, { t0: Date.now() })
        const c = clock()
        let box = boxOf(args.prompt)
        if (c) box = Math.max(BOX_FLOOR, Math.min(box, Math.floor(c.left / 60) - 10))
        if (typeof args.prompt === "string" && !args.prompt.includes(FOOTER_TAG)) args.prompt += footer(box)
        if (args.task_id) {
          // a resume gets a short box: resumed subagents with 75-90 min boxes held the prover for hours
          box = Math.min(box, RESUME_MAX)
          if (typeof args.prompt === "string") args.prompt = args.prompt.replace(/(\nTIMEBOX: )\d+( minutes\.)/, "$1" + box + "$2")
          resumes.set(args.task_id, { at: Date.now(), box })
        }
      }
    },

    "tool.execute.after": async (input, output) => {
      if (!output || typeof output.output !== "string") return
      const s = await info(client, input.sessionID)
      const sub = !!s.parent
      const notes = []
      const rec = commands.get(input.callID)
      commands.delete(input.callID)
      const cmd = rec && rec.cmd
      const took = rec ? Date.now() - rec.t0 : 0
      if (cmd && foreground(cmd) && !output.output.includes("Build completed successfully"))
        notes.push("This `lake build` output does not show `Build completed successfully`, so the build failed or " +
          "its end was cut off (never pipe a build through `head`). Treat the module as not building until a " +
          "build prints that line: read the errors with `grep -E -A8 '^error' LOG | head -60` on the full log.")
      if (cmd && /\b(lake\s+(build|env\s+lean)|lean-check)\b/.test(cmd) && took > SLOW_MS && Date.now() - slowToldAt > SLOW_EVERY_MS) {
        slowToldAt = Date.now()
        notes.push("This Lean check took " + Math.round(took / MIN) + " min, and every fix waits for it. Split the " +
          "file into modules of a few hundred lines under /app/claim/Proof/ (each importing the one before), so a " +
          "build re-checks only what changed; work on one lemma in a small /tmp/try file that imports the built " +
          "modules; find slow declarations with `set_option profiler true in`.")
      }
      if (input.tool === "write" || input.tool === "edit") {
        const f = (input.args && input.args.filePath) || ""
        const h = hygieneNote(f)
        if (h) notes.push(h)
        const z = sizeNote(f)
        if (z) notes.push(z)
      }
      if (sub) {
        const c = await child(client, input.sessionID)
        const used = (Date.now() - c.start) / MIN
        if (used >= c.box)
          notes.push("Your time box (" + c.box + " min) is over. Stop now: leave your files building (a `sorry` is " +
            "fine), then end your turn with the report (what is proved, the exact goals left with file:line, any " +
            "statement you found false). The prover can resume you with your task_id. Your session is stopped in " +
            Math.max(0, Math.round(c.box + GRACE - used)) + " min.")
        else if (used >= c.box - 10 && !c.warned) {
          c.warned = true
          notes.push("About " + Math.round(c.box - used) + " min are left in your time box (" + c.box + " min): finish " +
            "the current step, make your files build, update your notes in /tmp/sub/, and end with your report.")
        }
      } else {
        if (rootNotes.length) notes.push(...rootNotes.splice(0))
        const t = postTool()
        if (t)
          notes.push(t + " Run `" + CHECK + "` now (in the background, `> /tmp/check.log 2>&1 &`) and read its " +
            "[FAIL] lines: only that check says what is left, and your own notes may be wrong. Then update " + PLAN + ".")
        if (input.tool === "task") {
          const tc = taskCalls.get(input.callID)
          taskCalls.delete(input.callID)
          const mins = tc ? Math.round((Date.now() - tc.t0) / MIN) : null
          notes.push("This subagent call took " + (mins === null ? "?" : mins) + " min. " + timeText())
          const res = /<task_result>([\s\S]*?)(<\/task_result>|$)/.exec(output.output)
          const body = res ? res[1].trim() : output.output.trim()
          if (body.length < 200 || /state="(error|aborted)"/.test(output.output)) {
            const files = tc ? writtenSince(tc.t0) : []
            notes.push("This subagent's report is empty or cut short (it may have been stopped at its time box). Files " +
              "written since it started: " + (files.length ? "\n" + files.join("\n") : "none") + "\nRead its notes in " +
              "/tmp/sub/ and those files before deciding what is left; build them to see their state.")
          }
          if (!firstTaskSeen) {
            firstTaskSeen = true
            const sk = skeleton()
            if (!sk.exists || !sk.states) notes.push(skeletonNote("Before delegating more"))
          }
        }
        const c = clock()
        if (c)
          for (const m of CHECKINS)
            if (c.used >= m * 60 && !checkinsDone.has(m)) {
              checkinsDone.add(m)
              if (!notes.some((n) => n.startsWith("Before delegating more"))) notes.push(skeletonNote("Status at " + m + " min"))
            }
      }
      if (notes.length) output.output += "\n\n[harness] " + notes.join("\n\n[harness] ")
    },

    "experimental.session.compacting": async (input, output) => {
      if (!output || !Array.isArray(output.context)) return
      const s = await info(client, input.sessionID)
      if (s.parent) {
        const c = await child(client, input.sessionID)
        output.context.push("This session is a SUBAGENT of the prover, not the prover. Its goal is only its brief, " +
          "quoted below verbatim: carry the brief's exact statements, file names and time box into the summary, and " +
          "what of it is proved and what is left. Never take the whole claim (`claim.Holds`, `main`) as the goal, never " +
          "edit /tmp/plan.md, never run `tva-check check`/`grade` or start `opencode`; when the brief's work is done or " +
          "its time box is over, end with the report it asks for.\n\nTHE BRIEF:\n" +
          (c.brief.length > 12000 ? c.brief.slice(0, 12000) + "\n[... the brief is cut here]" : c.brief))
        return
      }
      let plan = ""
      try {
        plan = fs.readFileSync(PLAN, "utf8")
      } catch {}
      if (plan.length > 12000) plan = plan.slice(0, 12000) + "\n[... the rest of /tmp/plan.md is cut here: keep the plan short]"
      output.context.push(plan
        ? "The prover's plan (" + PLAN + ", kept by the prover; carry it into the summary, and say which lemmas are " +
          "proved, which are open, and which modules build):\n\n" + plan.trim()
        : "The prover keeps no plan yet: the summary should tell it to write " + PLAN + " (each lemma and its status).")
      output.context.push(timeText())
    },
  }
}
