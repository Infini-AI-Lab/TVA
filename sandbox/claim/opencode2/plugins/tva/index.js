// TVA's OpenCode 2 harness plugin (make_task.py --harness opencode2-ds installs it as
// ~prover/.config/opencode/plugins/tva/index.js; OpenCode 2 loads it once per process and it sees every session: the
// prover's and its subagents'). The port of claim/opencode/plugin/tva.js (OpenCode 1) to the V2 plugin API
// (default export {id, setup(ctx)}; ctx.tool.hook, ctx.session.hook, ctx.event.subscribe).
//
// OpenCode 2 runs subagents in the background: the `subagent` call returns at once with the child's sessionID, and
// its report arrives later in the prover's session as a message <background-result kind="subagent" ...>. So the
// prover keeps working while subagents work (in OpenCode 1 it waited inside `task` for most of its time). This plugin:
//  - gives every subagent a time box (TIMEBOX in its brief; default 40 min, a follow-up at most 45): a note 10 min
//    before the end, a note to report when it is over, and its session interrupted GRACE min after;
//  - appends the standard footer to each brief;
//  - annotates each report as the prover reads it (how long the subagent took, the files it wrote, the time used and
//    left; for an empty or cancelled report, the files to read instead);
//  - gives the prover tva-check's time reminders after its tool calls, check-ins on the skeleton at 60 and 120 min and at
//    the first delegation, and notes on a build that did not complete, a slow check, a proof file the grader's hygiene
//    rules reject, and a proof file or declaration too large;
//  - refuses a nested `opencode`, and a subagent's `tva-check check|grade` or writes to /tmp/plan.md;
//  - carries the prover's plan (a subagent: its own brief) into each compaction.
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
const RESUME_MAX = Number(process.env.TVA_SUBAGENT_RESUME_MAX || 45) // a follow-up's box: at most this
const FILE_MAX = Number(process.env.TVA_FILE_MAX_LINES || 1500) // a proof file longer than this gets the split note
const DECL_MAX = Number(process.env.TVA_DECL_MAX_LINES || 600) // a declaration longer than this gets the split note
const SIZE_STEP = 300 // after a size note, the next one for that file only when it grew this many lines more
const CHECKINS = (process.env.TVA_SKELETON_CHECKINS || "60,120").split(",").map(Number).filter((x) => x > 0)
// how many subagents the prover may run at once (named in the harness's notes), and the longest `sleep` the
// prover's shell commands may contain (0: no limit); a longer one is refused with a pointer to `lean-wait`
const SUB_MAX = Number(process.env.TVA_SUBAGENT_MAX || 3)
const SLEEP_MAX = Number(process.env.TVA_SLEEP_MAX || 0)
const SLOW_MS = 150000 // a check slower than this gets the note on splitting files (at most once per SLOW_EVERY_MS)
const SLOW_EVERY_MS = 30 * MIN
const FOOTER_TAG = "[harness footer]"
// the tools of this harness; OpenCode 2 also offers its own (e.g. `opencode_worktree_remove`, which a permission rule
// does not hide), refused here
const TOOLS = new Set(["shell", "read", "write", "edit", "patch", "glob", "grep", "skill", "subagent"])

const commands = new Map() // callID -> {cmd, t0}: a shell command and when it started
const pending = new Map() // callID -> {box, brief, t0, resume}: a `subagent` call of the prover, until it returns
const sessions = new Map() // sessionID -> {parent}
const children = new Map() // subagent sessionID -> {start, box, warned, aborted, done, brief, title}
const reports = new Map() // message id of a <background-result> -> the note shown with it (fixed once computed)
let rootID = null
const rootNotes = [] // notes for the prover's next tool result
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

async function info(ctx, id) {
  if (sessions.has(id)) return sessions.get(id)
  let s = { parent: undefined }
  try {
    const r = await ctx.session.get({ sessionID: id })
    if (r) s = { parent: r.parentID }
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
    "false, stop at once and report it with the counterexample and a corrected statement: the prover acts on it.\n" +
    "- Never edit /tmp/plan.md (the prover's), never run `tva-check check` or `tva-check grade`, never start `opencode`.\n" +
    "- End with a short report: each lemma and whether its module builds (quote the build's last line), the exact " +
    "goals left (file:line), and any statement you found false."
}

function refuse(msg) {
  log("refused: " + msg)
  throw new Error("[harness] " + msg)
}

function addNotes(event, notes) {
  if (!notes.length) return
  const text = "\n\n[harness] " + notes.join("\n\n[harness] ")
  const r = event.result
  if (r && Array.isArray(r.content)) r.content.push({ type: "text", text })
  else if (r && typeof r.content === "string") r.content += text
  else log("addNotes: no content to add to (" + event.tool + ")")
}

function reportNote(childID, body) {
  // the note shown with a subagent's report: computed once, when the prover first reads it
  const c = children.get(childID)
  const parts = []
  if (c) {
    const mins = Math.round((Date.now() - c.start) / MIN)
    parts.push("This subagent (" + (c.title || childID) + ") worked " + mins + " min" + (c.aborted ? ", and was stopped at its time box of " + c.box + " min" : "") + ".")
    const files = writtenSince(c.start)
    if (!body || body.trim().length < 200 || /state="(cancelled|error)"/.test(body))
      parts.push("Its report is empty or cut short. Files written since it started: " + (files.length ? "\n" + files.join("\n") : "none") +
        "\nRead its notes in /tmp/sub/ and those files before deciding what is left; build them to see their state.")
    else if (files.length) parts.push("Files written since it started: " + files.slice(0, 6).join(", ") + ".")
    parts.push("Build its module and `grep -n sorry` it before marking the lemma proved in " + PLAN + ".")
  }
  const t = timeText()
  if (t) parts.push(t)
  return "\n\n[harness] " + parts.join(" ")
}

export default {
  id: "tva-harness",
  setup(ctx) {
    const controller = new AbortController()

    // a subagent's end: its session went idle (the report goes to the prover's inbox)
    void (async () => {
      try {
        for await (const e of ctx.event.subscribe({ types: ["session.execution.succeeded"], signal: controller.signal })) {
          const id = e && e.data && e.data.sessionID
          const c = id && children.get(id)
          if (c && !c.done) {
            c.done = true
            log("subagent " + id + " idle after " + Math.round((Date.now() - c.start) / MIN) + " min")
          }
        }
      } catch (e) {
        if (!controller.signal.aborted) log("event stream: " + e)
      }
    })()

    // a subagent past its time box and grace is interrupted, even inside a long tool call or a long reasoning step
    const timer = setInterval(async () => {
      for (const [id, c] of children) {
        if (c.aborted || c.done) continue
        if (Date.now() - c.start > (c.box + GRACE) * MIN) {
          c.aborted = true
          const mins = Math.round((Date.now() - c.start) / MIN)
          log("interrupt " + id + " after " + mins + " min (box " + c.box + ")")
          try {
            await ctx.session.interrupt({ sessionID: id, resume: false })
          } catch (e) {
            log("interrupt failed: " + e)
          }
        }
      }
    }, MIN)
    if (timer.unref) timer.unref()

    void ctx.tool.hook("execute.before", async (event) => {
      const s = await info(ctx, event.sessionID)
      const sub = !!s.parent
      const input = event.input || {}
      if (!TOOLS.has(event.tool))
        refuse("`" + event.tool + "` is not part of this task's tools: use shell, read, write, edit, grep, glob, skill" +
          (sub ? "." : " and subagent."))
      if (event.tool === "shell" && typeof input.command === "string") {
        const cmd = input.command
        commands.set(event.id, { cmd, t0: Date.now() })
        // a nested prover; `opencode --version` / `--help` are fine
        if (/(^|[;&|(`]\s*|\b(exec|nohup|setsid|timeout\s+\S+)\s+)opencode(?!\s+(--version|-v|--help|-h)\b)(\s|$)/m.test(cmd))
          refuse("Starting `opencode` from a shell is not allowed: a second prover works on the same files as you. " +
            (sub ? "Do your brief's work yourself and report." : "Delegate with the `subagent` tool (at most " + SUB_MAX + " at once)."))
        if (SLEEP_MAX > 0) {
          const sl = [...cmd.matchAll(/(^|[;&|(\s])sleep\s+(\d+(?:\.\d+)?)([smh]?)(?=\s|;|&|\)|$)/gm)]
            .map((m) => Number(m[2]) * ({ "": 1, s: 1, m: 60, h: 3600 })[m[3]])
          if (sl.some((x) => x > SLEEP_MAX))
            refuse("A `sleep` longer than " + SLEEP_MAX + " s is not allowed: waiting is time the model could use. For a build, " +
              "run it with `lean-bg NAME TARGET` and collect it with `lean-wait NAME` (it returns as soon as the build ends, " +
              "with its verdict and errors); for subagents, keep working: their reports arrive as messages.")
        }
        if (sub && /\btva-check\s+(check|grade)\b/.test(cmd))
          refuse("Only the prover runs `tva-check check` and `grade`. Build your own module (`lake build Proof.X`) " +
            "and end with your report.")
        if (sub && /(>>?|\btee\b(\s+-a)?)\s*\/tmp\/plan\.md\b/.test(cmd))
          refuse("/tmp/plan.md is the prover's plan. Keep your notes in /tmp/sub/<a short name>.md.")
      }
      if (sub && (event.tool === "write" || event.tool === "edit") && /^\/tmp\/plan\.md$/.test(input.path || ""))
        refuse("/tmp/plan.md is the prover's plan. Keep your notes in /tmp/sub/<a short name>.md.")
      if (!sub && event.tool === "subagent" && typeof input.prompt === "string") {
        const c = clock()
        let box = boxOf(input.prompt)
        if (c) box = Math.max(BOX_FLOOR, Math.min(box, Math.floor(c.left / 60) - 10))
        // a follow-up (an existing sessionID) gets a short box: resumed subagents with 75-90 min boxes held the
        // prover for hours in the OpenCode 1 runs
        if (input.sessionID) box = Math.min(box, RESUME_MAX)
        if (!input.prompt.includes(FOOTER_TAG)) input.prompt += footer(box)
        else input.prompt = input.prompt.replace(/(\nTIMEBOX: )\d+( minutes\.)/, "$1" + box + "$2")
        pending.set(event.id, { box, brief: input.prompt, t0: Date.now(), resume: input.sessionID || null, title: input.description || "" })
      }
    })

    void ctx.tool.hook("execute.after", async (event) => {
      const s = await info(ctx, event.sessionID)
      const sub = !!s.parent
      const notes = []
      const rec = commands.get(event.id)
      commands.delete(event.id)
      const cmd = rec && rec.cmd
      const took = rec ? Date.now() - rec.t0 : 0
      const out = event.result && Array.isArray(event.result.content)
        ? event.result.content.map((p) => p.text || "").join("\n") : String((event.result && event.result.content) || "")
      if (event.status === "completed" && cmd && foreground(cmd) && !out.includes("Build completed successfully"))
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
      if (event.tool === "write" || event.tool === "edit") {
        const f = (event.input && event.input.path) || ""
        const h = hygieneNote(f)
        if (h) notes.push(h)
        const z = sizeNote(f)
        if (z) notes.push(z)
      }
      if (sub) {
        const c = children.get(event.sessionID)
        if (c) {
          const used = (Date.now() - c.start) / MIN
          if (used >= c.box)
            notes.push("Your time box (" + c.box + " min) is over. Stop now: leave your files building (a `sorry` is " +
              "fine), then end your turn with the report (what is proved, the exact goals left with file:line, any " +
              "statement you found false). The prover can give you a follow-up. Your session is stopped in " +
              Math.max(0, Math.round(c.box + GRACE - used)) + " min.")
          else if (used >= c.box - 10 && !c.warned) {
            c.warned = true
            notes.push("About " + Math.round(c.box - used) + " min are left in your time box (" + c.box + " min): finish " +
              "the current step, make your files build, update your notes in /tmp/sub/, and end with your report.")
          }
        }
      } else {
        if (event.tool === "subagent") {
          const p = pending.get(event.id)
          pending.delete(event.id)
          const child = event.result && event.result.output && event.result.output.sessionID
          if (p && child) {
            const prev = children.get(child)
            children.set(child, { start: p.t0, box: p.box, warned: false, aborted: false, done: false,
              brief: prev && p.resume ? prev.brief + "\n\nFOLLOW-UP:\n" + p.brief : p.brief, title: p.title || (prev && prev.title) || "" })
            sessions.set(child, { parent: event.sessionID })
            log((p.resume ? "follow-up " : "start ") + child + " box " + p.box)
          }
          if (!firstTaskSeen) {
            firstTaskSeen = true
            const sk = skeleton()
            if (!sk.exists || !sk.states) notes.push(skeletonNote("Before delegating more"))
          }
        }
        if (rootNotes.length) notes.push(...rootNotes.splice(0))
        const t = postTool()
        if (t)
          notes.push(t + " Run `" + CHECK + "` now (in the background, `> /tmp/check.log 2>&1 &`) and read its " +
            "[FAIL] lines: only that check says what is left, and your own notes may be wrong. Then update " + PLAN + ".")
        const c = clock()
        if (c)
          for (const m of CHECKINS)
            if (c.used >= m * 60 && !checkinsDone.has(m)) {
              checkinsDone.add(m)
              if (!notes.some((n) => n.startsWith("Before delegating more"))) notes.push(skeletonNote("Status at " + m + " min"))
            }
      }
      addNotes(event, notes)
    })

    // each subagent report in the prover's context carries the harness's note (fixed once computed, so every request
    // sends the same text and the prompt cache holds)
    void ctx.session.hook("context", async (event) => {
      if (!rootID || event.sessionID !== rootID) return
      for (const m of event.messages || []) {
        if (!m || m.role !== "user" || !m.metadata || m.metadata.source !== "subagent" || !Array.isArray(m.content)) continue
        const key = m.id || (m.metadata.childID + ":" + (m.content[0] && m.content[0].text || "").length)
        if (!reports.has(key)) reports.set(key, reportNote(m.metadata.childID, m.content.map((p) => p.text || "").join("\n")))
        m.content.push({ type: "text", text: reports.get(key) })
      }
    })

    // compaction: a subagent keeps its brief; the prover keeps its plan and the time
    void ctx.session.hook("compaction", async (event) => {
      const s = await info(ctx, event.sessionID)
      let text
      if (s.parent) {
        const c = children.get(event.sessionID)
        const brief = (c && c.brief) || ""
        text = "This session is a SUBAGENT of the prover, not the prover. Its goal is only its brief, quoted below " +
          "verbatim: carry the brief's exact statements, file names and time box into the summary, and what of it is " +
          "proved and what is left. Never take the whole claim (`claim.Holds`, `main`) as the goal, never edit " +
          "/tmp/plan.md, never run `tva-check check`/`grade` or start `opencode`; when the brief's work is done or its " +
          "time box is over, end with the report it asks for.\n\nTHE BRIEF:\n" +
          (brief.length > 12000 ? brief.slice(0, 12000) + "\n[... the brief is cut here]" : brief)
      } else {
        let plan = ""
        try {
          plan = fs.readFileSync(PLAN, "utf8")
        } catch {}
        if (plan.length > 12000) plan = plan.slice(0, 12000) + "\n[... the rest of /tmp/plan.md is cut here: keep the plan short]"
        const running = [...children].filter(([, c]) => !c.done && !c.aborted).map(([id, c]) => "- " + (c.title || "subagent") +
          " (sessionID " + id + ", started " + Math.round((Date.now() - c.start) / MIN) + " min ago, box " + c.box + " min)")
        text = (plan
          ? "The prover's plan (" + PLAN + ", kept by the prover; carry it into the summary, and say which lemmas are " +
            "proved, which are open, and which modules build):\n\n" + plan.trim()
          : "The prover keeps no plan yet: the summary should tell it to write " + PLAN + " (each lemma and its status).") +
          (running.length ? "\n\nSubagents still running (their reports will arrive as messages; do not edit their files):\n" + running.join("\n") : "") +
          "\n\n" + timeText()
      }
      if (Array.isArray(event.system)) event.system.push({ type: "text", text })
      log("compaction context for " + event.sessionID + " (" + (s.parent ? "subagent" : "prover") + ")")
    })

    return () => {
      controller.abort()
      clearInterval(timer)
    }
  },
}
