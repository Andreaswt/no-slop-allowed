// Runs the Python harness (pipeline/run_brief.py) for a brief and tracks its progress from its log lines.
// The harness is unchanged: we write a brief folder (brief.md + media), run it, and read outputs/<id>/<run>/.
import { spawn, execFile } from "node:child_process";
import { promises as fs, existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { promisify } from "node:util";

const run = promisify(execFile);

export const REPO = path.resolve(process.cwd(), "..");
const BRIEFS_DIR = path.join(process.cwd(), ".runs"); // gitignored; one folder per brief

// passed: the critic's verdict (undefined while it is still watching). checks: how many of its checks passed.
export type Take = {
  name: string; video: string; passed?: boolean; issue?: string; chosen?: boolean;
  checksPassed?: number; checksTotal?: number; score?: number;
  unjudged?: boolean; // the harness kept the take without a verdict (every judge was down)
};
export type Job = {
  id: string;
  status: "running" | "done" | "error";
  stage: number; // 0 brief · 1 product · 2 scene written · 3 shooting · 4 critic · 5 done
  startedAt: number;
  finishedAt?: number;
  brief: string;
  inputs: { name: string; kind: "image" | "audio" | "video" }[];
  runDir?: string; // relative to repo
  product?: string;
  frame?: string;
  concept?: { title: string; logline: string; scene: string; duration: number; film?: string };
  library?: { frames: number; films: number }; // the slice of the movie library offered to the planner
  takes: Take[];
  final?: string;
  cost?: number;
  error?: string;
  log: string[];
};

// Survive dev-server hot reloads.
const g = globalThis as unknown as { __jobs?: Map<string, Job> };
export const jobs = (g.__jobs ??= new Map<string, Job>());

// "top-gun/008" -> "Top Gun (1986)", read from the movie's description.md heading (falls back to the folder name).
function filmOf(sceneId: string) {
  const slug = sceneId.split("/")[0];
  const md = path.join(REPO, "movies", slug, "description.md");
  const heading = existsSync(md) ? readFileSync(md, "utf8").match(/^# (.+)$/m)?.[1] : undefined;
  return heading ?? slug.split("-").map((w) => w[0]?.toUpperCase() + w.slice(1)).join(" ");
}

const rel = (p: string) => path.relative(REPO, path.isAbsolute(p) ? p : path.join(REPO, p));
const IMAGE = /\.(png|jpe?g|webp)$/i;
const AUDIO = /\.(mp3|wav|m4a|aac|ogg|flac)$/i;
const VIDEO = /\.(mp4|mov|webm|m4v)$/i;

export function kindOf(name: string): "image" | "audio" | "video" | null {
  return IMAGE.test(name) ? "image" : AUDIO.test(name) ? "audio" : VIDEO.test(name) ? "video" : null;
}

/** Write brief.md + media into a folder the harness accepts, then start it. */
export async function createJob(text: string, files: File[]): Promise<Job> {
  const id = `web-${new Date().toISOString().replace(/[-:T]/g, "").slice(0, 14)}-${Math.random().toString(36).slice(2, 6)}`;
  const dir = path.join(BRIEFS_DIR, id);
  await fs.mkdir(dir, { recursive: true });

  const trimmed = text.trim();
  const firstLine = trimmed.split("\n")[0].replace(/^#+\s*/, "").slice(0, 80) || "Untitled brief";
  const md = trimmed.startsWith("#") ? trimmed : `# ${firstLine}\n\n${trimmed}`;
  await fs.writeFile(path.join(dir, "brief.md"), md + "\n");

  const inputs: Job["inputs"] = [];
  for (const f of files) {
    const kind = kindOf(f.name);
    if (!kind) continue;
    const safe = f.name.replace(/[^\w.-]+/g, "_");
    const dest = path.join(dir, safe);
    await fs.writeFile(dest, Buffer.from(await f.arrayBuffer()));
    inputs.push({ name: f.name, kind });
    // The harness takes photos and audio. A video becomes both: a still for the product and its soundtrack.
    if (kind === "video") await splitVideo(dest);
  }

  const job: Job = { id, status: "running", stage: 0, startedAt: Date.now(), brief: trimmed, inputs, takes: [], log: [] };
  jobs.set(id, job);
  start(job, dir);
  return job;
}

async function splitVideo(file: string) {
  const base = file.replace(VIDEO, "");
  await run("ffmpeg", ["-v", "error", "-y", "-ss", "1", "-i", file, "-frames:v", "1", `${base}-still.png`]).catch(() => {});
  const { stdout } = await run("ffprobe", ["-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", file]).catch(() => ({ stdout: "" }));
  if (stdout.trim()) await run("ffmpeg", ["-v", "error", "-y", "-i", file, "-vn", "-ac", "2", `${base}-audio.mp3`]).catch(() => {});
}

function start(job: Job, briefDir: string) {
  const child = spawn("uv", ["run", "pipeline/run_brief.py", briefDir], { cwd: REPO, env: process.env });
  let buf = "";
  const onData = (chunk: Buffer) => {
    buf += chunk.toString();
    const lines = buf.split("\n");
    buf = lines.pop() ?? "";
    lines.forEach((l) => onLine(job, l));
  };
  child.stdout.on("data", onData);
  child.stderr.on("data", onData);
  child.on("close", async (code) => {
    if (buf) onLine(job, buf);
    job.finishedAt = Date.now();
    if (code === 0 && job.runDir) {
      await readTraces(job);
      job.status = "done";
      job.stage = 5;
    } else {
      job.status = "error";
      const tail = job.log.filter((l) => l.trim()).slice(-4).join("\n");
      job.error = tail || `harness exited with code ${code}`;
    }
  });
  child.on("error", (e) => {
    job.status = "error";
    job.error = `could not start the harness (${e.message}); is uv installed?`;
  });
}

function onLine(job: Job, raw: string) {
  const line = raw.trimEnd();
  if (!line) return;
  job.log.push(line);
  if (job.log.length > 400) job.log.shift();
  const h = line.match(/^\[harness\] (.*)$/)?.[1];
  if (!h) return;

  let m: RegExpMatchArray | null;
  if ((m = h.match(/ run (\S+): /))) job.runDir = `outputs/${job.id}/${m[1]}`;
  else if ((m = h.match(/^product reference: \['([^']+)'/))) {
    job.product = rel(m[1]);
    job.stage = Math.max(job.stage, 1);
  } else if ((m = h.match(/switching to \S+ \((\d+)s\)/))) {
    // the main video model refused the scene; the harness re-shoots a shorter version on the fallback model
    if (job.concept) job.concept.duration = +m[1];
  } else if ((m = h.match(/^scenes: (\d+) frames from (\d+) films/))) {
    job.library = { frames: +m[1], films: +m[2] };
  } else if ((m = h.match(/^concept: (.+?) @ (\S+) \((\d+)s\): (.*)$/))) {
    job.concept = { title: m[1], scene: m[2], duration: +m[3], logline: m[4], film: filmOf(m[2]) };
    job.stage = Math.max(job.stage, 2);
  } else if ((m = h.match(/^vertical frame: (.+)$/))) {
    job.frame = m[1].trim();
    job.stage = Math.max(job.stage, 3);
  } else if ((m = h.match(/^(take-\d+) rendered/))) {
    job.takes.push({ name: m[1], video: `${job.runDir}/${m[1]}.mp4` });
    job.stage = Math.max(job.stage, 4);
  } else if ((m = h.match(/^(take-\d+) judged (PASS|FAIL|[\d.]+\/10)(?: \(([^)]*)\))?:?\s*(.*)$/))) {
    // Current judge logs "PASS|FAIL (backend): issues"; older versions logged a score like 7.8/10.
    const t = job.takes.find((x) => x.name === m![1]);
    if (t) {
      const v = m[2];
      if (v.endsWith("/10")) {
        t.score = parseFloat(v);
        t.passed = t.score >= 7.5;
      } else t.passed = v === "PASS";
      t.unjudged = m[3] === "none";
      t.issue = t.unjudged ? "Not judged: the critic was unavailable" : cleanIssue(m[4].split(";")[0]);
    }
    job.stage = Math.max(job.stage, 4);
  }
}

// "F6 garbled text: at 10s the text on the can ..." -> "Garbled text: at 10s the text on the can ..."
function cleanIssue(s?: string) {
  const t = (s ?? "").trim().replace(/^F\d+\s+/, "");
  return t ? t[0].toUpperCase() + t.slice(1) : undefined;
}

type Check = { pass: boolean; reason?: string };
type Step = {
  name: string;
  inputs?: { take?: string; products?: string[] };
  outputs?: { gate?: Record<string, Check>; checks?: Record<string, Check>; passed?: boolean; issues?: string[]; overall?: number; image?: string; video?: string; judge?: string };
};

/** Fill a job's takes, verdicts, concept and cost from the run's traces.json (the source of truth). */
async function readTraces(job: Job) {
  const file = path.join(REPO, job.runDir!, "traces.json");
  if (!existsSync(file)) return;
  const t = JSON.parse(await fs.readFile(file, "utf8"));
  const steps = (t.steps ?? []) as Step[];
  if (t.output_video) job.final = `${job.runDir}/final.mp4`;
  job.cost = t.est_total_cost_usd;
  if (t.concept) job.concept = { title: t.concept.title, logline: t.concept.logline, scene: t.concept.scene_id, duration: t.concept.duration, film: filmOf(t.concept.scene_id) };
  const render = steps.filter((s) => s.name === "render");
  job.product ??= render[0]?.inputs?.products?.[0] ? rel(render[0].inputs.products[0]) : undefined;
  job.frame ??= steps.find((s) => s.name === "vertical_frame")?.outputs?.image;
  job.takes = render.map((r) => {
    const name = r.outputs!.video!.replace(".mp4", "");
    const v = steps.filter((s) => s.name === "judge" && s.inputs?.take === name).at(-1)?.outputs;
    const all = Object.values({ ...(v?.gate ?? {}), ...(v?.checks ?? {}) });
    return {
      name,
      video: `${job.runDir}/${name}.mp4`,
      chosen: name === t.chosen_take,
      passed: v?.passed ?? (v?.overall !== undefined ? v.overall >= 7.5 : undefined),
      unjudged: v?.judge === "none",
      issue: v?.judge === "none" ? "Not judged: the critic was unavailable" : cleanIssue(v?.issues?.[0]),
      checksTotal: all.length || undefined,
      checksPassed: all.length ? all.filter((c) => c.pass).length : undefined,
    };
  });
}

/** Rebuild a finished run from disk (after a server restart or for an old link). */
export async function loadFromDisk(id: string): Promise<Job | undefined> {
  if (!/^web-[\w-]+$/.test(id)) return;
  const dir = path.join(REPO, "outputs", id);
  const runs = existsSync(dir) ? (await fs.readdir(dir)).filter((d) => existsSync(path.join(dir, d, "traces.json"))).sort() : [];
  if (!runs.length) return;
  const runDir = `outputs/${id}/${runs.at(-1)}`;
  const t = JSON.parse(await fs.readFile(path.join(REPO, runDir, "traces.json"), "utf8"));
  const briefFile = path.join(BRIEFS_DIR, id, "brief.md");
  const brief = existsSync(briefFile) ? (await fs.readFile(briefFile, "utf8")).replace(/^# .*\n+/, "").trim() : "";
  const job: Job = {
    id, runDir, brief, inputs: [], takes: [], log: [],
    status: t.output_video ? "done" : "error",
    stage: t.output_video ? 5 : 0,
    startedAt: Date.parse(t.started_at) || Date.now(),
    finishedAt: Date.parse(t.finished_at) || undefined,
    error: t.output_video ? undefined : (t.error ?? "This run did not finish."),
  };
  await readTraces(job);
  jobs.set(id, job);
  return job;
}
