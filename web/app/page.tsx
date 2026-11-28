"use client";

import { useCallback, useEffect, useRef, useState } from "react";

type Take = { name: string; video: string; passed?: boolean; issue?: string; chosen?: boolean; checksPassed?: number; checksTotal?: number; unjudged?: boolean };
type Job = {
  id: string;
  status: "running" | "done" | "error";
  stage: number;
  startedAt: number;
  finishedAt?: number;
  brief: string;
  inputs: { name: string; kind: "image" | "audio" | "video" }[];
  product?: string;
  frame?: string;
  concept?: { title: string; logline: string; scene: string; duration: number; film?: string };
  library?: { frames: number; films: number };
  takes: Take[];
  final?: string;
  cost?: number;
  error?: string;
};

const media = (p: string) => `/api/media?p=${encodeURIComponent(p)}`;
const ICON = { image: "🖼️", audio: "🎙️", video: "🎬" } as const;
const EXT: Record<string, "image" | "audio" | "video"> = {
  png: "image", jpg: "image", jpeg: "image", webp: "image", gif: "image", heic: "image", avif: "image",
  mp3: "audio", wav: "audio", m4a: "audio", aac: "audio", ogg: "audio", flac: "audio",
  mp4: "video", mov: "video", webm: "video", m4v: "video", mkv: "video",
};
// MIME type first; fall back to the extension (files dragged from some apps arrive with an empty type).
const kindOf = (f: File) =>
  f.type.startsWith("image") ? "image" : f.type.startsWith("audio") ? "audio" : f.type.startsWith("video") ? "video"
    : EXT[f.name.split(".").pop()?.toLowerCase() ?? ""] ?? null;
const STEPS = [
  { ico: "🏷️", label: "Product" },
  { ico: "🧠", label: "Scene" },
  { ico: "🎞️", label: "Shoot" },
  { ico: "👁️", label: "Critic" },
];

export default function Home() {
  const [runId, setRunId] = useState<string | null>(null);
  const [job, setJob] = useState<Job | null>(null);

  // Keep the current run in the URL so a refresh doesn't lose it.
  useEffect(() => {
    const id = new URLSearchParams(location.search).get("run");
    if (id) setRunId(id);
  }, []);
  useEffect(() => {
    history.replaceState(null, "", runId ? `?run=${runId}` : location.pathname);
  }, [runId]);

  useEffect(() => {
    if (!runId) return setJob(null);
    let stop = false;
    const tick = async () => {
      const r = await fetch(`/api/runs/${runId}`, { cache: "no-store" });
      if (stop) return;
      if (!r.ok) {
        setRunId(null);
        return;
      }
      const j: Job = await r.json();
      setJob(j);
      if (j.status === "running") setTimeout(tick, 1200);
    };
    tick();
    return () => {
      stop = true;
    };
  }, [runId]);

  return (
    <main className="page">
      <header className={`head ${runId ? "compact" : ""}`}>
        <div className="kicker rise">No Slop Allowed · 36 Labs × fal</div>
        <h1 className="rise d1">
          Any brief.
          <br />
          <em>A classic scene.</em>
        </h1>
        {!runId && (
          <p className="sub rise d2">
            Describe what to promote, drop in a photo, a song or a clip. We write it into an old movie scene, shoot it vertical, and a critic keeps
            the best take.
          </p>
        )}
      </header>

      {!runId && <Composer onStart={setRunId} />}
      {runId && job && <Run job={job} onReset={() => setRunId(null)} />}
    </main>
  );
}

/* ------------------------------------------------------------------ composer */

function Composer({ onStart }: { onStart: (id: string) => void }) {
  const [text, setText] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [drag, setDrag] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const input = useRef<HTMLInputElement>(null);

  const add = (list: FileList | null) => {
    if (!list || list.length === 0) return;
    const all = [...list];
    const ok = all.filter(kindOf);
    const bad = all.filter((f) => !kindOf(f)).map((f) => f.name);
    setError(bad.length ? `Skipped ${bad.join(", ")}: only photos, audio or video.` : "");
    setFiles((f) => [...f, ...ok]);
    if (input.current) input.current.value = ""; // so picking the same file again still fires onChange
  };

  const submit = useCallback(async () => {
    if (busy || (!text.trim() && files.length === 0)) return;
    setBusy(true);
    setError("");
    const form = new FormData();
    form.set("brief", text);
    files.forEach((f) => form.append("files", f));
    const r = await fetch("/api/runs", { method: "POST", body: form });
    const j = await r.json();
    setBusy(false);
    if (!r.ok) return setError(j.error ?? "Something went wrong.");
    onStart(j.id);
  }, [busy, text, files, onStart]);

  return (
    <>
      <div
        className={`composer rise d3 ${drag ? "drag" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragEnter={(e) => e.preventDefault()}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node)) setDrag(false);
        }}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          add(e.dataTransfer.files);
        }}
      >
        <textarea
          autoFocus
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => (e.metaKey || e.ctrlKey) && e.key === "Enter" && submit()}
          placeholder={"What are we promoting?\n\ne.g. Minor Figures oat milk, https://minorfigures.com. Make baristas smile."}
        />
        {files.length > 0 && (
          <div className="chips">
            {files.map((f, i) => (
              <div className="chip pop" key={f.name + i}>
                {kindOf(f) === "image" ? (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img className="thumb" src={URL.createObjectURL(f)} alt="" />
                ) : (
                  <div className="thumb">{ICON[kindOf(f)!]}</div>
                )}
                <span>{f.name}</span>
                <button className="x" onClick={() => setFiles(files.filter((_, j) => j !== i))} aria-label="remove">
                  ×
                </button>
              </div>
            ))}
          </div>
        )}
        <div className="bar">
          <div className="attach">
            <button className="ghost" onClick={() => input.current?.click()}>
              ＋ Photo, audio or video
            </button>
            <input ref={input} type="file" hidden multiple accept="image/*,audio/*,video/*" onChange={(e) => add(e.target.files)} />
          </div>
          <button className="go" disabled={busy || (!text.trim() && files.length === 0)} onClick={submit}>
            {busy ? "Starting…" : "Make the film →"}
          </button>
        </div>
      </div>
      <p className="hint rise d3">Drop files anywhere on the box · ⌘ Enter to start · about 5 minutes · 30s vertical with dialogue</p>
      {error && <p className="err">{error}</p>}
    </>
  );
}

/* ------------------------------------------------------------------ run + result */

function Run({ job, onReset }: { job: Job; onReset: () => void }) {
  const now = useNow(job.status === "running");
  const secs = Math.round(((job.finishedAt ?? now) - job.startedAt) / 1000);
  const last = job.takes.at(-1);
  const live = job.stage < 1 ? 0 : job.stage < 2 ? 1 : !last || last.passed !== undefined ? 2 : 3;

  if (job.status === "done" && job.final) return <Result job={job} secs={secs} onReset={onReset} />;

  const retry = last?.passed === false;
  const status =
    job.status === "error"
      ? "The harness stopped."
      : live === 0
        ? "Reading the brief and finding the product…"
        : live === 1
          ? job.library
            ? `Writing three scenes from ${job.library.frames} frames across ${job.library.films} films…`
            : "Writing three scenes, picking the funniest…"
          : live === 2
            ? retry || job.takes.length > 1
              ? `Take ${job.takes.length} failed${last?.issue ? `: ${last.issue.slice(0, 60)}` : ""}. Reshooting…`
              : "Shooting take 1…"
            : `The critic is watching ${last?.name.replace("take-0", "take ")}…`;

  return (
    <section className="run">
      <p className="brief-echo pop">
        <b>Brief:</b> {job.brief.length > 180 ? job.brief.slice(0, 180) + "…" : job.brief}
        {job.inputs.length > 0 && <> · {job.inputs.map((i) => ICON[i.kind]).join(" ")}</>}
      </p>

      <div className="steps">
        {STEPS.map((s, i) => (
          <div key={s.label} style={{ display: "contents" }}>
            {i > 0 && <div className={`link ${i <= live || job.status !== "running" ? "on" : ""}`} />}
            <div className={`step ${i < live ? "done" : ""} ${i === live && job.status === "running" ? "live" : ""}`}>
              <div className="dot">{s.ico}</div>
              <label>{s.label}</label>
            </div>
          </div>
        ))}
      </div>

      <p className="status">
        {status}
        <span className="elapsed">{secs}s</span>
      </p>

      {job.concept && (
        <div className="concept pop">
          <div className="imgs">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            {job.product && <img className="prod" src={media(job.product)} alt="product" />}
            {/* eslint-disable-next-line @next/next/no-img-element */}
            {job.frame && <img src={media(job.frame)} alt="movie frame" />}
          </div>
          <div>
            <small>
              {job.concept.film ?? "The scene"} · scene {job.concept.scene.split("/")[1]} · {job.concept.duration}s
            </small>
            <h3>{job.concept.title}</h3>
            <p>{job.concept.logline}</p>
          </div>
        </div>
      )}

      {(job.takes.length > 0 || live === 2) && (
        <div className="live-takes">
          {job.takes.map((t) => (
            <TakeTile key={t.name} take={t} />
          ))}
          {live === 2 && job.status === "running" && (!last || last.passed !== undefined) && (
            <div className="frame pop">
              <div className="shooting">shooting…</div>
            </div>
          )}
        </div>
      )}

      {job.status === "error" && (
        <>
          <p className="err">{job.error}</p>
          <button className="ghost" onClick={onReset}>
            ← Try another brief
          </button>
        </>
      )}
    </section>
  );
}

function TakeTile({ take }: { take: Take }) {
  return (
    <div className="frame pop">
      <span className="tag">{take.name.replace("take-0", "take ")}</span>
      <video src={media(take.video)} muted loop autoPlay playsInline />
      <Verdict take={take} />
    </div>
  );
}

function Result({ job, secs, onReset }: { job: Job; secs: number; onReset: () => void }) {
  const [src, setSrc] = useState(job.final!);
  const [muted, setMuted] = useState(true);
  const hero = useRef<HTMLVideoElement>(null);
  const showing = job.takes.find((t) => (src === job.final ? t.chosen : t.video === src));
  const chosen = job.takes.find((t) => t.chosen);

  const toggle = () => {
    const v = hero.current;
    if (!v) return;
    v.muted = !v.muted;
    setMuted(v.muted);
    if (!v.muted) {
      v.currentTime = 0;
      v.play();
    }
  };

  return (
    <section className="result">
      <div className="frame hero pop" onClick={toggle}>
        <span className="tag">{src === job.final ? "final cut" : showing?.name.replace("take-0", "take ")}</span>
        <span className="snd">{muted ? "♪̸" : "♪"}</span>
        <video ref={hero} key={src} src={media(src)} muted={muted} loop autoPlay playsInline />
      </div>

      <div className="side">
        <div className="kicker pop">Final cut{job.concept?.film ? ` · ${job.concept.film}` : ""}</div>
        <h2 className="pop">{job.concept?.title}</h2>
        <p className="logline pop">{job.concept?.logline}</p>

        <div className="stats pop">
          {chosen?.checksTotal !== undefined && (
            <div className="stat">
              <b>
                {chosen.checksPassed}/{chosen.checksTotal}
              </b>
              <span>critic checks</span>
            </div>
          )}
          <div className="stat">
            <b>{job.takes.length}</b>
            <span>{job.takes.length === 1 ? "take" : "takes"}</span>
          </div>
          <div className="stat">
            <b>{secs}s</b>
            <span>brief → film</span>
          </div>
          {job.cost !== undefined && (
            <div className="stat">
              <b>${job.cost.toFixed(2)}</b>
              <span>fal credits</span>
            </div>
          )}
        </div>

        <div className="variants-label pop">Every take</div>
        <div className="variants">
          {job.takes.map((t) => (
            <div key={t.name} className={`variant pop ${(src === job.final ? t.chosen : src === t.video) ? "on" : ""}`} onClick={() => setSrc(t.chosen ? job.final! : t.video)}>
              <div className="frame">
                <span className="tag">{t.chosen ? "kept" : t.name.replace("take-0", "take ")}</span>
                <video src={media(t.video)} muted loop autoPlay playsInline />
                <Verdict take={t} />
              </div>
              {!t.chosen && t.issue && <small>{t.issue.length > 70 ? t.issue.slice(0, 70) + "…" : t.issue}</small>}
            </div>
          ))}
        </div>

        <div className="actions pop">
          <a className="go" href={media(job.final!)} download={`${job.concept?.title ?? "film"}.mp4`} style={{ textDecoration: "none" }}>
            Download
          </a>
          <button className="ghost" onClick={onReset}>
            New brief
          </button>
        </div>
      </div>
    </section>
  );
}

function Verdict({ take }: { take: Take }) {
  if (take.unjudged) return <span className="score pop" title="not judged">?</span>;
  if (take.passed === undefined) return null;
  return <span className={`score pop ${take.passed ? "good" : "bad"}`}>{take.passed ? "✓" : "✕"}</span>;
}

function useNow(active: boolean) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [active]);
  return now;
}
