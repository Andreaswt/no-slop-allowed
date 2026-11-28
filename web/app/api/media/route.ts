import { createReadStream, promises as fs } from "node:fs";
import path from "node:path";
import { Readable } from "node:stream";
import { REPO } from "@/lib/jobs";

// Serves harness outputs and movie frames (with Range support so videos can seek).
const ALLOWED = ["outputs", "movies", "briefs"];
const TYPES: Record<string, string> = {
  ".mp4": "video/mp4", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".mp3": "audio/mpeg",
};

export async function GET(request: Request) {
  const p = new URL(request.url).searchParams.get("p") ?? "";
  const file = path.resolve(REPO, p);
  const relPath = path.relative(REPO, file);
  const ok = ALLOWED.includes(relPath.split(path.sep)[0]) || relPath.startsWith(`web${path.sep}.runs${path.sep}`); // uploads
  if (!file.startsWith(REPO + path.sep) || !ok) return new Response("Not found", { status: 404 });

  let size: number;
  try {
    size = (await fs.stat(file)).size;
  } catch {
    return new Response("Not found", { status: 404 });
  }
  const type = TYPES[path.extname(file).toLowerCase()] ?? "application/octet-stream";
  const range = request.headers.get("range")?.match(/bytes=(\d*)-(\d*)/);
  if (range) {
    const start = range[1] ? +range[1] : 0;
    const end = range[2] ? Math.min(+range[2], size - 1) : size - 1;
    const body = Readable.toWeb(createReadStream(file, { start, end })) as ReadableStream;
    return new Response(body, {
      status: 206,
      headers: { "Content-Type": type, "Content-Length": String(end - start + 1), "Content-Range": `bytes ${start}-${end}/${size}`, "Accept-Ranges": "bytes" },
    });
  }
  const body = Readable.toWeb(createReadStream(file)) as ReadableStream;
  return new Response(body, { headers: { "Content-Type": type, "Content-Length": String(size), "Accept-Ranges": "bytes" } });
}
