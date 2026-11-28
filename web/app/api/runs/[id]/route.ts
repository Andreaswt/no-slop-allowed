import { jobs, loadFromDisk } from "@/lib/jobs";

// Poll a run's progress. Finished runs are rebuilt from disk if the server restarted.
export async function GET(_request: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const job = jobs.get(id) ?? (await loadFromDisk(id));
  if (!job) return Response.json({ error: "Unknown run." }, { status: 404 });
  const { log, ...rest } = job;
  return Response.json({ ...rest, log: log.slice(-3) });
}
