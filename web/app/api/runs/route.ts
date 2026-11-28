import { createJob } from "@/lib/jobs";

// Start a run: multipart form with "brief" (text) and any number of "files" (images, audio, video).
export async function POST(request: Request) {
  const form = await request.formData();
  const text = String(form.get("brief") ?? "");
  const files = form.getAll("files").filter((f): f is File => f instanceof File && f.size > 0);
  if (!text.trim() && files.length === 0) {
    return Response.json({ error: "Add a brief or a file." }, { status: 400 });
  }
  const job = await createJob(text || "Make a fun ad for the product in the attached media.", files);
  return Response.json({ id: job.id });
}
