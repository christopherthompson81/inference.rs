import { blobOf, jobDataUrl, jobFileUrl, keptExtension, pngOf, type Job, type JobFile } from "./jobs";
import { hash } from "./voiceClip";

/** A picture or an audio clip that a request sends. */
export interface Media {
  id: string;
  name: string;
  kind: "image" | "audio";
  /** Its name among a job's files */
  file: string;
  /** What the page shows it from: the data URL, or the job's file */
  url: string;
  /** The data URL a request sends; null until read back from the job */
  data: string | null;
}

export function dataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

/** `file` as a picture or clip, in a type the history keeps. */
export async function mediaOf(file: Blob & { name?: string }): Promise<Media> {
  const named = file.name ?? "";
  let extension = keptExtension(file, "audio");
  const kind = extension && !file.type.startsWith("image/") ? "audio" : "image";
  let blob: Blob = file;
  if (kind === "image") {
    extension = keptExtension(file, "image");
    if (!extension) {
      if (!file.type.startsWith("image/")) throw new Error(`${named || "This file"} is neither a picture nor an audio file the server reads`);
      blob = await pngOf(file);
      extension = "png";
    }
  }
  const data = (await dataUrl(blob)).split(",", 2)[1];
  if (!data) throw new Error(`${named || "The file"} is empty`);
  const url = `data:${kind}/${extension === "jpg" ? "jpeg" : extension};base64,${data}`;
  const id = `${hash(data)}-${blob.size}`;
  return { id, name: named || (kind === "image" ? "picture" : "clip"), kind, file: `media-${id}.${extension}`, url, data: url };
}

export type KeptMedia = Pick<Media, "id" | "name" | "kind" | "file">;

/** A job's media, their bytes left on the server until `withBytes`. */
export const keptMedia = (job: Job, media: KeptMedia[]): Media[] =>
  media
    .filter((entry) => job.files.includes(entry.file))
    .map((entry) => ({ ...entry, url: jobFileUrl(job, entry.file), data: null }));

export async function withBytes(media: Media, job: Job | undefined): Promise<Media> {
  if (media.data !== null) return media;
  if (!job) throw new Error(`${media.name} is no longer kept; choose it again`);
  const data = (await jobDataUrl(job, media.file)).split(",", 2)[1] ?? "";
  const extension = media.file.split(".").pop()!;
  return { ...media, data: `data:${media.kind}/${extension === "jpg" ? "jpeg" : extension};base64,${data}` };
}

/** The media as a job's files, each once; their bytes must be there. */
export const mediaFiles = (media: Media[]): Promise<JobFile[]> =>
  Promise.all([...new Map(media.map((entry) => [entry.file, entry])).values()].map(async (entry) => ({ name: entry.file, blob: await blobOf(entry.data!) })));
