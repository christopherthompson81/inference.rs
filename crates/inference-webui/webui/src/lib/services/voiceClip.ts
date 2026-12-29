import { authedFetch } from "./auth";
import { jobFileUrl, keptExtension, type Job } from "./jobs";
import type { VoiceClip } from "./speech";

const HASH_OFFSET = 0x811c9dc5;
const HASH_PRIME = 0x01000193;

export function hash(text: string): string {
  let h = HASH_OFFSET;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), HASH_PRIME) >>> 0;
  return h.toString(16).padStart(8, "0");
}

function base64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve((reader.result as string).split(",", 2)[1] ?? "");
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

/** A clip of `file`, which the history can keep. */
export async function clipOf(file: Blob & { name?: string }): Promise<VoiceClip> {
  const extension = keptExtension(file, "audio");
  if (!extension) throw new Error("This is not an audio file the server reads");
  const data = await base64(file);
  if (!data) throw new Error("The clip is empty");
  const id = `${hash(data)}-${file.size}`;
  return { id, name: file.name ?? "clip", file: `voice-${id}.${extension}`, data, url: URL.createObjectURL(file) };
}

/** What a job keeps of a clip beside its file. */
export type KeptClip = Pick<VoiceClip, "id" | "name" | "file">;

/** A job's clip, its bytes left on the server until `withBytes`. */
export function keptClip(job: Job, clip: KeptClip): VoiceClip | null {
  return job.files.includes(clip.file) ? { ...clip, data: null, url: jobFileUrl(job, clip.file) } : null;
}

/** The clip as a file, read back from its job when it was left there. */
export async function readClip(clip: VoiceClip): Promise<File> {
  const response = await authedFetch(clip.url);
  if (!response.ok) throw new Error("The clip of the voice is no longer kept; choose it again");
  return new File([await response.blob()], clip.file);
}

/** `clip` with its bytes. */
export async function withBytes(clip: VoiceClip): Promise<VoiceClip> {
  return clip.data === null ? { ...clip, data: await base64(await readClip(clip)) } : clip;
}
