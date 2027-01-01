import { apiRoot, authedFetch } from "./auth";

export type JobStatus =
  "queued" | "running" | "succeeded" | "failed" | "cancelled";

/** How much a job may unload to run; null leaves it to the server. */
export type Placement = "fastest" | "when_quiet" | "no_eviction";

export interface JobStage {
  name: string;
  /** Steps in the stage; 0 when it has no count. */
  total: number;
  done: number;
  started_at: number;
  finished_at?: number | null;
}

export interface JobPreview {
  stage: string;
  caption: string;
  /** Relative to the job's folder. */
  file: string;
}

export interface JobOutput {
  name: string;
  file: string;
}

export interface JobRecord {
  id: string;
  kind: string;
  status: JobStatus;
  created_at: number;
  started_at?: number | null;
  finished_at?: number | null;
  request: Record<string, unknown>;
  inputs: string[];
  stages: JobStage[];
  previews: JobPreview[];
  outputs: JobOutput[];
  error?: string | null;
  /** Why a queued job has not started. */
  waiting?: string | null;
  /** The CUDA device it ran on. */
  device?: number | null;
  report: unknown;
}

export type JobEvent =
  | { type: "status"; status: JobStatus }
  | { type: "waiting"; reason: string }
  | { type: "stage"; name: string; total: number }
  | { type: "progress"; done: number; total: number }
  | ({ type: "preview" } & JobPreview)
  | { type: "finished"; status: JobStatus; error?: string | null };

export interface WorldOptions {
  prompt: string;
  scene: "indoor" | "outdoor" | null;
  seed: number | null;
  splats: boolean;
  steps: number | null;
  placement: Placement | null;
}

export interface ReconstructOptions {
  target_size: number | null;
  fps: number | null;
  max_frames: number | null;
  placement: Placement | null;
}

/** TRELLIS.2's resolutions: shape at 512 then 1024 or 1536 on the upsampled cells, or everything at 1024 or 512. */
export type Trellis2Variant = "1024_cascade" | "1536_cascade" | "1024" | "512";

/** Changes to one TRELLIS.2 flow's sampler; null keeps the checkpoint's value. */
export interface Trellis2Sampler {
  steps: number | null;
  guidance_strength: number | null;
  guidance_rescale: number | null;
  rescale_t: number | null;
}

export interface ImageTo3dOptions {
  seed: number | null;
  variant: Trellis2Variant | null;
  remove_background: boolean | null;
  vertex_colors: boolean | null;
  texture_size: number | null;
  remesh: boolean | null;
  faces: number | null;
  samples: number | null;
  /** The printable STL's longest side, in millimetres */
  print_size_mm: number | null;
  structure_sampler: Trellis2Sampler | null;
  shape_sampler: Trellis2Sampler | null;
  texture_sampler: Trellis2Sampler | null;
  placement: Placement | null;
}

/** How an image-to-splat job crops around the object: tightly for renders and generated images, loosely for photos. */
export type SplatImageMode = "synthetic" | "real";

export interface ImageToSplatOptions {
  seed: number | null;
  mode: SplatImageMode | null;
  gaussians: number | null;
  steps: number | null;
  guidance: number | null;
  /** The printable STL's longest side, in millimetres */
  print_size_mm: number | null;
  /** The textured model's texture width and height */
  texture_size: number | null;
  placement: Placement | null;
}

export interface VoxelOptions {
  seed: number | null;
  steps: number | null;
  remove_background: boolean | null;
  mesh: boolean | null;
  placement: Placement | null;
}

export function isFinished(status: JobStatus): boolean {
  return (
    status === "succeeded" || status === "failed" || status === "cancelled"
  );
}

function url(path: string): string {
  return `${apiRoot()}${path}`;
}

async function failure(response: Response): Promise<Error> {
  try {
    const body = await response.json();
    return new Error(body?.error?.message ?? response.statusText);
  } catch {
    return new Error(response.statusText);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await authedFetch(url(path), init);
  if (!response.ok) throw await failure(response);
  return response.status === 204 ? (undefined as T) : response.json();
}

// drops the options left to the server's defaults
function given(options: object): Record<string, unknown> {
  return Object.fromEntries(
    Object.entries(options).filter(
      ([, value]) => value != null && value !== "",
    ),
  );
}

async function submit(
  kind: string,
  options: object,
  files: File[],
): Promise<JobRecord> {
  const form = new FormData();
  form.append("request", JSON.stringify({ kind, ...given(options) }));
  for (const file of files) form.append("file", file);
  return request<JobRecord>("v1/jobs", { method: "POST", body: form });
}

/** A world from an equirectangular panorama: keyframes along camera paths, a reconstruction, then splats. */
export function submitWorld(
  panorama: File,
  options: WorldOptions,
): Promise<JobRecord> {
  return submit("world", options, [panorama]);
}

/** Cameras, depth, points and splats from photos of one scene, or a video. */
export function submitReconstruct(
  files: File[],
  options: ReconstructOptions,
): Promise<JobRecord> {
  return submit("reconstruct", options, files);
}

/** TRELLIS.2's textured mesh (GLB) of the object in one image. */
export function submitImageTo3d(
  image: File,
  options: ImageTo3dOptions,
): Promise<JobRecord> {
  return submit("image_to_3d", options, [image]);
}

/** Idol's Gaussian splats of the object in one image. */
export function submitImageToSplat(
  image: File,
  options: ImageToSplatOptions,
): Promise<JobRecord> {
  return submit("image_to_splat", options, [image]);
}

export interface ImageToMeshOptions {
  seed: number | null;
  vertices: number | null;
  remove_background: boolean | null;
  vertex_steps: number | null;
  topology_steps: number | null;
  placement: Placement | null;
}

export function submitImageToMesh(
  image: File,
  options: ImageToMeshOptions,
): Promise<JobRecord> {
  return submit("image_to_mesh", options, [image]);
}

export interface TextureMeshOptions {
  seed: number | null;
  resolution: number | null;
  texture_size: number | null;
  unwrap: boolean | null;
  remove_background: boolean | null;
  up_axis: "y" | "z" | null;
  texture_sampler: Trellis2Sampler | null;
  placement: Placement | null;
}

/** A mesh (glb, obj or ply) painted from an image with TRELLIS.2's texturing pipeline. */
export function submitTextureMesh(
  mesh: File,
  image: File,
  options: TextureMeshOptions,
): Promise<JobRecord> {
  return submit("texture_mesh", options, [mesh, image]);
}

export interface RefineMeshOptions {
  seed: number | null;
  resolution: number | null;
  steps: number | null;
  remove_background: boolean | null;
  texture: boolean | null;
  up_axis: "y" | "z" | null;
  placement: Placement | null;
}

/** A coarse mesh refined under an image with Hi3D v1.0; without a mesh, TRELLIS.2 makes one from the image first. */
export function submitRefineMesh(
  image: File,
  mesh: File | null,
  options: RefineMeshOptions,
): Promise<JobRecord> {
  return submit("refine_mesh", options, mesh ? [mesh, image] : [image]);
}

export interface VideoOptions {
  prompt: string;
  width: number | null;
  height: number | null;
  num_frames: number | null;
  fps: number | null;
  seed: number | null;
  two_stage: boolean | null;
  generate_audio: boolean | null;
  int8: boolean | null;
  isq: string | null;
  placement: Placement | null;
}

/** Lightricks LTX-2.5 synchronized audio-video generation (text-to-video, or image-to-video with one image). */
export function submitVideo(
  options: VideoOptions,
  image: File | null = null,
): Promise<JobRecord> {
  return submit("video", options, image ? [image] : []);
}

/** JoVox's 64^3 voxel structure of the object in one image, meshed by TRELLIS.2 unless `mesh` is false. */
export function submitVoxels(
  image: File,
  options: VoxelOptions,
): Promise<JobRecord> {
  return submit("voxels", options, [image]);
}

export async function listJobs(): Promise<JobRecord[]> {
  return (await request<{ data: JobRecord[] }>("v1/jobs")).data;
}

export function getJob(id: string): Promise<JobRecord> {
  return request<JobRecord>(`v1/jobs/${encodeURIComponent(id)}`);
}

export function cancelJob(id: string): Promise<JobRecord> {
  return request<JobRecord>(`v1/jobs/${encodeURIComponent(id)}/cancel`, {
    method: "POST",
  });
}

export function deleteJob(id: string): Promise<void> {
  return request<void>(`v1/jobs/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
}

/** Where a preview or output of the job is served. */
export function jobFileUrl(id: string, file: string): string {
  const path = file.split("/").map(encodeURIComponent).join("/");
  return url(`v1/jobs/${encodeURIComponent(id)}/files/${path}`);
}

/** Follows a job: its record as it stands, then each change until it ends; the returned function stops following. */
export function followJob(
  id: string,
  onRecord: (record: JobRecord) => void,
  onEvent: (event: JobEvent) => void,
  onDropped: () => void,
): () => void {
  const source = new EventSource(
    url(`v1/jobs/${encodeURIComponent(id)}/events`),
  );
  source.addEventListener("record", (message) =>
    onRecord(JSON.parse((message as MessageEvent).data)),
  );
  // missed changes: the record as it stands now catches up
  source.addEventListener(
    "lagged",
    () => void getJob(id).then(onRecord, () => {}),
  );
  source.onmessage = (message) => {
    const event = JSON.parse(message.data) as JobEvent;
    onEvent(event);
    if (event.type === "finished") source.close();
  };
  // the stream ends with the job, and reconnecting would replay its record; a drop mid-job falls back to polling
  source.onerror = () => {
    source.close();
    onDropped();
  };
  return () => source.close();
}
