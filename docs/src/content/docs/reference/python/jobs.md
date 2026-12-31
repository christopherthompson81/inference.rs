---
title: Jobs
description: "World generation and reconstruction jobs: what to run, their records, stages, previews, outputs and events."
sidebar:
  order: 8
---
## `ImageTo3dJob`

TRELLIS.2's textured mesh of the object in the job's one image.

| Field | Type | Default |
| --- | --- | --- |
| `faces` | `int \| None` | optional |
| `placement` | `Placement \| None` | optional |
| `print_size_mm` | `float \| None` | optional |
| `remesh` | `bool \| None` | optional |
| `remove_background` | `bool \| None` | optional |
| `samples` | `int \| None` | optional |
| `seed` | `int \| None` | optional |
| `shape_sampler` | `Trellis2Sampler \| None` | optional |
| `structure_sampler` | `Trellis2Sampler \| None` | optional |
| `texture_sampler` | `Trellis2Sampler \| None` | optional |
| `texture_size` | `int \| None` | optional |
| `variant` | `Trellis2Variant \| None` | optional |
| `vertex_colors` | `bool \| None` | optional |


## `ImageToMeshJob`

LATO.2's mesh (artist-like topology, untextured) of the object in the job's one image.

| Field | Type | Default |
| --- | --- | --- |
| `close_loops` | `int \| None` | optional |
| `placement` | `Placement \| None` | optional |
| `remove_background` | `bool \| None` | optional |
| `seed` | `int \| None` | optional |
| `topology_steps` | `int \| None` | optional |
| `vertex_steps` | `int \| None` | optional |
| `vertices` | `int \| None` | optional |


## `ImageToSplatJob`

Idol's Gaussian splats of the object in the job's one image.

| Field | Type | Default |
| --- | --- | --- |
| `gaussians` | `int \| None` | optional |
| `guidance` | `float \| None` | optional |
| `mode` | `SplatImageMode \| None` | optional |
| `placement` | `Placement \| None` | optional |
| `print_size_mm` | `float \| None` | optional |
| `rescale_t` | `float \| None` | optional |
| `seed` | `int \| None` | optional |
| `steps` | `int \| None` | optional |
| `texture_size` | `int \| None` | optional |


## `JobDeleted`

A job removed with its folder.

| Field | Type |
| --- | --- |
| `deleted` | `bool` |
| `id` | `str` |


## `JobEvent`

One of: `Union[JobEventStatus, JobEventWaiting, JobEventStage, JobEventProgress, Any, JobEventFinished]`.


## `JobEventFinished`

| Field | Type | Default |
| --- | --- | --- |
| `error` | `str \| None` | optional |
| `status` | `JobStatus` | required |
| `type` | `Literal['finished']` | `'finished'` |


## `JobEventProgress`

| Field | Type | Default |
| --- | --- | --- |
| `done` | `int` | required |
| `total` | `int` | required |
| `type` | `Literal['progress']` | `'progress'` |


## `JobEventStage`

| Field | Type | Default |
| --- | --- | --- |
| `name` | `str` | required |
| `total` | `int` | required |
| `type` | `Literal['stage']` | `'stage'` |


## `JobEventStatus`

| Field | Type | Default |
| --- | --- | --- |
| `status` | `JobStatus` | required |
| `type` | `Literal['status']` | `'status'` |


## `JobEventWaiting`

A queued job can't start yet, and why.

| Field | Type | Default |
| --- | --- | --- |
| `reason` | `str` | required |
| `type` | `Literal['waiting']` | `'waiting'` |


## `JobFilePath`

Where a job's file is on this machine.

| Field | Type |
| --- | --- |
| `path` | `str` |


## `JobFileRequest`

A file in a job's folder, given relative to it.

| Field | Type |
| --- | --- |
| `file` | `str` |
| `id` | `str` |


## `JobList`

This owner's jobs, newest first.

| Field | Type |
| --- | --- |
| `data` | `list[JobRecord]` |


## `JobOutput`

A file a job made.

| Field | Type |
| --- | --- |
| `file` | `str` |
| `name` | `str` |


## `JobPreview`

An image that shows how the job is going.

| Field | Type |
| --- | --- |
| `caption` | `str` |
| `file` | `str` |
| `stage` | `str` |


## `JobRecord`

A job's record: what it was asked, how far it got, and what it made.

| Field | Type | Default |
| --- | --- | --- |
| `created_at` | `float` | required |
| `device` | `int \| None` | optional |
| `error` | `str \| None` | optional |
| `finished_at` | `float \| None` | optional |
| `id` | `str` | required |
| `inputs` | `list[str] \| None` | optional |
| `kind` | `str` | required |
| `outputs` | `list[JobOutput] \| None` | optional |
| `owner` | `str \| None` | optional |
| `previews` | `list[JobPreview] \| None` | optional |
| `report` | `dict[str, Any] \| None` | optional |
| `request` | `dict[str, Any]` | required |
| `stages` | `list[JobStage] \| None` | optional |
| `started_at` | `float \| None` | optional |
| `status` | `JobStatus` | required |
| `waiting` | `str \| None` | optional |


## `JobStage`

| Field | Type | Default |
| --- | --- | --- |
| `done` | `int` | required |
| `finished_at` | `float \| None` | optional |
| `name` | `str` | required |
| `started_at` | `float` | required |
| `total` | `int` | required |


## `JobStatus`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `JobStatus.QUEUED` | `'queued'` |
| `JobStatus.RUNNING` | `'running'` |
| `JobStatus.SUCCEEDED` | `'succeeded'` |
| `JobStatus.FAILED` | `'failed'` |
| `JobStatus.CANCELLED` | `'cancelled'` |


## `JobSubmission`

A job and the files it takes, by their paths on this machine.

| Field | Type | Default |
| --- | --- | --- |
| `inputs` | `list[str] \| None` | optional |
| `request` | `JobRequest` | required |


## `JobsConfig`

Where jobs keep their folders and which weights they run.

| Field | Type | Default |
| --- | --- | --- |
| `birefnet` | `str \| None` | optional |
| `clip_large` | `str \| None` | optional |
| `devices` | `list[int] \| None` | optional |
| `dinov2_large` | `str \| None` | optional |
| `dinov2_reg` | `str \| None` | optional |
| `dinov3` | `str \| None` | optional |
| `dinov3_hplus` | `str \| None` | optional |
| `dir` | `str \| None` | optional |
| `drain_timeout_secs` | `int \| None` | `120` |
| `flux2_vae` | `str \| None` | optional |
| `hi3d` | `str \| None` | optional |
| `idol` | `str \| None` | optional |
| `jovox` | `str \| None` | optional |
| `lato2` | `str \| None` | optional |
| `lpips` | `str \| None` | optional |
| `ltx2` | `str \| None` | optional |
| `models_repo` | `str \| None` | optional |
| `moge` | `str \| None` | optional |
| `placement` | `Placement \| None` | `Placement.FASTEST` |
| `trellis2` | `str \| None` | optional |
| `trellis_large` | `str \| None` | optional |
| `wan` | `str \| None` | optional |
| `worldmirror` | `str \| None` | optional |
| `worldmirror_repo` | `str \| None` | `'tencent/HY-World-2.0'` |
| `worldstereo` | `str \| None` | optional |


## `Placement`

How much a job may displace to run.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `Placement.FASTEST` | `'fastest'` |
| `Placement.WHEN_QUIET` | `'when_quiet'` |
| `Placement.NO_EVICTION` | `'no_eviction'` |


## `ReconstructJob`

WorldMirror 2.0 on the job's inputs: images, or one video.

| Field | Type | Default |
| --- | --- | --- |
| `fps` | `float \| None` | optional |
| `max_frames` | `int \| None` | optional |
| `placement` | `Placement \| None` | optional |
| `target_size` | `int \| None` | optional |


## `RefineMeshJob`

A mesh refined under an image with Hi3D v1.0; the job takes the image and, optionally, the coarse mesh (glb, obj or ply). Without one, TRELLIS.2 makes it from the image first.

| Field | Type | Default |
| --- | --- | --- |
| `placement` | `Placement \| None` | optional |
| `remove_background` | `bool \| None` | optional |
| `resolution` | `int \| None` | optional |
| `seed` | `int \| None` | optional |
| `steps` | `int \| None` | optional |
| `texture` | `bool \| None` | optional |
| `up_axis` | `str \| None` | optional |


## `SceneKind`

Indoor scenes keep far distances; outdoor ones compress them.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `SceneKind.INDOOR` | `'indoor'` |
| `SceneKind.OUTDOOR` | `'outdoor'` |


## `SplatImageMode`

How an image-to-splat job crops its image around the object.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `SplatImageMode.SYNTHETIC` | `'synthetic'` |
| `SplatImageMode.REAL` | `'real'` |


## `TextureMeshJob`

A mesh painted from an image with TRELLIS.2's texturing pipeline; the job takes the mesh (glb, obj or ply) and the image.

| Field | Type | Default |
| --- | --- | --- |
| `placement` | `Placement \| None` | optional |
| `remove_background` | `bool \| None` | optional |
| `resolution` | `int \| None` | optional |
| `seed` | `int \| None` | optional |
| `texture_sampler` | `Trellis2Sampler \| None` | optional |
| `texture_size` | `int \| None` | optional |
| `unwrap` | `bool \| None` | optional |
| `up_axis` | `str \| None` | optional |


## `Trellis2Sampler`

Changes to one TRELLIS.2 flow's sampler; unset fields keep the checkpoint's `pipeline.json` values.

| Field | Type | Default |
| --- | --- | --- |
| `guidance_rescale` | `float \| None` | optional |
| `guidance_strength` | `float \| None` | optional |
| `rescale_t` | `float \| None` | optional |
| `steps` | `int \| None` | optional |


## `Trellis2Variant`

Which resolutions an image-to-3D job runs TRELLIS.2 at.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `Trellis2Variant._1024_CASCADE` | `'1024_cascade'` |
| `Trellis2Variant._512` | `'512'` |
| `Trellis2Variant._1024` | `'1024'` |
| `Trellis2Variant._1536_CASCADE` | `'1536_cascade'` |


## `VideoJob`

Audio-video generation with Lightricks LTX-2.5 (distilled 2-stage T2V, or I2V with one image input).

| Field | Type | Default |
| --- | --- | --- |
| `fps` | `float \| None` | optional |
| `generate_audio` | `bool \| None` | optional |
| `height` | `int \| None` | optional |
| `int8` | `bool \| None` | optional |
| `isq` | `str \| None` | optional |
| `num_frames` | `int \| None` | optional |
| `placement` | `Placement \| None` | optional |
| `prompt` | `str \| None` | optional |
| `seed` | `int \| None` | optional |
| `two_stage` | `bool \| None` | optional |
| `width` | `int \| None` | optional |


## `VoxelsJob`

JoVox's 64^3 voxel structure of the object in the job's one image.

| Field | Type | Default |
| --- | --- | --- |
| `cfg_strength` | `float \| None` | optional |
| `fill` | `float \| None` | optional |
| `mesh` | `bool \| None` | optional |
| `placement` | `Placement \| None` | optional |
| `remove_background` | `bool \| None` | optional |
| `seed` | `int \| None` | optional |
| `steps` | `int \| None` | optional |
| `temperature` | `float \| None` | optional |


## `WorldJob`

A world from a panorama, the job's one input.

| Field | Type | Default |
| --- | --- | --- |
| `placement` | `Placement \| None` | optional |
| `prompt` | `str \| None` | optional |
| `scene` | `SceneKind \| None` | optional |
| `seed` | `int \| None` | optional |
| `splats` | `bool \| None` | optional |
| `steps` | `int \| None` | optional |

---

<small>Generated from [`bindings/python/inference_rs`](https://github.com/christopherthompson81/inference.rs/blob/master/bindings/python/inference_rs).</small>
