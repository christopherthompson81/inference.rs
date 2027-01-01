---
title: "CLI reference"
description: "Subcommands and flags of the inference binary."
sidebar:
  order: 1
---

<!-- Generated from clap definitions by inference-cli docgen. Do not edit. -->

## Subcommands

| Subcommand | Purpose |
|---|---|
| [`inference serve`](/reference/cli/serve/) | Start HTTP/MCP server and (optionally) the UI at /ui |
| [`inference run`](/reference/cli/run/) | Run model in interactive mode, or one-shot mode with `-i` |
| [`inference launch`](/reference/cli/launch/) | Run Claude Code, opencode or Codex against an inference server, configured through their environment (no agent config file is written): a running server (`--url`, or localhost:1234), or one started from `--config` and stopped after |
| [`inference agent`](/reference/cli/agent/) | Coding agent: a tool loop (read, write, edit, bash, grep, glob) over the project directory, with the model in this process or on a server (`--url`) |
| [`inference completions`](/reference/cli/completions/) | Generate shell completions |
| [`inference quantize`](/reference/cli/quantize/) | Generate a UQFF quantized model file, or an `asr` GGUF of a speech recogniser |
| [`inference uqff`](/reference/cli/uqff/) | Inspect, report, or verify UQFF artifacts |
| [`inference doctor`](/reference/cli/doctor/) | Run system diagnostics and environment checks |
| [`inference tune`](/reference/cli/tune/) | Recommend quantization + device mapping for a model. Rejects `--quant auto`; pass `--quant <level>` or `--isq <level>` to bias the recommendation toward a specific quantization target. Adapter options are rejected because adapter memory is not included in the estimate |
| [`inference login`](/reference/cli/login/) | Authenticate with Hugging Face Hub |
| [`inference cache`](/reference/cli/cache/) | Manage the Hugging Face model cache |
| [`inference kernels`](/reference/cli/kernels/) | Manage the CUDA kernel libraries: download them for offline use, prune old ones |
| [`inference reconstruct`](/reference/cli/reconstruct/) | Reconstruct a scene from photos with WorldMirror 2.0: cameras, depth, normals, a point cloud and standard 3D Gaussian splats, written to a folder with a meta.json of conventions and settings |
| [`inference texture-mesh`](/reference/cli/texture-mesh/) | A mesh painted from an image with TRELLIS.2's texturing pipeline: model.glb (the mesh fitted to the unit cube with baked base color and metallic-roughness textures, on its own texture coordinates or an unwrap), the cut-out image and a meta.json; an image without a transparent background has it removed with BiRefNet |
| [`inference refine-mesh`](/reference/cli/refine-mesh/) | A coarse mesh refined under an image with Hi3D v1.0 (Sparc3D): model.glb (untextured, or painted by TRELLIS.2's texturing with --texture), mesh.ply (y up, centred, radius 1), the conditioning image and a meta.json. Without --mesh, TRELLIS.2 makes the coarse mesh from the image first. Hi3D is under the Hi3D Open License Agreement v1.0 (its Acceptable Use Policy applies; a commercial product built on it shows "Powered by Hi3D 1.0") |
| [`inference voxels`](/reference/cli/voxels/) | The 3D shape of the object in one image: JoVox's 64^3 voxel structure (voxels.ply, as cubes), meshed by TRELLIS.2's second stage (mesh.ply), beside the prepared image and a meta.json; an image without a transparent background has it removed with BiRefNet |
| [`inference image-to-splat`](/reference/cli/image-to-splat/) | Gaussian splats of the object in one image with Idol: splat.ply (standard 3DGS), splat.spz, the image the model saw and a meta.json with the input's predicted camera; an image without a transparent background has it removed with the BiRefNet Idol ships |
| [`inference image-to-3d`](/reference/cli/image-to-3d/) | A textured 3D model of the object in one image with TRELLIS.2: model.glb (unwrapped mesh with baked PBR textures, or per-vertex color and material), mesh.ply, the cut-out image and a meta.json; an image without a transparent background has it removed with BiRefNet |
| [`inference generate-video`](/reference/cli/generate-video/) | Generate a synchronized audio-video clip with Lightricks LTX-2.5 (video.mp4, audio.wav, preview.png, meta.json) |
| [`inference image-to-mesh`](/reference/cli/image-to-mesh/) | A mesh with artist-like topology of the object in one image with LATO.2: about as many vertices as asked, joined by predicted edges, as model.glb and mesh.obj (untextured, y up), beside the crop the models see and a meta.json; an image without a transparent background has it removed with BiRefNet |
| [`inference worldgen`](/reference/cli/worldgen/) | Generate a 3D world from an equirectangular panorama with WorldStereo-2: keyframes along camera trajectories, then WorldMirror 2.0 on them for cameras, depth, points and 3D Gaussian splats |
| [`inference splat`](/reference/cli/splat/) | Train 3D Gaussian splats on a HY-World 2.0 gs_data folder (images, depths, normals, cameras.json, points.ply, sky_points.ply): the 3DGS stage of world generation |
| [`inference bench`](/reference/cli/bench/) | Run performance benchmarks for base or LoRA model generation |
| [`inference from-config`](/reference/cli/from-config/) | Run from a full TOML configuration file |
| [`inference update`](/reference/cli/update/) | Update or migrate an install using the installer |
| [`inference uninstall`](/reference/cli/uninstall/) | Remove an installer-managed install |

## Global options

| Option | Default | Description |
|---|---|---|
| `--seed <SEED>` |  | Random seed for reproducibility |
| `-l, --log <LOG>` |  | Log all requests and responses to this file |
| `--token-source <TOKEN_SOURCE>` | `cache` | Token source for Hugging Face authentication. Formats: `literal:<token>`, `env:<var>`, `path:<file>`, `cache`, `none` |
| `-v, --verbose` | `0` | Increase logging verbosity. Use -v for debug and -vv for trace-level internals |

