# Third-party provenance

Upstream license files live in subdirectories here. This table records where ported code came from.

| in-tree path | upstream | revision | license | status |
|---|---|---|---|---|
| `src/chatterbox/spelled.rs` | [ResembleAI/chatterbox-flash](https://huggingface.co/ResembleAI/chatterbox-flash), the `chatterbox-flash` package's `text_norm` | 0.1.0 | MIT | ported to Rust with its rules and tables; see `chatterbox_flash/` |
| `src/yue2/`, `Snake1d` in `src/weight_norm.rs`, `Layout::Oobleck` in `src/dac.rs` | [multimodal-art-projection/YuE](https://github.com/multimodal-art-projection/YuE) and the [stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools) and [BigVGAN](https://github.com/NVIDIA/BigVGAN) code in its `modeling_vae.py` | `1116bea7` | Apache-2.0; MIT, MIT | written in Rust after them; see `yue2/`. The weights have their own license |
| `src/minimax_music3/`, `Layout::Diffusers` in `src/dac.rs` | [huggingface/diffusers](https://github.com/huggingface/diffusers), its `minimax_music3` modular pipeline, transformer and autoencoder | `a3159a156` | Apache-2.0 | written in Rust after them; nothing is from the publisher's own repository, which has no license |
| `../inference/tests/fixtures/chatterbox_tiny/Cangjie5_TC.json` | [Jackchows/Cangjie5](https://github.com/Jackchows/Cangjie5), as `Cangjie5_TC.json` of [ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox) | the checkpoint's | MIT | the lines a test needs, unchanged; the whole table is read from the checkpoint; see `cangjie5/` |
