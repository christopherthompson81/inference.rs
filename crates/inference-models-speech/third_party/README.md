# Third-party provenance

Upstream license files live in subdirectories here. This table records where ported code came from.

| in-tree path | upstream | revision | license | status |
|---|---|---|---|---|
| `src/chatterbox/spelled.rs` | [ResembleAI/chatterbox-flash](https://huggingface.co/ResembleAI/chatterbox-flash), the `chatterbox-flash` package's `text_norm` | 0.1.0 | MIT | ported to Rust with its rules and tables; see `chatterbox_flash/` |
| `../inference/tests/fixtures/chatterbox_tiny/Cangjie5_TC.json` | [Jackchows/Cangjie5](https://github.com/Jackchows/Cangjie5), as `Cangjie5_TC.json` of [ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox) | the checkpoint's | MIT | the lines a test needs, unchanged; the whole table is read from the checkpoint; see `cangjie5/` |
