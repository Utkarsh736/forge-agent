# Forge landing video

A 14-second, silent, 1920×1080 @ 30 fps loop for the Forge landing page: one
simulated `forge chat` turn. A developer asks where the step limit stops a turn,
the request goes to a model provider, Forge runs `search_text` in the workspace,
the result goes back to the provider, and the answer returns to the terminal. The
turn is saved as a session and resumed with `--continue`.

Everything typeset in the terminal is copied from `src/forge_agent/cli.py` (the
chat banner, `You:` prompt, `Running search_text…`, the `forge: N tokens, Xs`
usage line) and the tool-result format in `src/forge_agent/builtin_tools.py`
(`path:line: excerpt`). The answer's content is the real check at
`runtime/loop.py:257` (`if step == max_steps:`). Token counts are illustrative.
No live connection, credentials, or unimplemented capability is shown.

| file | what |
| --- | --- |
| `src/lib.rs` | the video (single scene, `AudioMap::none()`) |
| `src/main.rs` | the command line (`fframes::cli`) |
| `media/` | IBM Plex fonts embedded into the binary |
| `OFL.txt` | SIL Open Font License 1.1 for the fonts (kept outside `media/`, which only accepts media files) |
| `../assets/` | exported `forge-demo.mp4` and `forge-demo-poster.png` for the site |

## Fonts

IBM Plex Sans (400/500/600) and IBM Plex Mono (400/500/600), OFL 1.1.
Downloaded from Google Fonts (`fonts.googleapis.com/css2?family=IBM+Plex+Mono`,
`family=IBM+Plex+Sans`, static TTFs from `fonts.gstatic.com`); license text from
<https://github.com/IBM/plex>. The same files can serve the landing page CSS.

## Building

```sh
cargo build --release        # first build compiles FFmpeg from source (see Cargo.toml), several minutes
cargo run --release -- timeline
cargo run --release -- inspect --fail-on warning
cargo run --release -- inspect --pops
cargo run --release -- strip -n 14          # contact sheet -> strip.png (gitignored)
cargo run --release -- frame 6s,9s          # full-size PNGs -> frames/ (gitignored)
cargo run --release -- preview 8s           # real-time GPU window from 8s (space, h/l, j/k, q)
cargo run --release -- render -o ../assets/forge-demo.mp4
cargo run --release -- frame 10.9s -o ../assets/poster-tmp && mv ../assets/poster-tmp/*.png ../assets/forge-demo-poster.png
```

Times accept frames (`120`), seconds (`3.2s`), percentages (`50%`), and scene
offsets (`@1.5s`, `@end`). Add `--json` for machine-readable output.

`Cargo.toml` enables `ffmpeg-sys-fframes/build` so FFmpeg compiles against the
system x264 on this machine (the prebuilt archive targets x264 API 163; Ubuntu
ships 165). On a machine where the prebuilt archive links cleanly, that direct
dependency can be removed.
