# surprisal v0.1.0

A tiny predictive-coding network in Rust, compiled to a <100 KB WebAssembly module and driven by a dependency-free web UI.

## Highlights
- Core model: prediction before observation, free-energy style inference, deterministic training given a seed.
- Optional two-level hierarchy (slow level 2 predicts level-1 state); ~3.6x lower surprise on period-16 structure.
- Web app: piano and text input, expectation bars, surprise timeline with anomaly highlights, dream mode, presets, light/dark theme, keyboard shortcuts, mobile layout.
- Save/load the learned model as JSON with an exact f32 round trip; invalid files show an error instead of crashing.
- Quality gate (`check.sh`): fmt, clippy, Rust tests, throughput budget (>= 20k symbols/s, measured ~260-300k), wasm parity with native to 1e-5, web typecheck/tests/build and a browser e2e.

## Known limits
- Only a toy vocabulary (7 notes) is exposed in the UI; the core supports larger vocabularies.
- Level-2 learns only top-down weights; recurrence is a fixed random reservoir.
- Pages deploy requires the repo's Pages source set to "GitHub Actions".
- The e2e is not run in the Pages workflow (no browser step there).
