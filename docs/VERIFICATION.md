# Application verification

Verified on 30 December 2026 using Linux x86-64 and Rust/Cargo 1.100.1.
The build used the checked-in Cargo.lock. No real Pirate weights, training
corpus, account, external API or personal browser profile was used.

| Check | Result |
|---|---|
| Locked release build | Passed |
| Rust unit tests | 7 passed |
| No-model loopback HTTP smoke suite | 11 passed |
| Numerical and generation suite | 9 passed |
| Maximum absolute Candle/NumPy logit difference | 0.000000476837158203125 |
| Desktop browser | 1440 × 1000, passed |
| Phone browser | 390 × 844, passed |
| Browser workflow groups | 5 passed |
| Browser page errors | 0 |
| External requests during browser test | 0 |

The numerical suite uses tiny program-generated fixture weights and an
independent NumPy implementation. It checks full, incremental and chunked
attention, exact schema-constrained output, streaming, incomplete JSON failure,
context bounds, concurrent request rejection and disconnect cleanup. It is not
a quality evaluation of a trained Pirate model.

Browser verification used Playwright 1.66.1 and Chromium headless
161.0.8219.4. It exercised keyboard input, honest no-model behavior, preferences,
opt-in browser storage and erasure, inert rendering of untrusted saved text,
plain-text export, phone navigation and layout. A final visual pass fixed a
missing icon glyph and ensured all three phone starter cards fit above the
composer. The final locked rebuild, HTTP suite and browser suite passed again.

Final screenshots:
- [Desktop](screenshots/desktop.png), SHA-256 cf3e89e7714b86a6f621ac3fcebd756740cbeeb0644fd6f5f699438112537012
- [Phone](screenshots/mobile.png), SHA-256 e05b19b1c238686d3506e85215db9467c3ba03394eac8995cca9d796d8b53746

The dependency inventory is [dependencies.json](dependencies.json). All 192
resolved package records had a declared license and expected registry source.
The application's MIT license does not replace upstream dependency licenses.

To reproduce, follow the build and test commands in the [README](../README.md).
The pinned Python verification dependencies are separate from normal runtime.
Browser verification needs an existing compatible Playwright/Chromium setup.

Not yet verified: Windows/macOS builds, a trained Pirate model's numerical
parity and language quality, its inference speed/memory on target hardware,
and any model/data redistribution. No weights or datasets are distributed.
