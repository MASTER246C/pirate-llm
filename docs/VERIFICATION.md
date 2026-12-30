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
| Anonymous published-archive file checks | 26 passed |
| Fresh build from that archive and HTTP suite | Passed; 11 HTTP checks |
| Actual trainer checkpoint to safetensors | Tensor-exact, tiny CPU fixture |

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

The public source archive at commit
`0b9d5ced66e0f69e40de700ab2e52b6bcfdff764` was fetched without credentials.
All 26 files (722,538 uncompressed bytes) matched both Git blob SHA-1 identities
and independent SHA-256 pins. A fresh Linux build with the unchanged lockfile
and all 11 HTTP checks passed. The archive SHA-256 was
`90167555ed4e5f3317cdbb8517f2c04b21c122ce6f9e5ef34c52b5ebdb1d9cde`.
The runtime and UI source remain unchanged from that verified archive.

The checked-in exporter was also exercised against an actual checkpoint from
a tiny, program-fixture CPU trainer run using PyTorch 2.6.0+cpu and safetensors
0.5.3. Configuration, tokenizer and output manifest were checked, every tensor
matched exactly, and an existing output directory was preserved. Separately,
two Gloo workers stopped at iteration 10 and resumed to 30, matching the raw
and EMA weights of an uninterrupted run exactly (maximum difference 0.0).
These checks concern program fixtures, not trained Pirate-model quality.

The shared HTTP harness was subsequently corrected to close HTTP error
responses explicitly, drain server output to a file, bypass ambient proxies
for loopback, label each asset subtest, record per-path timings and compare
asset bytes with their source. A new locked Linux build and all 11 revised
HTTP tests passed. All 16 timed requests completed within the unchanged
three-second deadline; there were no resource warnings or ignored exceptions.
The exact verified harness SHA-256 is
`208d4383c7e77363d86624b652ecea4655dd37fd51a95d60bee9adf205f8f3ec`.
These are no-model tests, with no browser or numerical rerun for the harness-only
change. All return hashes and source pins were independently checked.

A native Windows x64 release build with Rust/Cargo 1.100.1 and MSVC
14.52.37029.0 passed all seven Rust tests. The original Windows HTTP suite
passed 10 of 11 checks: its bundled-asset check timed out awaiting a response
status after three seconds, without identifying the asset path. It also
reported five warnings for unclosed HTTP error responses. The improved
harness and a separate per-path client/capture comparison are awaiting Windows
verification. The Linux pass does not establish the cause of that timeout or
complete Windows acceptance.

To reproduce, follow the build and test commands in the [README](../README.md).
The pinned Python verification dependencies are separate from normal runtime.
Browser verification needs an existing compatible Playwright/Chromium setup.

Not yet verified: complete Windows runtime acceptance, macOS builds, a trained Pirate model's numerical
parity and language quality, its inference speed/memory on target hardware,
and any model/data redistribution. No weights or datasets are distributed.
