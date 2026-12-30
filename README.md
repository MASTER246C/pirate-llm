# The Quarterdeck · Pirate LLM

A local pirate companion, imagined aboard a Caribbean sloop in **1720**.
Original nautical artwork, a ship’s log, parchment correspondence and a small
Rust/Candle inference server. No account, hosted API, CDN, analytics or remote font.

![The Quarterdeck on desktop](docs/screenshots/desktop.png)

[See the phone view](docs/screenshots/mobile.png).

**Application status:** a locked Linux release build, 27 automated checks and
five real browser workflow groups passed. See the [verification record](docs/VERIFICATION.md).
The initial published source archive was also retrieved anonymously, checked against
all 26 file pins, built from scratch with the locked dependencies, and passed
all 11 HTTP checks.
The clean Pirate model is still in development. **No model weights or training
data are included.** The app opens in an explicit no-model state until you
supply an authorized compatible checkpoint.

## Build and open

The verified toolchain was Rust/Cargo 1.100.1. From a fresh checkout:

```sh
git clone https://github.com/MASTER246C/pirate-llm.git
cd pirate-llm
cargo build --release --locked --manifest-path runner/Cargo.toml --jobs 2
./runner/target/release/quarterdeck
```

On Windows the executable is `runner/target/release/quarterdeck.exe`. The native
x64 release build and seven Rust tests passed, but Windows HTTP acceptance is
still incomplete after one bundled-asset request timed out. macOS is unverified.
See the [verification record](docs/VERIFICATION.md) for the exact scope.
The Windows build used the installed x64 MSVC tools, one build worker and one
code-generation unit. In a PowerShell session with Rust and MSVC available:

```powershell
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "1"
cargo build --release --locked --manifest-path runner/Cargo.toml --jobs 1
.\runner\target\release\quarterdeck.exe
```

Open **http://127.0.0.1:11435**. Without `--model-dir`, the complete interface
opens in its honest offline state. Press Ctrl+C to close the server.

To load **your own authorized** compatible weights:

```sh
./runner/target/release/quarterdeck --model-dir /path/to/your/authorized-model --threads 2 --context 2048
```

That local folder must contain `model.safetensors`, `config.json` and
`tokenizer.json`. The model architecture must match this runner. It is not a
general-purpose Llama or Ollama model loader. Configuration keys are `vocab`,
`dim`, `heads`, `layers`, `ctx`, `rope_base` and `softcap`. The weights use the
Pirate trainer’s exact names and shapes, including Q/K normalization,
interleaved RoPE, ReLU squared, tied embeddings and logit softcap.

`scripts/export_checkpoint.py` converts a trusted local Pirate trainer checkpoint
with PyTorch's restricted `weights_only=True` loader and safetensors. It needs
PyTorch and safetensors, and writes to a fresh folder with an artifact manifest.
The actual trainer-to-safetensors export path passed with a tiny program-generated
CPU checkpoint: every exported tensor matched exactly. This verifies the converter,
and does not establish model quality or permission to distribute a checkpoint.

## The conversation

Choose a starter or write a message. Enter sends; Shift+Enter inserts a newline.
Stop cancels a reply and keeps any partial text labelled as interrupted. Save log
downloads a plain-text copy. A fresh log clears the current conversation after
confirmation. Browser persistence is **off by default**; enable it under Ship’s
particulars. Turning it off removes the stored copy. There is no server chat log.

The theme depicts an imagined shipboard setting. The chart and sloop are original
illustrations, not a historical navigational chart. The character is fictional;
generated statements may be inaccurate. The model’s language quality depends on
the weights supplied, and a small model may fail the persona or invent facts.

## API subset

The server binds **127.0.0.1 only** on port 11435. Port changes use `--port`.
It rejects nonlocal Host headers and foreign Origins. It serves the bundled UI
and accepts one generation at a time; concurrent attempts receive HTTP 429.
Supported endpoints:

- `GET /health`, `GET /api/version`, `GET /api/tags`
- `POST /api/chat` with model, messages, stream, options and format
- `POST /api/generate` with model, prompt, system, raw, stream, options and format

Messages use system/user/assistant roles. Options: temperature (0–2), top_k,
num_predict (1–2048), seed. The context limit is the smaller of model context and
`--context`; a full context returns an error instead of silently dropping history.
Default thread ceiling is two. This is a compatibility subset, not a complete
Ollama replacement. Unsupported top-level fields are refused. Model lifecycle
`keep_alive` is accepted for compatibility but does not unload weights.

Streaming returns newline-delimited JSON. `stream:false` returns one JSON result.
A JSON schema object in `format` is compiled by llguidance. A token mask is applied
**before every sample**. Incomplete structured output is an error, never a valid
answer. `format:"json"` requires a JSON object. External schema references and
unsupported grammar constraints are refused. Schema enforcement cannot make
an economic decision correct; a consuming application still validates actions.

Requests are capped at 256 KiB; schemas at 64 KiB. Generation stops on disconnect,
Ctrl+C, the requested token limit or a 120-second generation deadline checked
between model calls. CPU memory and speed must be measured on the target machine.
Do not assume that an 8192-token KV cache fits a 2 GiB memory budget.

## Verify

```sh
cargo test --locked --manifest-path runner/Cargo.toml --jobs 2
python3 -B scripts/http_smoke.py ./runner/target/release/quarterdeck --artifacts http-output
python3 -m pip install -r scripts/requirements-verify.txt
python3 -B scripts/verify_runner.py ./runner/target/release/quarterdeck
```

The HTTP smoke suite starts one no-model loopback server, checks static assets,
security boundaries, invalid input and the honest offline state, then stops it.
Use a fresh `http-output` folder; retain earlier failure logs before another run.
It records each request's path, status and timing, along with the server log.
All six asset bodies must match the source files exactly. The client connects
directly to loopback, closes successful and error responses, and drains child
output to a file. Request and startup deadlines remain three and ten seconds.
The revised harness passed all 11 checks and 16 timed requests on Linux without
resource warnings. Its Windows regression is still pending.

The numerical/generation suite creates tiny synthetic fixture weights in a
temporary folder. They are verification fixtures, never production training data
or a claimed Pirate model. Full, incremental and chunked Candle logits must
match an independent NumPy implementation within 0.0001. It also tests schema
masking, streaming, incomplete-output refusal, concurrency and disconnects.
`--check-logits INPUT.json` is a local numerical inspection mode; no server starts.

With an existing authorized Playwright/Chromium setup:

```sh
python3 -B scripts/verify_ui.py ./runner/target/release/quarterdeck browser-output
```

This opens an isolated no-model profile, blocks external requests, verifies
actual desktop/mobile interaction and takes screenshots, then closes everything.

## Rights and recovery

This repository contains application code, original UI artwork, test fixtures,
documentation and screenshots. Training corpora, private notebooks, tokenizers,
model weights, credentials and private project records are excluded. See
[provenance](docs/PROVENANCE.md) and the [dependency inventory](docs/dependencies.json).
The code license does not grant rights to external data or models.

Close the runner with Ctrl+C. It writes no weights or source files. To recover a
conversation, use a previously downloaded log or browser persistence if enabled.
To remove browser storage, turn off Keep this voyage. A failed model conversion
can leave a partial new output directory: retain the error and remove only that
owned partial folder after verifying the original checkpoint is intact.

Source bytes are preserved across Git checkouts through `.gitattributes` so
embedded HTML/SVG assets and verification pins keep their exact line endings.
Binary hashes can still vary by toolchain, platform and build environment.
