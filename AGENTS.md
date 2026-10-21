# Public Playground code

These examples are teaching material and public MIT reference code. Johan's coding preferences apply to every current and future language track.

- Give each function or method one clear responsibility and an honest descriptive name. Keep orchestration readable: receive input, validate it, delegate focused work.
- Prefer early returns/throws and a flat main path. Avoid nested else chains. A small number of direct checks is clearer than artificial helpers added only to meet a numerical if limit.
- Use concrete types at data and component boundaries. Static inference such as Swift let/C++ auto is welcome where the type is evident; spell it out when it helps a reader. Narrow foreign/dynamic values immediately; do not pass unchecked any-like data through the pipeline.
- Keep methods short enough to understand as a unit. Split genuinely separate responsibilities, not every line of code.
- Leave one blank line between logical stages and method definitions. Expand control-flow bodies; avoid packed one-line decisions and multiple unrelated statements on one line. Distinguish a method's closing brace from a namespace/type closure with whitespace.
- Use four-space indentation and the example's checked-in formatter configuration. Preserve deliberate vertical whitespace. Format the real downloadable sources, not only the rendered snippet.
- Separate camera acquisition, inference, geometry and presentation through small useful interfaces. Explain the actual SOLID boundaries and source tree; do not invent abstraction layers for appearances.
- Own resources explicitly. C++ uses RAII and joined workers; Swift uses actor/executor isolation and explicit stream/observer cleanup. Never leak resources or detach a worker that still uses its owner.
- Bound queues, keep each image paired with its predictions and reject stale work on stop/failure. Explain platform/backend cancellation limits honestly.
- Validate model preprocessing, layout, dimensions, label order and nonfinite values. A file extension is not a compatibility guarantee. Do not pretend Core ML is ONNX.
- Show runnable original code under MIT, with deterministic source downloads and no private weights or copied third-party implementation. Preserve third-party license/attribution boundaries.
- Keep visitor guidance translated. Tips explain symptom, cause and remedy. Explain testing seams such as a fake camera through contextual disclosures.
- Test observable behavior and real integration boundaries. Distinguish compile/tests/synthetic inference from physical-camera and target-platform acceptance.

## Repository provenance

The six language folders are a byte-preserving export of reviewed website source ZIPs. Run `python3 scripts/verify_sources.py` before changing an export. A source change also requires a deliberate website example/guide/archive update and a newly verified `source-manifest.json`; never change hashes just to hide unexplained drift. Preserve every language MIT license and JavaScript's ONNX Runtime notices.

Use English for repository documentation and code identifiers. Keep environments, dependencies, models, builds, caches and temporary fixtures outside the language source trees. On Johan's machine all such writes belong on `/Volumes/DiceScoreDev`, with no internal-disk fallback. Use disposable external copies for corruption tests and preserve original projects/models.
