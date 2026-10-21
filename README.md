# BadBob Playground

Six original MIT examples for running your own object detector locally. Each track includes source, focused tests, model-contract documentation and explicit camera controls. The examples demonstrate camera acquisition, inference, paired image/results and presentation through small typed interfaces.

| Language | Source and setup / build / run / test instructions | Runtime |
| --- | --- | --- |
| Swift | [swift/](swift/) · [README](swift/README.md) | macOS 14+, Swift 6, Vision and Core ML |
| C++ | [cpp/](cpp/) · [README](cpp/README.md) | C++20, CMake, OpenCV 4.x and ONNX |
| Python | [python/](python/) · [README](python/README.md) | CPython 3.12, OpenCV 4.x and ONNX Runtime CPU |
| JavaScript / TypeScript | [javascript/](javascript/) · [README](javascript/README.md) | Node.js 22.12+ for tooling; browser worker and ONNX Runtime Web WASM |
| Rust | [rust/](rust/) · [README](rust/README.md) | Rust 1.88+, Cargo, OpenCV 4.x and ONNX |
| Go | [go/](go/) · [README](go/README.md) | Go 1.27+, cgo, GoCV and OpenCV 4.x |

## Get the source

```sh
git clone https://github.com/silvergrund/badbob-playground.git
cd badbob-playground
```

Or [download the repository ZIP](https://github.com/silvergrund/badbob-playground/archive/refs/heads/main.zip) and open a language folder. The [BadBob Playground guides](https://badbob.ai/playground) also offer individual language ZIP downloads.

Start with the chosen track's README. It provides exact dependencies, setup commands, build/run steps, tests, platform notes and the supported model tensor contract. Run commands from that language's directory. Use the offline image path first in the ONNX tracks. The Swift application starts a camera only after a model is chosen and **Start camera** is pressed.

Supply your own trusted model with a license that allows your intended use. Core ML and ONNX are different formats; these examples do not convert between them. Model files, sample camera images, dependency implementations, environments and build output are not included. Dependencies and models retain their own licenses.

Keep local environments, model files, build output, caches and disposable test fixtures outside the source folders. On Johan's development machine these belong under `/Volumes/DiceScoreDev`; other machines can choose a suitable external working directory. Individual READMEs document each toolchain's output/cache settings.

## Verify the source export

Python 3.9+ and its standard library are sufficient; this check installs nothing and opens no camera:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 scripts/verify_sources.py
```

The check verifies all 137 exported files against [source-manifest.json](source-manifest.json), including exact file bytes and POSIX modes. It rejects missing or additional files in the six source trees, symlinks, unsafe manifest paths and changed executable permissions. Run it on a clean source tree before installing dependencies or building inside a language folder.

If you have the website's original `public/examples` directory, also verify the six ZIP hashes and every entry:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 scripts/verify_sources.py \
    --archives-dir /path/to/BadBobAstro/public/examples
```

The integrity regression suite makes disposable copies and checks content corruption, missing licenses, unexpected dependencies, path traversal, symlinks and permission changes. Set `TMPDIR` to an external working directory before running it; for example, on Johan's machine:

```sh
export BADBOB_PUBLIC_WORK=/Volumes/DiceScoreDev/BuildArtifacts/BadBobPublicRepositories
mkdir -p "$BADBOB_PUBLIC_WORK/tmp"
TMPDIR="$BADBOB_PUBLIC_WORK/tmp" PYTHONDONTWRITEBYTECODE=1 \
    python3 -m unittest discover -s tests -v
```

## Provenance and verification boundaries

The initial export preserves the reviewed source ZIP contents from [BadBobAstro commit 9585323](https://github.com/silvergrund/BadBobAstro/commit/9585323e54c87d92fbcbb34acf12c26bdbbe317f). The manifest records that full commit, archive SHA-256 hashes, original archive entry names and each exported file's SHA-256, size and mode. Language READMEs and runtime code remain byte-identical to those ZIPs.

This publication verifies export integrity. It does not establish new runtime or hardware acceptance. The track READMEs describe Swift testing/build instructions and record earlier C++/Python/Rust/Go tests and synthetic inference on Apple Silicon, plus JavaScript tests/type checking/build and synthetic Node/WASM integration. Read their exact toolchain versions and limitations before reproducing those checks.

Physical-camera behavior and permissions require acceptance on your target system. Windows/Linux runtime behavior is not established by the recorded native checks. Browser/device acceptance is separate from JavaScript's Node/WASM integration. No universal model compatibility or performance result is claimed.

This repository is the public source home for the six tracks. The website retains its existing downloadable ZIP mirrors. Any later source change must update the matching website example/guide/archive deliberately and record a new verified manifest; the integrity check detects drift rather than rewriting sources or archives.

## License and contributions

Original example code and repository tooling are [MIT licensed](LICENSE), copyright Johan Silvergrund. Each language folder retains its own MIT license. JavaScript also retains the matching [ONNX Runtime license and third-party notices](javascript/public/notices/); these remain third-party material under their respective terms.

Follow [AGENTS.md](AGENTS.md): focused functions, descriptive English names, concrete boundary types, early returns, four-space indentation and useful whitespace. Preserve each track's formatter configuration and the actual ownership/cancellation boundaries. Test observable behavior and distinguish automated/synthetic checks from camera and target-platform acceptance.
