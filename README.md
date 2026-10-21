# BadBob Playground

Run your own object detector on a photo or a live camera feed. Choose one of six small, independent examples.

**[Read the Playground guides on badbob.ai →](https://badbob.ai/playground/)**

## Get started

```sh
git clone https://github.com/silvergrund/badbob-playground.git
cd badbob-playground
```

Choose a language below. Open its folder and follow its README to install, run and test that example.

| Example | What you need | Model format |
| --- | --- | --- |
| [Swift](swift/README.md) | macOS 14+, Swift 6, Xcode 16+ | Core ML |
| [C++](cpp/README.md) | C++20, CMake 3.24+, OpenCV 4.13+ (4.x) | ONNX |
| [Python](python/README.md) | Python 3.12 and pip | ONNX |
| [JavaScript / TypeScript](javascript/README.md) | Node.js 22.12+, npm and a modern browser | ONNX |
| [Rust](rust/README.md) | Rust 1.88+, Cargo, libclang and OpenCV 4.x | ONNX |
| [Go](go/README.md) | Go 1.27+, a C/C++ compiler, pkg-config and OpenCV 4.x | ONNX |

Bring your own model and, for ONNX, a labels file. Each example explains the model layout it supports; an ONNX file extension alone does not guarantee a match. No model weights are included.

Try a photo first in the ONNX examples. The camera starts only when you explicitly choose it. Photos, models and camera frames are processed locally.

The code runs independently; no BadBob account is required.

## Tests

Each example's README includes its test command. Tests use generated data or fake cameras, so they do not need a physical camera. Check your own model and camera on the machine you plan to use.

Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE). Third-party libraries and models keep their own licenses. JavaScript's ONNX Runtime notices are included in [public/notices](javascript/public/notices/).
