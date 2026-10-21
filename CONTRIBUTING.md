# Contributing

Start with the README in the language folder you want to change. Each example has its own dependencies, build and tests.

- Keep pull requests focused. Explain the problem, the resulting behavior and how you tested it.
- Follow the language's conventions and checked-in formatter. Use clear types, small focused functions and whitespace between logical steps.
- Keep capture, inference, geometry and presentation responsibilities clear. Prefer small interfaces at real boundaries.
- Add tests for changed behavior. Check model contracts, resource cleanup and cancellation where relevant. State separately whether a real camera was tested.
- Keep generated output, dependencies, credentials, model weights and private images out of commits. Preserve license notices.
- Put a new independent example in its own directory with a README, dependency files and tests. Discuss its location in an issue before a large addition.

Maintainers update `source-manifest.json` and the downloadable source mirrors when examples change. Contributors can build and test each example without the website project.

By contributing, you agree that your contribution is available under this repository's MIT license.
