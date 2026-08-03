# Contributing to Mielin

Thank you for helping improve Mielin. Contributions can be bug reports,
workflow ideas, documentation, testing, design feedback, or code.

## Before opening an issue

- Search existing issues to avoid duplicates.
- Use a synthetic or public dataset whenever possible.
- Remove personal information, credentials, and confidential data.
- For bugs, include reproducible steps, expected behavior, actual behavior,
  Windows version, and relevant hardware details.

Use the structured forms to [report a bug](https://github.com/abhiram-v1/ML_app/issues/new?template=bug-report.yml)
or [request a feature](https://github.com/abhiram-v1/ML_app/issues/new?template=feature-request.yml).

## Code contributions

1. Open an issue before starting a substantial change so the approach can be
   discussed first.
2. Fork the repository or create a focused branch from `main`.
3. Keep the change small and avoid unrelated formatting or refactoring.
4. Add or update tests and documentation when behavior changes.
5. Open a pull request explaining the problem, solution, user impact, and
   validation performed.

Deep-learning support is under active development. Please describe the intended
tensor shapes, device behavior, and a reproducible test when proposing DL work.

## Development setup

Mielin is a Python/PySide6 Windows application. Create an isolated Python
environment, install `requirements.txt`, and run `main.py`. Packaging dependencies
are listed separately in `requirements-build.txt` when present on the development
branch.

## License of contributions

By submitting a contribution, you agree that it may be distributed under the
project's [MIT License](LICENSE).
