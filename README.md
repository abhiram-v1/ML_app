# Mielin

Mielin is a visual machine-learning workflow builder for Windows. It lets you
import data, connect processing and model nodes on a canvas, run experiments,
inspect statistics and charts, and save projects and trained models without
having to assemble every workflow in code.

> **Beta software:** Mielin 1.0.0 is an early public test build. Use copies of
> important datasets and report anything confusing or broken.

## Download

Download the latest Windows installer from
[the Mielin 1.0.0 beta release](https://github.com/abhiram-v1/ML_app/releases/tag/v1.0.0-beta).

Mielin currently supports 64-bit Windows 10 and Windows 11. The installer is
about 361 MB and the installed application uses approximately 1.3 GB.

The current beta installer is not digitally signed, so Windows may display a
reputation warning. Download only from this repository and verify the SHA-256
checksum published with the release before running it.

See the [installation and verification guide](docs/INSTALLATION.md) for details.

## What you can do

- Build tabular ML workflows on a node canvas.
- Import CSV, JSON, XLS, and XLSX datasets.
- Preprocess and transform data with reusable nodes.
- Train, evaluate, import, export, and save models.
- Explore descriptive statistics and create charts.
- Build deep-learning pipelines, with CPU/GPU selection where supported.
- Save projects, work with multiple pipeline tabs, and use undo/redo.
- Extend workflows through the scripting and custom-node systems.

## Five-minute start

1. Install and open Mielin.
2. Select **File > Import Dataset** and choose a test dataset.
3. Add a data-source node and select the imported dataset.
4. Add the preprocessing, model, and evaluation nodes you want.
5. Connect compatible sockets from left to right.
6. Press the blue **Run** button and inspect the node results and console.

For beta testing tasks and good bug reports, see
[Beta Testing](docs/BETA_TESTING.md).

## Feedback

- [Report a bug](https://github.com/abhiram-v1/ML_app/issues/new?template=bug-report.yml)
- [Suggest an improvement](https://github.com/abhiram-v1/ML_app/issues/new?template=feature-request.yml)

Please do not include private datasets, credentials, personal information, or
confidential screenshots in a public GitHub issue.

## Data and privacy

Mielin performs normal dataset processing locally and has no built-in telemetry,
analytics, or automatic crash reporting in this beta. Some optional dataset
features can access the internet. Read [Privacy](PRIVACY.md) before testing with
sensitive information.

## Documentation

- [Installation and checksum verification](docs/INSTALLATION.md)
- [Beta testing guide](docs/BETA_TESTING.md)
- [Contribution guide](CONTRIBUTING.md)
- [Beta invitation email and short group message](docs/BETA_INVITATION_EMAIL.md)
- [Version 1.0.0 beta release notes](docs/RELEASE_NOTES_1.0.0.md)
- [Packaging guide for maintainers](PACKAGING.md)

## License

Mielin is open-source software released under the [MIT License](LICENSE).
You may use, modify, and distribute the project under those terms. Third-party
libraries and bundled components remain subject to their respective licenses.
