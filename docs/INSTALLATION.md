# Installing Mielin 1.0.0 Beta

## Requirements

- 64-bit Windows 10 or Windows 11
- Approximately 309 MB for the installer download
- Approximately 1.2 GB of free disk space after installation
- A standard Windows user account; administrator access is not normally needed

## Download and verify

Download `Mielin-Setup-1.0.0.exe` only from the project's
[GitHub release](https://github.com/abhiram-v1/ML_app/releases/tag/v1.0.0-beta).

The expected SHA-256 checksum is:

```text
150BCCFB90E73BCF5C242596B7B75BABDA4A46F96815237408BBBB7EFF42A875
```

To verify it, open PowerShell in the folder containing the installer and run:

```powershell
Get-FileHash .\Mielin-Setup-1.0.0.exe -Algorithm SHA256
```

Do not run the installer if the checksum does not match exactly.

## Install

1. Run `Mielin-Setup-1.0.0.exe`.
2. Review and choose the installation folder.
3. Choose whether to create Start Menu and desktop shortcuts.
4. Review the summary and select **Install**.
5. Launch Mielin from the finish page or Start Menu.

The beta installer is not digitally signed. Windows may therefore display a
reputation warning even when the checksum is correct. Only proceed when the file
came from the official release above, the checksum matches, and you trust this
beta. Organization-managed computers may prevent unsigned applications from
running; contact the administrator rather than changing security policy.

## Application data

Mielin stores per-user files in these locations:

```text
Settings: %APPDATA%\Mielin
Data:     %LOCALAPPDATA%\Mielin\Data
Cache:    %LOCALAPPDATA%\Mielin\Cache
```

Uninstalling the application may leave user-created projects, datasets, models,
or settings in place. Back up anything you need before deleting those folders.

## Uninstall

Open **Windows Settings > Apps > Installed apps**, find **Mielin**, and select
**Uninstall**. You can also use the Mielin uninstaller from its Start Menu folder.

## Troubleshooting

- **The app takes time to appear:** the first launch loads the bundled numerical
  and machine-learning libraries and may be slower than later launches.
- **A managed computer blocks it:** use a personal test computer or ask the
  administrator. Do not disable organization security controls.
- **MNIST does not load:** its first use downloads data from OpenML and requires
  internet access. Other bundled tabular datasets work offline.
- **Something crashes or looks wrong:** follow the
  [bug-report guide](BETA_TESTING.md#reporting-a-problem).
