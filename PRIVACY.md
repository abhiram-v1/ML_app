# Mielin Beta Privacy Notes

These notes describe Mielin 1.0.0 beta as currently implemented. They are a plain
language product disclosure, not a substitute for a formal privacy policy if the
application later adds accounts, cloud services, or analytics.

## Local processing

Imported datasets, projects, settings, caches, charts, and saved model artifacts
are normally processed and stored on the user's computer. Mielin 1.0.0 beta does
not include built-in telemetry, advertising analytics, user accounts, or automatic
crash-report submission.

## Network access

Most workflows work on local data. Selecting the optional MNIST built-in dataset
can download it from OpenML through scikit-learn on first use. Network services
introduced through user-authored scripts or custom nodes are controlled by those
scripts and are not part of Mielin's standard local workflow.

## Public feedback

GitHub issues are public unless the repository owner changes that setting. Remove
personal information and never attach confidential datasets, credentials, access
tokens, or private model artifacts to an issue. Use a synthetic example whenever
possible.

## Beta caution

Do not use this beta as the only storage location for important work. Keep source
datasets and project backups separately while testing.
