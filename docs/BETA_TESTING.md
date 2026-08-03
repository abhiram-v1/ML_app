# Mielin Beta Testing Guide

Thank you for testing Mielin. The most useful feedback explains not only what
broke, but what you were trying to accomplish when it happened.

## Suggested 20-minute test

1. Install and launch Mielin.
2. Import a CSV, JSON, XLS, or XLSX dataset that contains a prediction target.
   Use a non-sensitive test file rather than your only copy of important data.
3. Create a pipeline with a data source, at least one preprocessing node, one
   model, and one evaluation or statistics node.
4. Run the pipeline and inspect its output and console messages.
5. Save the project, close Mielin, reopen it, and load the project again.
6. Try one additional feature: a chart, a second pipeline tab, model saving, or
   the scripting workspace.

While testing, note any point where you did not know what to click next. Confusing
behavior is valid beta feedback even when nothing technically crashes.

## Reporting a problem

Use the [Mielin bug-report form](https://github.com/abhiram-v1/ML_app/issues/new?template=bug-report.yml).
Before submitting, check whether another issue already describes the same problem.

A useful report includes:

- the exact steps that reproduce the problem;
- what you expected and what actually happened;
- Windows version and relevant CPU, RAM, and GPU details;
- whether it happens every time;
- the smallest non-sensitive example needed to demonstrate it; and
- a screenshot or console text, with personal information removed.

Never upload private datasets, passwords, API keys, student records, or other
confidential information. A description or synthetic sample is usually enough.

## Severity guide

- **Blocker:** cannot install, launch, load data, or complete a basic pipeline.
- **Major:** a feature fails or produces a clearly incorrect result.
- **Minor:** there is a workaround, but behavior is confusing or inconvenient.
- **Cosmetic:** visual alignment, wording, icon, color, or spacing issue.

## Feature ideas

Use the [feature-request form](https://github.com/abhiram-v1/ML_app/issues/new?template=feature-request.yml).
Describe the workflow you want to complete rather than only naming a new button
or node; that makes it easier to design a flexible solution.
