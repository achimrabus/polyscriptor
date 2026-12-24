# Security Policy

## Supported Versions

Security fixes are applied to the latest release and the current `main` branch. Older releases may not receive backported fixes.

## Reporting a Vulnerability

Please do not open a public issue for a suspected vulnerability, especially one involving API keys, uploaded documents, or transcription data.

Instead, report it privately through GitHub's private vulnerability reporting for this repository (Security tab > Report a vulnerability), if enabled. If that option is unavailable, contact the maintainer privately and share only the minimum details needed to reproduce the issue.

Please include:

- A description of the issue and its potential impact
- Steps to reproduce, with any secrets, personal data, and private documents removed
- The affected version or commit, and the engine or interface involved (CLI, GUI, or API-backed transcription)

Please allow time for the report to be investigated and a fix prepared before disclosing it publicly.

## Handling Secrets and Documents

Polyscriptor can use third-party transcription APIs. Keep API keys in environment variables or a local `.env` file that is never committed, and avoid attaching private documents or credentials to issues and pull requests.
