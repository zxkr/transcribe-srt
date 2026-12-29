# Security policy

## Reporting a vulnerability

Please report security issues privately through the repository's GitHub Security Advisories
("Report a vulnerability") rather than opening a public issue. Include the affected version,
platform, steps to reproduce, and any relevant logs you are comfortable sharing. Do not include
private audio, transcripts, or access tokens.

## Design and scope

- **Local processing.** Audio and transcripts are processed on the local machine. The desktop app
  has no telemetry, analytics, crash uploader, or auto-update service. Audio is held in memory and
  zeroized on stop; it is not written to disk.
- **Network use is explicit.** The desktop app contacts Hugging Face only when the user activates
  a model download in Settings. Model scanning and app startup are local-only. The CLI has no
  model-download flag. The quantizer performs no network access.
- **Model integrity.** The catalog embedded in the app pins each Hugging Face model repository to
  a commit SHA and lists every runtime file with its byte size and SHA-256. Downloads are staged
  outside the installed model folder and accepted only after size, SHA-256, and bundle validation.
  There is no implicit fallback to an unpinned third-party repository.
- **Trust boundary.** The catalog and hashes ship inside the released binary; model files are
  verified against them. Release artifacts are built by GitHub Actions from tagged commits.

## Privacy notes

- Release builds do not initialize logging and never create or append to a log file.
- Debug builds can log startup diagnostics, device names, and transcript/typing snippets to
  `desktop.log` in the local app-data/state directory. Treat that file as sensitive if you share
  a debug build log.
- Settings, hotkeys, and model locations are stored locally. No settings are sent anywhere.

## Dependencies and reports

Third-party components and their licenses are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). If you find a vulnerable dependency, report it
privately as above so a coordinated update can be released.
