# Security Policy

## Scope

**EvoWorld: Echoes of Extinction** is a single-user workstation application for trusted local clients and files. Keep the backend and frontend bound to loopback. Public hosting is unsupported. The application lacks user authentication, tenant isolation, TLS termination and rate limiting.

### Built-in Local Protections
- Default loopback binding (`127.0.0.1:8000` backend API, `127.0.0.1:5173` Vite frontend).
- `Host` header validation (`EVOWORLD_ALLOWED_HOSTS`, defaulting to `localhost`, `127.0.0.1`, and the IPv6 loopback address, plus `testserver` for local tests).
- Allowlist checks on a supplied `Origin` for state-changing HTTP requests (`POST`, `PUT`, `PATCH`, `DELETE`). Requests with an untrusted origin return HTTP `403`.
- On `/ws/simulation`, the server validates `Host` and any supplied `Origin` before accepting the WebSocket upgrade. Untrusted values cause the upgrade to be rejected.
- Path-traversal containment for persisted campaign and study lookup.
- Structural validation of the JSON save payload before replacing active simulation state.

Native clients may omit `Origin`. The host and origin checks do not authenticate local callers. Import saves and restore checkpoints only from sources you trust. Use files sized for your workstation. The API does not impose a save request body limit before JSON parsing, and persisted checkpoints are decompressed in memory.

## Reporting a Vulnerability

If you discover a security defect in EvoWorld, please report it responsibly through a private security advisory on the repository host (once published) rather than opening a public issue containing exploit details. Include:

- Affected version and commit hash.
- Minimal reproduction steps.
- Expected versus observed security impact.

Please allow reasonable time for investigation and remediation before public disclosure.

## Integrity Checks Disclaimer

Save files and research manifests use unkeyed SHA-256 digests and structural cross-validation to detect accidental corruption, truncation, and schema mismatches. They do not provide cryptographic authentication against an attacker with local write access to the filesystem.
