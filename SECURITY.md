# Security Policy

## Supported Versions

Security fixes are applied to the latest release line:

| Version | Supported |
| ------- | --------- |
| `2.0.x` | Yes       |
| `< 2.0` | No        |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues or pull requests.

Instead, report them privately using GitHub Security Advisories:

<https://github.com/vk22006/predictive-cooling-optimizer-for-data-centers/security/advisories/new>

When submitting a report, please include:

- A clear description of the vulnerability and affected component
- Steps to reproduce or a minimal proof of concept
- Affected version or commit SHA
- Potential impact
- Any suggested mitigation or fix, if known

You can expect an initial acknowledgment as soon as the maintainer reviews the advisory. Please allow reasonable time for investigation and a fix before publicly disclosing details.

## Security Measures and Hardening

### Model Artifact Integrity

The backend loads three required pickle artifacts (energy model, temperature model, and feature list). In `core/model_loader.py`, each file is read and verified against pinned SHA-256 digests before the exact verified bytes are deserialized with `pickle.loads`.

- Current pins identify the artifacts from upstream commit `8df4b44460327298cfa2e702b97cd094b11d7b3d`.
- These hashes provide tamper detection against the pinned files and do **not** independently establish training provenance.
- Never generate trusted hashes from a deployment's model directory. Review artifact replacements and digest updates together from a verified source.

### Dependency Supply Chain

- Production (`requirements.txt`) and development (`requirements-dev.txt`) Python dependencies are pinned with SHA-256 hashes and installed with `--require-hashes`.
- The production Docker image additionally uses `--only-binary=:all:` and excludes development/test packages (`pytest`, `httpx`).

### Container and Runtime Defaults

- The production backend container runs as non-root UID/GID `10001:10001` with application and model files owned by `root`.
- `ENVIRONMENT` defaults to `production`.
- The health endpoint (`GET /api/health`) returns HTTP `503` with `status: "degraded"` when the models cannot be loaded or fail integrity verification.

### CORS Policy

- In production (`ENVIRONMENT=production`), cross-origin browser access is disabled unless `CORS_ORIGINS` is explicitly set to comma-separated `https://` origins.
- Wildcard origins and credentials are disabled; allowed methods are restricted to `GET` and `POST`, and allowed headers to `Accept` and `Content-Type`.
- Local `http://` origins are enabled only when `ENVIRONMENT=development`.

## Deployment Best Practices

- Set `CORS_ORIGINS` explicitly to your frontend's exact HTTPS origin(s) in production.
- Do not run production deployments with `ENVIRONMENT=development`.
- Do not commit secrets, tokens, or credentials to the repository.
