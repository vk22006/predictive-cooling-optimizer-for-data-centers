# Contributing

Thank you for your interest in contributing to **Predictive Cooling Optimizer for Data Centers**.

By participating in this project, you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md). Contributions are licensed under the [MIT License](LICENSE).

## Prerequisites

- **Python** 3.11 or newer
- **Node.js** and `npm` (for the React + Vite frontend)
- **uv** (only needed when updating Python dependency lock files)
- **Docker** (optional, for testing the production backend container)

## Local Development Setup

### Backend (FastAPI)

Install the hash-locked development dependencies in a clean virtual environment:

```bash
python -m pip install --require-hashes -r requirements-dev.txt
```

Start the API server on port `8000` in development mode:

**Linux / macOS:**

```bash
ENVIRONMENT=development uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**Windows (PowerShell):**

```powershell
$env:ENVIRONMENT = "development"
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Interactive API docs are available at `http://127.0.0.1:8000/docs`.

### Frontend (React + TypeScript + Vite)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

## Testing and Checks

Run the relevant checks before opening a pull request.

### Python (`core` and `backend`)

```bash
python -m pytest core/tests backend/tests
```

### Frontend

From the `frontend/` directory:

```bash
npm test
npm run lint
npm run build
```

## Managing Python Dependencies

Do not edit `requirements.txt` or `requirements-dev.txt` by hand. Update `requirements.in` or `requirements-dev.in`, then regenerate both hash-locked files from the repository root using `uv`:

```bash
uv pip compile --python-version 3.11 --universal --generate-hashes requirements.in -o requirements.txt
uv pip compile --python-version 3.11 --universal --generate-hashes requirements-dev.in -c requirements.txt -o requirements-dev.txt
```

Keep test and development tools (such as `pytest` and `httpx`) out of `requirements.in` and `requirements.txt`.

## Updating Model Artifacts

All three required pickle files (energy model, temperature model, and feature list) are verified against SHA-256 pins in `core/model_loader.py` before deserialization.

If a pull request replaces any model artifact:

1. Verify the source and release independently.
2. Update the model artifact and its corresponding SHA-256 digest in `core/model_loader.py` in the same pull request so they are reviewed together.
3. Never generate trusted hashes from a deployment's model directory.
4. Run the Python regression test suite and note the provenance and test results in the PR description.

## Pull Request Guidelines

1. Fork the repository and create a branch from `main`.
2. Keep changes focused and minimal; avoid unrelated formatting edits.
3. Preserve LF line endings in source files.
4. Include the `# SPDX-License-Identifier: MIT` header on new Python files and scripts.
5. Add or update tests for behavior changes, especially in `core/`, `backend/`, and `frontend/`.
6. In your pull request description, summarize:
   - What changed and why
   - Any deployment or configuration impact (e.g., `CORS_ORIGINS`, `ENVIRONMENT`, model artifacts)
   - Verification commands run and their results
