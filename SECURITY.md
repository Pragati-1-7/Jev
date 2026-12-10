# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 1.1.x (main) | Yes |
| < 1.1 | No |

## Reporting a vulnerability

Please do **not** open a public issue. Use GitHub's private vulnerability reporting
(**Security → Report a vulnerability** on this repository). We aim to acknowledge reports within
3 working days and to ship a fix or mitigation within 30 days.

## Security design

* **No secrets in the repository.** Keys are read from environment variables (`.env` is git-ignored;
  see `.env.example`). The JEV Lab service needs no API key at all: the LLM runs locally through Ollama.
* **Local-first by default.** The server binds to `127.0.0.1` unless `JEV_LAB_HOST` is set. The Docker
  image runs as an unprivileged user (UID 10001).
* **Abuse limits.** Every LLM-backed or long-running endpoint (`/api/ask`, `/api/decide`, `/api/race`,
  `/api/experiment/run`) is rate limited per client (`JEV_RATE_LIMIT_PER_MIN`, default 30/min, HTTP 429
  with `Retry-After`).
* **Admin action protected.** Re-running the experiment can require an `X-Admin-Key` header
  (`JEV_ADMIN_KEY`).
* **Input validation.** All request bodies are validated with Pydantic (length limits, enumerated values).
  The Ask JEV calculator never calls `eval`: expressions are parsed with Python's `ast` module and only
  numeric literals and `+ - * / **` are allowed, with a cap on exponents.
* **Hardened responses.** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer` on every response; CORS origins are configurable (`JEV_CORS_ORIGINS`).
* **Traceability.** Every response carries an `X-Request-ID`, which also appears in the structured access log.
* **Supply chain.** Dependencies are pinned in `uv.lock` / `web/package-lock.json`; Dependabot watches pip,
  npm, GitHub Actions and Docker base images; `pre-commit` runs `detect-private-key`.

## Health-information disclaimer

The Healthcare domain of Ask JEV returns general information from WHO-style reference passages. It is
not medical advice, and the answer prompt instructs the model not to give personal medical advice.
