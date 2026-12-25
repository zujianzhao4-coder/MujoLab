# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `2.0.x` | Yes |
| `< 2.0` | Security fixes backported on best-effort basis |

## Security Practices in This Project

- **API Keys**: Optional LLM keys (OpenAI / DeepSeek) are stored strictly outside the repository under `$HOME/.config/mujolab/llm_config.json` with `0600` permissions and are never returned in plaintext over HTTP.
- **File Uploads & Path Safety**: Video, `.npz`, `.onnx`, and export download endpoints sanitize filenames and enforce directory confinement (`resolve_export_path`).
- **Local Binding**: By default the FastAPI server binds to `127.0.0.1` only.

## Reporting a Vulnerability

Please report suspected security issues privately via GitHub Security Advisories instead of opening a public issue. Include reproduction steps and affected endpoints/files.
