# PSEUDO — Executable Credibility for Theoretical & AI-Assisted Papers

Static website for **PSEUDO** (`/`), **SPLP** (`/splp/`), and the client-side **Pyodide Playground** (`/splp/playground/`).

- **Companion Python Package**: [PGDev2025/pseudo-splp](https://github.com/PGDev2025/pseudo-splp)
- **SPLP Reference Paper**: [Strongly Polynomial Linear Programming (Nov 24, 2026)](https://github.com/openai/math/blob/main/preprints/Strongly-polynomial-linear-programming-November-24-2026/README.md)

## Local Preview

```bash
cd pseudo
python -m http.server 8000
```

Then open `http://localhost:8000/`.

## Deploy to GitHub Pages

1. Push `pseudo/` to a GitHub repository named `pseudo` (or `<username>.github.io`).
2. Enable **Settings → Pages → Deploy from a branch → `main` / `(root)`**.
