# AGENTS.md

## Cursor Cloud specific instructions

### Project overview

This is a Jupyter notebook-based educational course on Agentic Document Extraction (ADE). It contains 6 labs (L2, L4, L6, L8, L9, L11) teaching OCR, layout detection, VLM agents, and RAG with LandingAI's ADE platform. There is no build system, no test suite, and no web application — all work is done interactively in Jupyter notebooks.

### Running the environment

Start Jupyter with:

```bash
jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --ServerApp.token='' --ServerApp.password=''
```

The server serves notebooks from `/workspace`.

### System dependencies

- `tesseract-ocr` must be installed via `apt` (required by `pytesseract` in Lab 1).

### API keys

Several labs require external API keys loaded via `python-dotenv` from `/workspace/.env`:

- `OPENAI_API_KEY` — required for Labs 1, 3, 5 (LLM/VLM reasoning, embeddings)
- `VISION_AGENT_API_KEY` — required for Labs 4a, 4b, 5 (LandingAI ADE platform)

Without these keys, the OCR-only labs (L2, L4) still work locally.

### Gotchas

- Python packages install to `~/.local` (user-level). Ensure `~/.local/bin` is on `PATH`.
- PaddleOCR v3.4+ uses the `predict()` API instead of the deprecated `ocr()` method. The `show_log` and `use_angle_cls` parameters have been removed/renamed.
- PaddleOCR downloads model files (~100 MB) on first use to `~/.paddlex/official_models/`.
- No linter, formatter, or test framework is configured in this repo.
- The `--extra-index-url` in `requirements.txt` points to PaddlePaddle's CPU wheel index.
