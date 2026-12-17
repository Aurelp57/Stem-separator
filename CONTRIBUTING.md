# Contributing

Thanks for your interest! Every contribution helps: bug reports, ideas, documentation,
translations, code.

## Reporting a bug or asking for a feature

Open an [issue](https://github.com/aurelp57/stem-separator/issues/new/choose) and pick
the template. For bugs, the output of `uv run stem-separator --version` and
`uv run stem-separator --list-devices` saves a lot of back and forth.

Please don't attach copyrighted songs; a short description of the file (format,
sample rate, length) or a few seconds you made yourself is enough.

## Setting up a development environment

1. Install [uv](https://docs.astral.sh/uv/) and git.
2. Fork the repository on GitHub, then:

   ```sh
   git clone https://github.com/<you>/stem-separator.git
   cd stem-separator
   uv sync          # creates .venv with the app and the dev tools
   uv run pytest    # should pass in a few seconds
   ```

3. Run the app from your checkout with `uv run stem-separator-gui` or
   `uv run stem-separator --help`.

## Making a change

- Create a branch: `git switch -c fix-something`.
- Keep changes focused: one pull request per topic.
- Add or update tests in `tests/`. Most tests use a tiny random model (see
  `tests/conftest.py`), so they need neither a GPU nor a download.
- Before pushing:

  ```sh
  uv run ruff format .
  uv run ruff check .
  uv run pytest
  ```

- If you change behaviour users can see, update `README.md` and, for design changes,
  `docs/architecture.md`.
- Open a pull request and describe what changes and why. CI runs the checks on Linux,
  Windows and macOS.

Tests that download and run the real model are skipped by default; run them with
`uv run pytest -m real_model` when you touch the separation code.

## Code style

- Python ≥ 3.10 syntax, type hints on public functions, docstrings explaining *why*.
- Formatting and linting by [ruff](https://docs.astral.sh/ruff/) (configured in
  `pyproject.toml`).
- User-facing text: short, plain English, no jargon when a musician's word exists.
- Keep heavy imports (`torch`, `demucs`) inside functions so the app starts fast.

## Where to start

Look at the issues labelled **good first issue**, or at the
[roadmap](docs/roadmap.md). If you plan something big, open an issue first so we can
agree on the approach.

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md). Be kind.

## License

By contributing, you agree that your contributions are released under the
[MIT license](LICENSE).
