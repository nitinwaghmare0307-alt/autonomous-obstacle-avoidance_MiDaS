# Contributing

Thank you for considering a contribution.

## Development setup

1. Fork the repository and create a feature branch.
2. Create and activate a Python virtual environment.
3. Install a compatible PyTorch build for your hardware.
4. Install the project with `python -m pip install -r requirements.txt` and `python -m pip install -e .`.
5. Run the test suite:

```bash
python -m unittest discover -s tests -v
```

## Contribution guidelines

- Keep changes focused and explain the problem they solve.
- Preserve the distinction between relative depth and metric distance.
- Do not describe an unvalidated threshold as accurate or universally reliable.
- Add or update unit tests when changing decision logic.
- Do not commit virtual environments, downloaded model weights, camera recordings, credentials or personal data.
- Document hardware-specific installation steps when they are necessary.
- Clearly identify features that are planned rather than implemented.

## Pull requests

Include a concise summary, motivation, test results and any relevant limitations. For changes to the perception pipeline, include the conditions under which the change was evaluated.
