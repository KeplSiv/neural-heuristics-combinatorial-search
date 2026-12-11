# Contributing

This repository is currently maintained as a research artifact rather than a production solver package.

## Before changing code

1. Read `docs/ARCHITECTURE.md` and `docs/LIMITATIONS.md`.
2. Keep the transition engine, training targets, and search metrics separate.
3. State whether a reported move count is HTM or QTM.
4. Never describe scramble length as exact distance unless an exact table proves it.
5. Preserve seeded raw JSON outputs when changing a published number.

## Local checks

```bash
python -m unittest discover -s tests -v
cd davi
python cube_np.py
```

Long training and benchmark jobs are not part of the fast test suite. Record the command, seed, hardware, wall time, and output file for any new experiment.

## Result changes

If a change affects a headline number:

- add a new result artifact instead of overwriting the old one;
- document the old and new protocols;
- update `docs/RESULTS.md` and `docs/LIMITATIONS.md` together;
- report null results and failed runs, not only improvements.

## Large artifacts

Do not commit virtual environments, model checkpoints, exact perimeters, or enumeration caches. The `.gitignore` excludes them. If the repository is later published, distribute large artifacts through a versioned release or external artifact store with SHA-256 checksums.
