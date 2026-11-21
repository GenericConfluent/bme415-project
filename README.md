# Setup

Create a virtual environment and install the project dependencies.

```bash
uv venv
. .venv/bin/activate
uv pip install -e .
```

# Training

```
python scripts/
```

# Squigulator Gen

The essential pieces are:

```bash
squigulator \
  -x dna-r9-prom \
  --bps <avg-speed> \
  --ont-friendly=yes \
  -n <read-number> \
  -r <avg-read-len> \
  -o <current-file-path-blow5> \
  -q <truth-file-path-fasta> \
  -c <alignment-file-path-paf>
```

