"""Prints the Python snippet of the README's Usage section, so that CI can run
it exactly as it is written there."""

from pathlib import Path

readme = Path(__file__).resolve().parents[2] / "README.md"
inside = False
for line in readme.read_text(encoding="utf-8").splitlines():
    if line.startswith("```"):
        if inside:
            break
        inside = line.strip() == "```python"
    elif inside:
        print(line)
