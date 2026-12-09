"""Fill report/report.md.in from results/*.json and turn it into one self-contained HTML file.

``{{fig3.key}}`` is the value of ``key`` in results/fig3.json (nested objects add dotted
levels); ``{{fig3.key:.1f}}`` formats it. An unknown key is an error.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z0-9_.\-]+)\s*(?::([^{}]*))?\}\}")
MINUS = "−"


def flatten(tree: dict, prefix: str) -> dict:
    flat = {}
    for key, value in tree.items():
        if isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def load_results(directory: Path) -> dict:
    values = {}
    for path in sorted(directory.glob("*.json")):
        values.update(flatten(json.loads(path.read_text()), path.stem + "."))
    return values


def render(text: str, values: dict) -> str:
    unknown = []

    def fill(match: re.Match) -> str:
        key, spec = match.group(1), (match.group(2) or "").strip()
        if key not in values:
            unknown.append(key)
            return match.group(0)
        value = values[key]
        out = format(value, spec)
        if isinstance(value, (int, float)) and out.startswith("-"):
            out = MINUS + out[1:]
        return out

    filled = PLACEHOLDER.sub(fill, text)
    if unknown:
        raise KeyError("unknown key(s): " + ", ".join(dict.fromkeys(unknown)))
    return filled


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--template", type=Path, default=Path("report/report.md.in"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    try:
        text = render(args.template.read_text(), load_results(args.results))
    except KeyError as error:
        print(f"build_report: {args.template}: {error.args[0]}", file=sys.stderr)
        return 1
    markdown = args.template.with_suffix("")  # report.md.in -> report.md
    markdown.write_text(text)
    subprocess.run(
        [
            "pandoc", str(markdown),
            "--from=markdown", "--to=html5", "--standalone", "--embed-resources", "--mathml",
            f"--css={args.template.parent / 'style.css'}",
            f"--resource-path={args.template.parent}",
            f"--output={markdown.with_suffix('.html')}",
        ],
        check=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
