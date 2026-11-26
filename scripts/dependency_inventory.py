"""Export installed package identifiers only, without paths, indexes or secrets."""
import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import re


def inventory():
    rows = []
    for distribution in metadata.distributions():
        name, version = distribution.metadata.get('Name', ''), distribution.version
        if name.lower().replace('_', '-') == 'modelbench-local':
            continue  # Local application source is covered by code review, not PyPI.
        if (not re.fullmatch(r'[a-zA-Z0-9_.-]+', name)
                or not re.fullmatch(r'[a-zA-Z0-9_.+!-]+', version)):
            raise ValueError('Invalid package identifier')
        rows.append({'name': name, 'version': version, 'advisory_version': version.split('+', 1)[0]})
    return sorted(rows, key=lambda row: row['name'].lower())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Requirements snapshot; a JSON version record is written beside it')
    args = parser.parse_args()
    rows = inventory()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(''.join(f"{r['name']}=={r['advisory_version']}\n" for r in rows), encoding='utf-8')
    args.output.with_suffix('.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print(json.dumps({'packages': len(rows), 'scope': 'installed environment; local modelbench source excluded'}))


if __name__ == '__main__':
    main()
