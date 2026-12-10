"""Check that an image's SBOM lists every package requirements.txt names.

    python3 scripts/check_sbom.py SBOM.spdx.json [requirements.txt]

The release workflow (.github/workflows/release.yml) runs it on the SPDX SBOM
it generates for the image, before the image is signed: an SBOM that lists no
Python package, or misses one this tree requires, means the scan read the
wrong image or failed quietly, and the workflow stops there.

A requirement counts as listed only when a package with a ``pkg:pypi/``
package URL of that name appears in the SBOM; a package's bare name does not
count, so a non-Python package cannot stand in for a Python one. Names compare
as PyPI compares them: case-insensitive, with runs of ``-``, ``_`` and ``.``
equal.

Exits 0 when every requirement is listed, 1 when one is missing or the SBOM
lists no Python package, and 2 when a file cannot be read.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def normalize(name: str) -> str:
    """A package name as PyPI compares it (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def requirements(text: str) -> list[str]:
    """The package names a requirements file installs, in file order.
    Comments, blank lines and pip options (``-r``, ``--index-url``) name none."""
    names = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = _NAME.match(line)
        if match:
            names.append(normalize(match.group(1)))
    return names


def python_packages(sbom: dict) -> set[str]:
    """The Python packages an SPDX JSON document lists, by normalized name.
    Only ``pkg:pypi/`` package URLs count; package names alone are ignored."""
    found = set()
    for package in sbom.get("packages") or []:
        for ref in package.get("externalRefs") or []:
            locator = str(ref.get("referenceLocator", ""))
            if locator.startswith("pkg:pypi/"):
                found.add(normalize(locator[len("pkg:pypi/"):].split("@", 1)[0].split("?", 1)[0]))
    return found


def missing(sbom: dict, required: list[str]) -> list[str]:
    """The required packages the SBOM does not list."""
    listed = python_packages(sbom)
    return [name for name in required if name not in listed]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sbom", help="the SBOM, SPDX JSON")
    parser.add_argument("requirements", nargs="?", default="requirements.txt")
    args = parser.parse_args(argv)
    try:
        with open(args.sbom, encoding="utf-8") as f:
            sbom = json.load(f)
        with open(args.requirements, encoding="utf-8") as f:
            required = requirements(f.read())
    except (OSError, ValueError) as exc:
        print(f"check_sbom: cannot read {exc}", file=sys.stderr)
        return 2
    listed = python_packages(sbom)
    if not listed:
        print(f"check_sbom: {args.sbom} lists no Python package; the scan read nothing", file=sys.stderr)
        return 1
    if not required:
        print(f"check_sbom: {args.requirements} names no package; nothing to check against", file=sys.stderr)
        return 1
    gone = missing(sbom, required)
    if gone:
        print(f"check_sbom: {args.sbom} does not list {', '.join(gone)}", file=sys.stderr)
        return 1
    print(f"check_sbom: all {len(required)} requirements listed among {len(listed)} Python packages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
