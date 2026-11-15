"""System-wide GPU broker daemon (spec section 5.4).

Implemented in milestone 2. The entry point exists now so packaging and
service files can reference it.
"""

from __future__ import annotations

import sys


def main() -> int:
    """Run the GPU broker in the foreground."""
    print(
        "gpu-broker: the system-wide broker is not implemented yet (milestone 2); "
        "supervisors currently allocate GPUs in-process",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
