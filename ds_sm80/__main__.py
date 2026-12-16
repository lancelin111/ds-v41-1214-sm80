"""Module entrypoint for `python3 -m ds_sm80`."""

import sys
from .cli import main

if __name__ == "__main__":
    sys.exit(main())
