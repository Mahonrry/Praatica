"""Permite abrir Praatica con ``python -m praatica``."""

import sys

from .app import main

if __name__ == "__main__":
    sys.exit(main())
