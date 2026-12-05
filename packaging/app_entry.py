"""Entry point of Behsard.exe (PyInstaller)."""

import multiprocessing
import sys

from behsard.launcher import main

if __name__ == "__main__":
    # the parallel stamp readers are child processes of this exe
    multiprocessing.freeze_support()
    sys.exit(main())
