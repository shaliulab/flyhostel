"""Stage markers of integrate-human-annotations / save-human-annotations.

Steps without a progress bar (writing tables, building the report) can take many minutes on a long
recording with many flies: each prints one line `@@STAGE <what>` on stdout, flushed at once, which
idtrackerai-validator shows as the job's current step (its progress bar otherwise sits at 99 %).
"""
import logging
import sys

logger = logging.getLogger(__name__)

MARKER = "@@STAGE"


def stage(text):
    """Announce the step starting now (one line, also in the log file)."""
    print(f"{MARKER} {text}", file=sys.stdout, flush=True)
