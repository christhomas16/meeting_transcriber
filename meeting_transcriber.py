#!/usr/bin/env python3
"""Meeting Transcriber: record a meeting, get a speaker-labeled transcript.

Usually started with ./run.sh, which sets up the environment. See README.md.
"""

import sys

from transcriber.cli import main

if __name__ == "__main__":
    sys.exit(main())
