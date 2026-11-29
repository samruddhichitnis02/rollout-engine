"""Allows `python -m rollout_engine ...` as an alternative to the `rollout-engine` command."""

import sys

from rollout_engine.cli import main

sys.exit(main())
