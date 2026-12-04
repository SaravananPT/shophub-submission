import asyncio
import sys

from eval.harness import main

sys.exit(asyncio.run(main()))
