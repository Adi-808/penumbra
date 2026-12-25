# By Aditeya Natarajan.
"""Regenerate every result. Usage: python scripts/reproduce.py [stage ...]   (default: all)"""
import sys
import time
from penumbra import campaign

if __name__ == "__main__":
    campaign.RESULTS.mkdir(exist_ok=True)
    names = sys.argv[1:] or [*campaign.STAGES, "figures", "telemetry"]
    for name in names:
        t = time.time()
        if name == "figures":
            from penumbra import figures
            figures.main()
        elif name == "telemetry":
            from penumbra import telemetry
            telemetry.main()
        else:
            campaign.STAGES[name]()
        print(f"{name}: {time.time() - t:.0f} s", flush=True)
