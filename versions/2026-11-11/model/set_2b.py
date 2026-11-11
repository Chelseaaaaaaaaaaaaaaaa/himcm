"""Q2(b) semi-open station revision using the maintained Q2 implementation.

Run ``python set_2b.py --out PATH --figures PATH``. This compares a whole-box
steady model, a zoned steady model, and a continuous three-zone heat/moisture
model on a common 15/30/15-minute off/on/off schedule. Local fan coverage,
leakage, transported evaporative cooling and post-shutoff carryover are counted
explicitly. Equipment data beyond the PDF are illustrative assumptions.

Importing this module performs no simulation or file writes. Shared model
logic lives in q2_revision.py so this entrypoint and the full runner agree.
"""
from __future__ import annotations

if __package__:
    from .q2_revision import main as _main, _evaluate_dynamic_bundle as evaluate_station
else:
    from q2_revision import main as _main, _evaluate_dynamic_bundle as evaluate_station


def main():
    _main(section="q2b")


if __name__ == "__main__":
    main()
