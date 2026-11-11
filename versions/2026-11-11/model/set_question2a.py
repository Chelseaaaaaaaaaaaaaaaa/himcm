"""Q2(a) bus-shelter comparison using the maintained Q2 implementation.

Run ``python set_question2a.py --out PATH --figures PATH``. The supplied PDF's
0.25/1.2/2.5 ``kW/hr`` entries are interpreted as rated electrical kW. The
3/5/8°C effects are maxima; weather, footprints and attendance are explicitly
assumed scenarios. No unique system ranking follows from the table alone.

Importing this module performs no simulation or file writes. Shared model
logic lives in q2_revision.py so this entrypoint and the full runner agree.
"""
from __future__ import annotations

if __package__:
    from .q2_revision import main as _main, _run_q2a as evaluate_shelter
else:
    from q2_revision import main as _main, _run_q2a as evaluate_shelter


def main():
    _main(section="q2a")


if __name__ == "__main__":
    main()
