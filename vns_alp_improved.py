"""
Backward-compatible module alias for vns_alp.py (referenced as vns_alp_improved.py in Report §4.6).
"""
from vns_alp import *  # noqa: F401, F403
from vns_alp import main

if __name__ == "__main__":
    main()
