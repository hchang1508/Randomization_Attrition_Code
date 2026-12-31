"""Field, Pande, Papp & Rigol: collect the randomization-test results into one table.

Reads   OUT/ri/<case name>.json            (run_ri.py)
Writes  output_table/fppr_ri_results.csv, one row per outcome:
        heuristic_p_lower                  heuristic lower bound on the p-value of the randomization test
        normal_p, normal_reject_05/_10     normal-based test: p-value and decisions at 5% and 10%
        ri_reject_05/_10                   randomization test: decisions at 5% and 10%
        ri_decided_by_05/_10               how each decision was reached (heuristic bound or Step 3)

Usage:  FPPR_OUT=<output root of the runs> python make_table.py
"""
import os

from run_ri import CASES, HERE, OUT          # run_ri puts Empirical_Applications on the path

from ri_application import collect

if __name__ == '__main__':
    collect([name for name, _, _ in CASES], OUT, os.path.join(HERE, 'output_table', 'fppr_ri_results.csv'))
