"""Banerjee, Duflo & Sharma: Step 3 of one outcome at one level and direction for ONE number of
always-reporters (na), its Block-3 subproblems solved in parallel and saved one by one (../step3_one_na.py).

Used by search_driver.py, which runs every level of the p-value search this way (Dec 2026 rerun).

Usage:  python run_one_na.py <case_id> <level> <ge|le> <na> [--workers 10]
        e.g.  python run_one_na.py 13 0.46 ge 812      (case ids: python run_ri.py list)
        python run_one_na.py 13 0.46 ge 812 --cell 3 [--pieces 8]
            one grid cell only, whole or cut into pieces (for cells that need more than a day job)
        python run_one_na.py status <case_id> <level> <ge|le> [--write]
            where the level stands, na by na; --write saves the Step-3 file of the level once it is decided
Output: $BDS_OUT/ri/<case>_step3_level_<aaa>_<ge|le>_na/na_<na>.json  (+ one file per subproblem)
"""
import argparse
import sys

from run_ri import CASES, OUT, load_case         # run_ri puts Empirical_Applications on the path

from step3_one_na import level_status, run_one_na

if __name__ == '__main__':
    if sys.argv[1:2] == ['status']:
        parser = argparse.ArgumentParser()
        parser.add_argument('case_id', type=int, choices=range(1, len(CASES) + 1))
        parser.add_argument('level', type=float)
        parser.add_argument('direction', choices=['ge', 'le'])
        parser.add_argument('--write', action='store_true')
        args = parser.parse_args(sys.argv[2:])
        level_status(CASES[args.case_id - 1][0], OUT, args.level, 'r1>=r0' if args.direction == 'ge' else 'r1<=r0',
                     write=args.write)
        sys.exit()
    parser = argparse.ArgumentParser()
    parser.add_argument('case_id', type=int, choices=range(1, len(CASES) + 1))
    parser.add_argument('level', type=float)
    parser.add_argument('direction', choices=['ge', 'le'])
    parser.add_argument('na', type=int)
    parser.add_argument('--workers', type=int, default=10, help='subproblems solved at a time (2 cores each)')
    parser.add_argument('--cell', type=int, default=None, help='work on this one grid cell only')
    parser.add_argument('--pieces', type=int, default=0, help='with --cell: cut the cell into this many pieces')
    args = parser.parse_args()
    name, label, Y, D, R = load_case(args.case_id)
    run_one_na(name, Y, D, R, OUT, args.level, 'r1>=r0' if args.direction == 'ge' else 'r1<=r0', args.na,
               args.workers, cell=args.cell, pieces=args.pieces)
