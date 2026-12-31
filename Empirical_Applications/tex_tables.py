"""LaTeX p-value tables of the empirical applications (used by the make_tex_tables.py of each application).

One table = rows (outcomes or waves) x five tests of mu_AR = 0:
    t-test, Lee, Lee + IM      existing procedures, from <application>_lee_stata.csv (lee_stata.py; Lee bounds
                               from Stata's leebounds)
    RI                         randomization test of ri_application.py, from <application>_ri_results.csv:
                               heuristic lower bound on its p-value, decisions at 5% and 10% (certified by
                               Step 3 where the bound does not decide); or, with `ri_grid`, the certified
                               p-value of the p-value search (smallest level of a grid at which the test
                               rejects)
    RI (asymptotic)            the same statistic with its normal-based reference distribution
Stars: ** rejects at 5%, * rejects at 10% only.
The tables need \\usepackage{booktabs,threeparttable} and the macro \\AR.
"""

def _true(value):
    return str(value) == 'True' or value is True or value == 1


def stars(reject_05, reject_10):
    return '$^{**}$' if _true(reject_05) else '$^{*}$' if _true(reject_10) else ''


def p_text(p):
    return '$<0.001$' if p < 0.0005 else '%.3f' % p


P_CAP = None      # None: every certified p-value is printed; a number c: values from c on are printed ">= c"


def grid_p_text(p, grid):
    """A certified p-value = the smallest level of the grid at which the test rejects (p <= that level)."""
    if P_CAP is not None and p >= P_CAP - 1e-9:
        return r'$\geq %.2f$' % P_CAP
    if p <= grid + 1e-9:                                # the lowest level of the grid
        return r'$\leq %.2f$' % grid
    return '%.2f' % p


def pvalue_table(names, ours, existing, caption, label, row_header, generated_by, ri_grid=None):
    """names: row labels; ours, existing: the matching rows of the two CSVs (same order as names).
    ri_grid: None (the RI column shows the heuristic lower bound), or the matching rows of the certified
    p-values (columns ri_p_grid, grid); stars then come from the certified p-value. A row whose search is not
    finished has an empty ri_p_grid and, in ri_p_above, the largest level at which the test is known not to
    reject: it is printed as "> level" (or as ">= P_CAP" if P_CAP is set and the level is at least P_CAP minus
    the grid step)."""
    width = max(map(len, names))
    body, pending = [], []
    for i, (name, new, old) in enumerate(zip(names, ours, existing)):
        if ri_grid is None:
            ri_cell = '%.3f' % new.heuristic_p_lower + stars(new.ri_reject_05, new.ri_reject_10)
        else:
            p, grid = float(ri_grid[i].ri_p_grid), float(ri_grid[i].grid)
            if p != p:                                   # search not finished: only "no rejection at `above`"
                above = float(ri_grid[i].ri_p_above)
                assert above >= 0.10 and not _true(new.ri_reject_10), name
                if P_CAP is not None and above + grid >= P_CAP - 1e-9:         # the p-value is at least above + grid >= P_CAP
                    ri_cell = grid_p_text(P_CAP, grid)
                else:
                    ri_cell = '$> %.2f$' % above
                    pending.append('%.2f' % above)
            # the certified p-value must agree with the decisions at 5% and 10% of the main run
            else:
                assert (p <= 0.05 + 1e-9) == _true(new.ri_reject_05) and (p <= 0.10 + 1e-9) == _true(new.ri_reject_10), name
                ri_cell = grid_p_text(p, grid) + stars(p <= 0.05 + 1e-9, p <= 0.10 + 1e-9)
        cells = [p_text(old.t_p) + stars(old.t_reject_05, old.t_reject_10),
                 p_text(old.lee_p) + stars(old.lee_reject_05, old.lee_reject_10),
                 p_text(old.lee_im_p) + stars(old.lee_im_reject_05, old.lee_im_reject_10),
                 ri_cell,
                 p_text(new.normal_p) + stars(new.normal_reject_05, new.normal_reject_10)]
        body.append(name.ljust(width) + ' & ' + ' & '.join(cells) + r' \\')
    any_rejection = any(_true(new.ri_reject_10) for new in ours)
    if ri_grid is None:
        note_a = r'\item[a] Lower bound on the $p$-value of our test.'
    else:
        grid = float(ri_grid[0].grid)
        text = ' '.join(body)
        note_a = (r'\item[a] $p$-value of our test, computed on a grid of significance levels with a step size of %g: the entry is the '
                  r'smallest level of the grid at which the test rejects, so the $p$-value is at most the entry and '
                  r'larger than the entry minus %g.' % (grid, grid))
        if r'$\leq' in text:
            note_a += r' $\leq %.2f$: the test rejects at the lowest level of the grid.' % grid
        if P_CAP is not None and r'$\geq' in text:
            note_a += r' $\geq %.2f$: the $p$-value is at least %.2f.' % (P_CAP, P_CAP)
        for level in pending:
            note_a += (r' $> %s$: the test does not reject at level %s; the smallest level at which it rejects is '
                       r'still being computed.' % (level, level))
    return '\n'.join(
        ['%% Generated by %s -- do not edit by hand.' % generated_by,
         r'% requires \usepackage{booktabs,threeparttable} and the macro \AR',
         r'\begin{table}[htbp]', r'\centering', r'\begin{threeparttable}',
         r'\caption{%s}' % caption, r'\label{%s}' % label, r'\begin{tabular}{l c c c c c}', r'\toprule',
         r' & \multicolumn{3}{c}{Existing procedures} & \multicolumn{2}{c}{Our procedure} \\',
         r'\cmidrule(lr){2-4} \cmidrule(lr){5-6}',
         row_header + r' & $t$-test & Lee & Lee + IM & RI\tnote{a} & RI (asymptotic) \\', r'\midrule']
        + body +
        [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}[flushleft]\footnotesize',
         r'\item \textit{Notes:} Entries are $p$-values for the null hypothesis $\mu_{\AR}=0$;',
         r'$^{**}$ rejects at 5\%, $^{*}$ rejects at 10\% only.',
         r'$t$-test: standard two-sample $t$-test with a normal critical value.',
         r'Lee: Lee-bound procedure as in \texttt{leebounds};',
         r'Lee + IM: the same procedure with the Imbens--Manski (2004) correction.',
         r'RI: our randomization-based test with the type-2 statistic and a pretest level of $\beta = %g$.' % ours[0].beta,
         r'RI (asymptotic): our asymptotic test with the type-2 statistic and a pretest level of $\beta = %g$.' % ours[0].beta,
         note_a + (' Stars mark the levels at which the test rejects.' if any_rejection else ''),
         r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', ''])
