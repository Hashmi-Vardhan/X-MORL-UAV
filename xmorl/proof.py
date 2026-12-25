"""Proof obligations over real-valued slab intervals. Run with python -m xmorl.proof."""

import z3 as z


def prove(label, assumptions, negation):
    solver = z.SolverFor("QF_NRA")
    solver.add(*assumptions, negation)
    status = solver.check()
    if status != z.unsat:
        raise AssertionError((label, status))
    print("UNSAT  " + label)


def main():
    p, d, l, h, t, a, b = z.Reals("p d l h t a b")
    domain = [l <= h, t >= 0, t <= 1]
    inside = z.And(p + d * t >= l, p + d * t <= h)
    # a,b are the sorted entry and exit parameters of one inflated slab.
    for sign in [1, -1]:
        lo, hi = (l, h) if sign == 1 else (h, l)
        prove(
            f"slab sign {sign}",
            domain + [sign * d > 0, p + d * a == lo, p + d * b == hi, inside],
            z.Or(t < a, t > b),
        )
    prove(
        "parallel outside excludes contact",
        domain + [d == 0, inside],
        z.Or(p < l, p > h),
    )
    low = [z.Real("lo" + str(i)) for i in range(3)] + [z.RealVal(0)]
    high = [z.Real("hi" + str(i)) for i in range(3)] + [z.RealVal(1)]
    # A parallel inside axis contributes no finite constraint and may use [0,1].
    prove(
        "disjoint slab intervals exclude any swept contact",
        [i <= t for i in low] + [i >= t for i in high],
        z.Or([i > j for i in low for j in high]),
    )
    prove(
        "convex flight bounds",
        domain + [p >= l, p <= h, p + d >= l, p + d <= h],
        z.Not(inside),
    )
    c1, c2, hold = z.Bools("candidate_unsafe backup_unsafe hold_unsafe")
    prove(
        "guard chooses a safe segment given a safe current point",
        [z.Not(hold)],
        z.If(c1, z.If(c2, hold, c2), c1),
    )


if __name__ == "__main__":
    main()
