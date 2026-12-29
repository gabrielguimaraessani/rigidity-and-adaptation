#!/usr/bin/env python3
"""Independent exact checks of geometric examples and hypotheses for the rigidity results in Sections 3–8 of main.pdf.

Use python3 -B rigidity.py for a summary, or add --csv for one row per case.
No input files, third-party libraries, random numbers or floating-point arithmetic.
These are checks of examples and hypotheses, not an enumeration of sign trees.
"""
import argparse
import csv
import sys
from fractions import Fraction
from itertools import combinations, product
from math import comb, gcd, prod

SIZES = (3, 4, 5, 6, 8, 12, 16, 32, 64, 128)
FAMILIES = ("A2", "A3", "A12", "C1", "C24", "C2", "Z2", "B1")


def profile(family, i):
    """Power p of (1+t^2), followed by coefficients of Q in ascending order."""
    if family == "A2" or (family == "A12" and i >= 2):
        return 1, (1,)
    if family == "A3":
        return 2, (1, 1)
    if family in ("A12", "B1"):
        return 1, (1, 1)
    if family == "C1":
        return 1, (-1, 1)
    if family == "C24" and i != 0:
        return 3, (-1, 0, 1)
    if family in ("C24", "C2", "Z2"):
        return 2, (-1, 0, 1)
    raise ValueError(family)


def mul(p, q):
    """Dense integer polynomial multiplication, low-degree coefficient first."""
    a = [0] * (len(p) + len(q) - 1)
    for j, v in enumerate(q):
        if v:
            for i, u in enumerate(p):
                a[i+j] += u*v
    return a


def plus(p, q):
    ans = list(p) + [0] * max(len(q)-len(p), 0)
    for j, v in enumerate(q):
        ans[j] += v
    while len(ans) > 1 and ans[-1] == 0:
        ans.pop()
    return ans


def horner(p, u):
    y = 0
    for a in p[::-1]:
        y = y*u + a
    return y


def axis(family, n):
    """Construct the entire unreduced cleared polynomial along the first axis.

    With x=(s/L,0,...), L=16n^3, the running numerator and denominator represent
    4 L^M P(x) and L^M D(x). Do not cancel their common univariate factors.
    """
    L = 16*n**3
    bias4 = {"A2": -2*n, "A3": -2*n, "A12": -3*n, "B1": -3*n}.get(family, 0)
    N, D = [bias4], [1]
    M, orders, args = 0, [], []
    for i in range(n):
        p, c = profile(family, i)
        assert c[-1] and len(c)-1 < 2*p
        # Evaluate Q at i via the remainder modulo t^2+1.
        assert any(sum(c[d] * (-1)**(d//2) for d in range(k, len(c), 2))
                   for k in (0, 1))
        M += 2*p
        orders.append((2*p-len(c)+1, c[-1]))
        b = 0 if family == "Z2" else i**3
        args.append((p, c, b))
        square = [b*b+L*L, 2*b, 1]
        den, num, power = [1], [0], [1]
        for _ in range(p):
            den = mul(den, square)
        for j, v in enumerate(c):
            num = plus(num, [4*v*L**(2*p-j)*u for u in power])
            power = mul(power, [b, 1])
        N, D = plus(mul(N, den), mul(D, num)), mul(D, den)
    r = min(order for order, _ in orders)
    leaders = [c for order, c in orders if order == r]
    if not bias4:
        assert (len(leaders) == 1 or
                (r % 2 == 0 and all(c*leaders[0] > 0 for c in leaders)) or
                (r == 1 and len(leaders) == n and all(c == 1 for c in leaders)))
    expected = {"A2": 2*n, "A3": 4*n, "A12": 2*n, "B1": 2*n,
                "C1": 2*n-1, "C24": 6*n-4, "C2": 4*n-2, "Z2": 4*n-2}
    assert len(D)-1 == M and D[-1] == 1
    assert len(N)-1 == expected[family] == M-(0 if bias4 else r)
    assert N[-1] == (bias4 if bias4 else 4*L**r*sum(leaders))
    samples = []
    for x in (0, 2):
        value, denominator = Fraction(bias4, 4), Fraction(1)
        for p, c, b in args:
            t = x + Fraction(b, L)
            d = (1+t*t)**p
            denominator *= d
            value += horner(c, t)/d
        assert horner(D, L*x) == denominator*L**M > 0
        assert horner(N, L*x) == 4*L**M*denominator*value
        assert (value+denominator*value)*value > 0
        samples.append(value)
    assert samples[0]*samples[1] < 0
    return M, r, len(N)-1, samples


def det3(a, b, c):
    return (a[0]*(b[1]*c[2]-b[2]*c[1]) - a[1]*(b[0]*c[2]-b[2]*c[0])
            + a[2]*(b[0]*c[1]-b[1]*c[0]))


def det4(a, b, c, d):
    # The first coordinate of each tested row is one.
    assert a[0] == b[0] == c[0] == d[0] == 1
    return det3(*[[v[i]-a[i] for i in range(1, 4)] for v in (b, c, d)])


def base_geometry(n):
    """Triple minors and exact exclusion of a fourth base pole.

    The real part common to a triple gives the monic cubic with these three
    roots after scaling by 16 n^3. Test its coefficients and evaluations.
    Every fourth distinct base node is excluded by the three known roots.
    """
    A = [(1, j, j*j) for j in range(n)]
    for i, j, k in combinations(range(n), 3):
        assert det3(A[i], A[j], A[k]) > 0
        cubic = (-i*j*k, i*j+i*k+j*k, -i-j-k, 1)
        assert horner(cubic, i) == horner(cubic, j) == horner(cubic, k) == 0
    if n < 6:
        return
    # B1. With the last row outside the base three-space, each
    # quadruple containing it is independent. Verify the deletion ranks too.
    A = [a+(int(j == n-1),) for j, a in enumerate(A)]
    for i, j, k in combinations(range(n-1), 3):
        assert det4(A[i], A[j], A[k], A[-1]) != 0
    pair_sums = set()
    for i, j in combinations(range(n), 2):
        v = tuple(x+y for x, y in zip(A[i], A[j]))
        assert v[0] == 2 and v not in pair_sums
        pair_sums.add(v)
        rows = [A[h] for h in range(n-1) if h != i and h != j][:3]
        assert len(rows) == 3 and det3(*rows) != 0
        if j < n-1:
            # Surviving rows span R^4, hence give rank 3 in the quotient.
            assert det4(*rows, A[-1]) != 0
        else:
            # The deleted sum is outside the 3-space of all surviving rows.
            assert v[3] == 1 and det4(*rows, A[-1]) != 0


def zero_offsets(n):
    """Check Z2 by interpolation and by an explicit spanning subgraph.

    For signs ++- the quadratic is i+a(t-s_i)(t-s_j). Its second root
    for value -i must be s_i+s_j-s_k. Check every choice of the odd node,
    including the conjugate triple by symmetry. Use only clean triples
    containing index zero to certify connectivity of the full graph.
    """
    nodes = [2*n*i*i+i for i in range(n)]
    node_set = set(nodes)
    assert len(node_set) == n
    A = [(1, x, x*x) for x in nodes]
    count = 0
    for i, j, k in combinations(range(n), 3):
        assert det3(A[i], A[j], A[k]) != 0
        x, y, z = nodes[i], nodes[j], nodes[k]
        for root, known in ((x+y-z, z), (x+z-y, y), (y+z-x, x)):
            assert root == known or root not in node_set
            count += 2
    assert count == 6*comb(n, 3)
    vertices = {(a, b) for i, j in combinations(range(n), 2)
                for a in (2*i, 2*i+1) for b in (2*j, 2*j+1)}
    edges = {v: set() for v in vertices}
    for j, k in combinations(range(1, n), 2):
        for p, q, r in product((0, 1), repeat=3):
            if p == q == r:
                continue
            a, b, c = p, 2*j+q, 2*k+r
            for left, right in combinations(((a, b), (a, c), (b, c)), 2):
                edges[left].add(right)
                edges[right].add(left)
    seen, stack = set(), [next(iter(vertices))]
    while stack:
        v = stack.pop()
        if v not in seen:
            seen.add(v)
            stack.extend(edges[v] - seen)
    assert seen == vertices and len(seen) == 4*comb(n, 2)
    return count, len(vertices)


def normalized(v):
    d = gcd(*v)
    assert d != 0
    if next(x for x in v if x) < 0:
        d = -d
    return tuple(x//d for x in v)


def exceptions(U):
    """For three-wise independent vectors a partner for each line is unique."""
    lines = {}
    for i, j in combinations(range(len(U)), 2):
        key = normalized(tuple(a+b for a, b in zip(U[i], U[j])))
        used = lines.setdefault(key, set())
        assert i not in used and j not in used
        used.update((i, j))
    return {line for line, used in lines.items() if len(used) == len(U)}


def boundaries():
    # The singular order-one pair sum cancels, but the derivative test fails.
    for x, y in product(range(-5, 6), repeat=2):
        if x*y*(x+y):
            u, v, w = Fraction(1, x), Fraction(1, y), Fraction(-1, x+y)
            assert u*v+v*w+w*u == 0
    # Use x=t and y=t-2. The regular sum at t=0 is
    # 1/(t-2) - 1/(2t-2), with derivative 1/4.
    assert Fraction(-1, 4)+Fraction(2, 4) == Fraction(1, 4)
    # A genuinely exceptional order-one configuration. Offsets can be
    # chosen generically without affecting the projection calculation.
    U = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, -1, -1)]
    assert all(det3(*triple) != 0 for triple in combinations(U, 3))
    assert len(exceptions(U)) == 3 and len(exceptions(U[:2])) == 1
    # A mixed-sign three-profile example where the new-pole restriction
    # really does split. On x-y=2i put x=u+i and y=u-i. The first two
    # denominators are conjugates u^2 +/- 2iu for real integer u. Use
    # integer arithmetic on their sum and product to evaluate 2P on L.
    # Degrees <= (4,2) in (u,z) make a 5 by 3 grid an identity test.
    for u, z in product(range(-2, 3), range(-1, 2)):
        dsum, dproduct = 2*u*u, (u*u)**2 + (2*u)**2
        twice_P = 2*dsum*(1+z*z) - dproduct
        assert twice_P == u*u*(2*z-u)*(2*z+u)
    assert 2-Fraction(1, 2) > 0 > Fraction(2, 5)-Fraction(1, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", action="store_true")
    opt = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without Python's -O or -OO option.")
    boundaries()
    rows = []
    for n in SIZES:
        base_geometry(n)
        count, vertices = zero_offsets(n)
        assert not exceptions([(1, i, i*i) for i in range(n)])  # C1
        for family in FAMILIES:
            if family == "B1" and n < 6:
                continue
            M, r, deg, (g0, g2) = axis(family, n)
            rows.append((family, n, M, r, deg, "+" if g0 > 0 else "-",
                         "+" if g2 > 0 else "-", count if family == "Z2" else "",
                         vertices if family == "Z2" else ""))
            if (family, n) == ("Z2", 128):
                assert (M, r, deg, g0, g2) == (512, 2, 510, -128, Fraction(384, 25))
    if opt.csv:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(("family", "n", "M", "r", "degree", "sign_at_0",
                         "sign_at_2e1", "mixed_clean_triples", "connected_vertices"))
        writer.writerows(rows)
    else:
        print(f"PASS: {len(rows)} independent exact family cases, sizes {SIZES}.")
        print("Z2 n=128: M=512, r=2, degree=510, g(0)=-128, g(2e1)=384/25.")
        print(f"Z2 n=128: {count} clean mixed triples, {vertices} signed pairs, 1 component.")
        print("Width follows from the proof. No sign-tree enumeration performed.")


if __name__ == "__main__":
    main()
