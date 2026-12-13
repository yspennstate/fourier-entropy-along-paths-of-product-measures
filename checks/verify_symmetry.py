"""Exhaustive checks of the projective action and a small instance of the selector.
The small examples test finite identities, not the large-N asymptotics.
Uses Python 3.10 or later and its standard library.
"""
from itertools import permutations, product
from math import log


def projective_group(q, polynomial):
    def multiply(x, y):
        z = 0
        while y:
            if y & 1:
                z ^= x
            y >>= 1
            x <<= 1
            if x & q:
                x ^= polynomial
        return z

    inv = {i: next(j for j in range(1, q) if multiply(i, j) == 1)
           for i in range(1, q)}

    def divide(x, y):
        return q if y == 0 else multiply(x, inv[y])

    group = set()
    for a, b, c, d in product(range(q), repeat=4):
        if multiply(a, d) == multiply(b, c):
            continue
        image = [divide(multiply(a, t) ^ b, multiply(c, t) ^ d) for t in range(q)]
        group.add(tuple(image + [divide(a, c)]))
    return sorted(group)


def check_group(group, n):
    assert len(group) == n * (n - 1) * (n - 2)
    assert {g[:3] for g in group} == set(permutations(range(n), 3))
    cycle = False
    for g in group:
        assert sorted(g) == list(range(n))
        assert sum(a == b for a, b in enumerate(g)) in {0, 1, 2, n}
        point, orbit = 0, set()
        while point not in orbit:
            orbit.add(point)
            point = g[point]
        cycle |= len(orbit) == n
    assert cycle


def spectrum(values):
    a = list(values)
    m = len(a)
    d = 1
    while d < m:
        for j in range(m):
            if j & d:
                continue
            a[j], a[j + d] = a[j] + a[j + d], a[j] - a[j + d]
        d *= 2
    return [(x / m) ** 2 for x in a]


def run(q, polynomial):
    group = projective_group(q, polynomial)
    n = q + 1
    check_group(group, n)
    full = (1 << n) - 1
    prefix = min(3, n - 1)
    # Select an ordered set of evaluation sites after the prefix.
    data = list(range(n - 1, prefix - 1, -1))[:4]

    def permute(x, g):
        return sum(((x >> k) & 1) << (n - 1 - j) for j, k in enumerate(g))

    def select(x):
        a = max(permute(x, g) for g in group)
        b = max(permute(full ^ x, g) for g in group)
        assert a != b
        w = max(a, b)
        sign = 1 if a > b else -1
        if w >> (n - prefix) == (1 << prefix) - 1:
            bits = [(w >> (n - 1 - i)) & 1 for i in data]
            for j in range(0, len(bits), 2):
                if all(bits[j:j + 2]):
                    sign *= -1
        return sign

    f = [select(x) for x in range(full + 1)]
    for stage in ['selector', 'low_weight_edit']:
        if stage == 'low_weight_edit':
            if n < 8:
                continue
            for x in range(full + 1):
                if x.bit_count() <= 3:
                    f[x] = (1, -1, -1, 1)[x.bit_count()]
                    f[x ^ full] = -f[x]
            for mask in range(1, full):
                if mask.bit_count() < 2:
                    continue
                outside = (full ^ mask) & -(full ^ mask)
                one = mask & -mask
                two = one + ((mask ^ one) & -(mask ^ one))
                assert len({(f[x], f[x | outside]) for x in [0, one, two]}) == 3
        assert sum(f) == 0
        assert all(f[x] == -f[x ^ full] for x in range(full + 1))
        for x, y in enumerate(f):
            for g in group:
                # Matrix permutations use the little-endian input convention.
                gx = sum(((x >> k) & 1) << j for j, k in enumerate(g))
                assert f[gx] == y
        pivots = [sum(f[x] != f[x ^ (1 << i)] for x in range(full + 1))
                  for i in range(n)]
        assert max(pivots) == min(pivots)
        p = spectrum(f)
        assert sum(p) == 1
        assert all(x.bit_count() % 2 or p[x] == 0 for x in range(full + 1))
        influence = sum(x.bit_count() * w for x, w in enumerate(p))
        assert influence == sum(pivots) / len(p)
        entropy = -sum(w * log(w) for w in p if w)
        print(f'N={n}, group={len(group)}, {stage}, H={entropy:.8f}, I={influence:.8f}')


if __name__ == '__main__':
    for args in [(2, 0b11), (4, 0b111), (8, 0b1011)]:
        run(*args)
    print('All finite symmetry, spectral and block checks passed.')
