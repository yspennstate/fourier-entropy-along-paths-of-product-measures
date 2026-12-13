"""Reproducible finite checks of both interpolations using explicit matrices.
Requires Python 3.10+ and NumPy. Assertions do not prove asymptotic bounds.
"""
from itertools import permutations, product
from math import log, pi
import numpy as np


def xlogx(y):
    return y * np.log(np.maximum(y, 1.e-300))


def walsh(n):
    w = np.array([[1.]])
    for _ in range(n):
        w = np.kron(w, [[1., 1.], [1., -1.]])
    return w


def apply(a, mat, axis):
    return np.moveaxis(np.tensordot(mat, a, axes=(1, axis)), 0, axis)


def axis_mass(p):
    return np.array([np.take(p, 1, axis=i).sum() for i in range(p.ndim)])


def rows(a, t, skip=-1, classical=False):
    z = a * a if classical else a
    for j, u in enumerate(t):
        if j == skip:
            continue
        if classical:
            op = [[1., u], [0., 1.-u]]
        else:
            op = np.array([[1., np.sqrt(u)], [1., -np.sqrt(u)],
                           [0., np.sqrt(2.*(1.-u))]]) / np.sqrt(2.)
        z = apply(z, op, j)
    return z


def potential(a, t, classical=False):
    p = rows(a, t, classical=classical)
    if not classical:
        p = p ** 2
    assert abs(p.sum() - 1) < 1.e-11
    s = 1. - t
    I = axis_mass(a*a)
    return xlogx(p).sum() - xlogx(s) @ I + (0 if classical else
                                           log(2.) * (len(t) - s @ I))


def positive(a, t, i):
    u, v = np.moveaxis(rows(a, t, i), i, 0)
    u, v = abs(u[v != 0]), abs(v[v != 0])
    P = np.dot(v*v, np.log1p((u/v)**2))
    if t[i] == 0:
        return P, None
    z = u / (v * np.sqrt(t[i]))
    k = xlogx(1+z) + (1-z) * np.log(np.maximum(abs(1-z), 1.e-300))
    assert np.all(k >= np.log1p(z*z) - 1.e-7)
    return P, np.dot(v*v, k)


def classical_rates(a, t, i):
    u, v = np.moveaxis(rows(a, t, i, True), i, 0)
    u, v = u[v > 0], v[v > 0]
    G = np.dot(v, np.log1p(u/v))
    L = np.dot(v, np.log1p(u/v/t[i]))
    return G, L


def rotate(a, theta, skip=-1):
    z = a
    for j, u in enumerate(theta):
        if j == skip:
            continue
        c, s = np.cos(u), np.sin(u)
        z = apply(z, [[c, -s], [s, c]], j)
    return z


def angle_entropy(a, v):
    total = 0.
    for signs in product([-1, 1], repeat=a.ndim):
        total -= xlogx(rotate(a, v * np.asarray(signs)) ** 2).sum()
    return total / a.size + np.sum(xlogx(np.sin(v)**2) + xlogx(np.cos(v)**2))


def hprime(v):
    return np.sin(2*v) * (np.log(np.maximum(np.cos(v)**2, 1.e-300)) -
                          np.log(np.maximum(np.sin(v)**2, 1.e-300)))


def angular_rate(a, v, i):
    total = 0.
    for signs in product([-1, 1], repeat=a.ndim):
        u, w = np.moveaxis(rotate(a, v * np.asarray(signs), i), i, 0)
        b = np.arctan2(np.minimum(abs(u), abs(w)), np.maximum(abs(u), abs(w)))
        z = v[i]
        d = hprime(z) - (hprime(z+b) + hprime(z-b))/2
        assert np.min(d) > -1.e-11
        total += ((u*u + w*w)*d).sum()
    return total / a.size


def interior():
    rng = np.random.default_rng(20261213)
    errors = np.zeros(3)
    count = 0
    for n in range(1, 7):
        for _ in range(6):
            a = ((walsh(n) @ rng.choice([-1, 1], 2**n)) / 2**n).reshape((2,)*n)
            I = axis_mass(a*a)
            H = -xlogx(a*a).sum()
            t = rng.uniform(.06, .94, n)
            v = rng.uniform(.02, .77, n)
            assert abs(potential(a, np.zeros(n)) + H) < 1.e-11
            assert abs(potential(a, np.ones(n))) < 1.e-11
            assert abs(angle_entropy(a, np.zeros(n)) - H) < 1.e-11
            assert abs(angle_entropy(a, np.full(n, pi/4))) < 1.e-11
            for i in range(n):
                count += 1
                P, K = positive(a, t, i)
                G, L = classical_rates(a, t, i)
                assert -1.e-10 <= P <= G + 1.e-10 and G <= L + 1.e-10
                assert -1.e-10 <= K-P <= I[i]*(2.-log(t[i])) + 1.e-10
                diff = np.eye(n)[i] * 1.e-6
                for j, rate in enumerate([K, L]):
                    slope = (potential(a, t+diff, bool(j)) -
                             potential(a, t-diff, bool(j))) / 2.e-6
                    err = abs(slope - rate - I[i]*(1+log(t[i])))
                    errors[j] = max(errors[j], err)
                slope = (angle_entropy(a, v+diff) - angle_entropy(a, v-diff))/2.e-6
                errors[2] = max(errors[2], abs(slope + angular_rate(a, v, i)))
    print(f'Interior coordinates tested = {count}')
    print('Largest absolute derivative errors (positive, classical, angular)')
    print(' '.join(f'{x:.3g}' for x in errors))
    assert np.max(errors) < 2.e-7


def extremizers():
    for n in range(1, 5):
        m = 2**n
        # Fix the first truth-table value. Negating a sign has no effect.
        codes = np.arange(2**(m-1), dtype=np.uint64)[:, None]
        f = 1. - 2.*((codes >> np.arange(m, dtype=np.uint64)) & 1)
        a = (f @ walsh(n)) / m
        H = -xlogx(a*a).sum(axis=1)
        I = (a*a) @ np.array([k.bit_count() for k in range(m)])
        ratio = np.divide(H, I, out=np.zeros_like(H), where=I > 0)
        C = ratio.max()
        winners = np.flatnonzero((I > 0) & (abs(ratio - C) < 1.e-11))
        largest = 0.
        paths = 0
        for j in winners:
            z = a[j].reshape((2,)*n)
            influence = axis_mass(z*z)
            cache = {}
            for order in permutations(range(n)):
                visited = 0
                t = np.zeros(n)
                total = error = 0.
                for i in order:
                    key = (visited, i)
                    if key not in cache:
                        cache[key] = positive(z, t, i)[0]
                    P = cache[key]
                    total += P
                    error += abs(P - C*influence[i])
                    t[i] = 1.
                    visited |= 1 << i
                assert H[j] - 3*I[j] - 1.e-9 <= total <= H[j] + 1.e-9
                assert error <= 7*I[j] + 1.e-9
                largest = max(largest, error/I[j])
                paths += 1
        print(f'n={n}, C={C:.9f}, maximizing signs up to negation={len(winners)}, '
              f'ordered paths={paths}, max deviation / I={largest:.9f}')


if __name__ == '__main__':
    interior()
    extremizers()
    print('All finite interpolation checks passed.')
