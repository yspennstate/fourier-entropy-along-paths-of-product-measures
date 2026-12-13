"""Test the energy and entropy comparisons for changing the sign on a set.
The set and signs here are general. The identities in Section 6.1 do not
require the group assumptions. This does not test limiting assertions.
Python 3.10+ and NumPy are required.
"""
from math import log
import numpy as np
from verify_paths import walsh, xlogx


def stats(a):
    p = a*a
    return -xlogx(p).sum(), sum(k.bit_count()*v for k, v in enumerate(p))


def mean_stats(a, b):
    return np.mean([stats(a+b), stats(a-b)], axis=0)


def check():
    rng = np.random.default_rng(13122026)
    worst = 0.
    count = 0
    for n in range(1, 10):
        size = 2**n
        W = walsh(n)/size
        for _ in range(100):
            mask = np.zeros(size)
            mask[rng.choice(size, int(rng.integers(1, size)), replace=False)] = 1
            p = mask.mean()
            h = -p*log(p) - (1.-p)*log(1-p)
            B = rng.choice([-1., 1.], size)
            a = W @ (rng.choice([-1., 1.], size)*mask)
            r = W @ (B*mask)
            q = W @ (B*(1.-mask))
            e = W @ mask
            he, ie = stats(e)
            ha, ia = stats(a)
            hq, iq = stats(q)
            hr, ir = stats(r)
            assert ie <= ir + 1.e-10
            lhs = mean_stats(q,a) - mean_stats(q,r)
            assert abs(lhs[1] - ia + ir) < 1.e-10
            for t in [a, r]:
                ht, it = stats(t)
                hav, iav = mean_stats(q, t)
                assert abs(iav-iq-it) < 1.e-10
                gap = hq+ht-hav
                assert -1.e-10 <= gap <= h+2*p + 1.e-10
                worst = max(worst, gap/(h+2*p))
            # The extra sign input occupies the high binary digit.
            hb, ib = stats(np.r_[e,a]/2)
            assert abs(4*hb - ha - he - 2*p*log(4)) < 1.e-10
            assert abs(4*ib - ia - ie - p) < 1.e-10
            # The distance estimate in Section 7 permits arbitrary signs.
            F = q + a
            b = q + r
            u = F - b
            mass = u @ u
            H = stats(F)[0]
            if mass > 0:
                upper = 2*(stats(b)[0] + mass*n*log(2) +
                           (1+mass)*log(1+mass)-mass*log(mass))
                assert H <= upper + 1.e-10
            count += 1
    print(f'Four-sign trials = {count}, largest merge loss / bound = {worst:.9f}')
    print('All finite local comparisons passed.')


if __name__ == '__main__':
    check()
