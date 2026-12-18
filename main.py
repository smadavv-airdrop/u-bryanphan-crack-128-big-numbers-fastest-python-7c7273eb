"""Factor batches of up to 128 integers (2 <= X <= 2**62 - 1) into primes.

Reads the single case file in $MAKEFUN_INPUT_DIR (default /input) and writes the
answers to $MAKEFUN_OUTPUT_DIR (default /output).  Falls back to stdin/stdout
when no input directory exists, so `python3 main.py < sample.txt` works.

Algorithm:
  1. one gcd against the primorial of every prime below 8192 strips all small
     factors in C instead of a Python loop;
  2. deterministic Miller-Rabin (7 bases, valid for every n < 2**64) with a
     base-2 fast path so composites cost a single modular exponentiation;
  3. perfect squares split by isqrt;
  4. everything else: Brent's variant of Pollard's rho, 8 steps unrolled and
     the running product reduced modulo n only once per 8 steps, with the gcd
     taken once per block of m = 512 steps.

Pure standard library, single file, deterministic output.
"""

import os
import sys
from math import gcd, isqrt

LIMIT = 8192


def _sieve(limit):
    flags = bytearray([1]) * limit
    flags[0] = flags[1] = 0
    for i in range(2, isqrt(limit - 1) + 1):
        if flags[i]:
            flags[i * i::i] = bytearray(len(flags[i * i::i]))
    return [i for i in range(limit) if flags[i]]


SMALL_PRIMES = _sieve(LIMIT)
_SMALL_SET = frozenset(SMALL_PRIMES)
_PRIMORIAL = 1
for _p in SMALL_PRIMES:
    _PRIMORIAL *= _p

# Deterministic Miller-Rabin bases for every n < 2**64.
_BASES = (325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    if n < LIMIT:
        return n in _SMALL_SET
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    # base 2 first: almost every composite dies here, at one pow() per number
    x = pow(2, d, n)
    if x != 1 and x != n - 1:
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    for a in _BASES:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def brent(n, c):
    """Return a non-trivial factor of odd composite n, or 0 to retry with c+1."""
    r = 1
    g = 1
    m = 512
    y = 2
    x = ys = 0
    q = 1
    while g == 1:
        x = y
        i = r
        while i >= 8:
            y = (y * y + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            i -= 8
        while i:
            y = (y * y + c) % n
            i -= 1
        k = 0
        while k < r and g == 1:
            ys = y
            lim = m if m < r - k else r - k
            i = lim
            while i >= 8:
                y = (y * y + c) % n
                q = q * (x - y)
                y = (y * y + c) % n
                q = q * (x - y)
                y = (y * y + c) % n
                q = q * (x - y)
                y = (y * y + c) % n
                q = q * (x - y)
                y = (y * y + c) % n
                q = q * (x - y)
                y = (y * y + c) % n
                q = q * (x - y)
                y = (y * y + c) % n
                q = q * (x - y)
                y = (y * y + c) % n
                q = q * (x - y)
                q %= n
                i -= 8
            while i:
                y = (y * y + c) % n
                q = q * (x - y) % n
                i -= 1
            g = gcd(q, n)
            k += m
        r <<= 1
    if g == n:
        g = 1
        while g == 1:
            ys = (ys * ys + c) % n
            g = gcd(x - ys, n)
    return g if g != n else 0


def split(n):
    """Return a non-trivial factor of the composite n."""
    r = isqrt(n)
    if r * r == n:
        return r
    c = 1
    while True:
        d = brent(n, c)
        if 1 < d < n:
            return d
        c += 1


def factor_into(n, out):
    """Append the prime factors of n (which has no prime factor < LIMIT)."""
    stack = [n]
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        if is_prime(m):
            out.append(m)
            continue
        d = split(m)
        stack.append(d)
        stack.append(m // d)


def factor_number(n, out):
    g = gcd(n, _PRIMORIAL)
    if g > 1:
        for p in SMALL_PRIMES:
            if g % p == 0:
                while n % p == 0:
                    n //= p
                    out.append(p)
                if n == 1:
                    return
    if n > 1:
        factor_into(n, out)


def solve(text):
    tokens = text.split()
    count = int(tokens[0])
    out_lines = []
    for i in range(1, count + 1):
        factors = []
        factor_number(int(tokens[i]), factors)
        factors.sort()
        out_lines.append(' '.join(map(str, factors)))
    return '\n'.join(out_lines) + '\n'


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR') or '/input'
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR') or '/output'
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith('.in')]
    except OSError:
        names = []
    if not names:
        sys.stdout.write(solve(sys.stdin.read()))
        return
    name = names[0]
    with open(os.path.join(in_dir, name), 'r') as fh:
        text = fh.read()
    result = solve(text)
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    with open(os.path.join(out_dir, name[:-3] + '.out'), 'w') as fh:
        fh.write(result)


if __name__ == '__main__':
    main()
