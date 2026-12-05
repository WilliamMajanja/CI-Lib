"""Reference ECC (secp256k1-like) for comparison."""


class ECCurve:
    def __init__(self, p, a, b, G, n):
        self.p, self.a, self.b = p, a, b
        self.G, self.n = G, n

    def add(self, P, Q):
        if P is None:
            return Q
        if Q is None:
            return P
        x1, y1 = P
        x2, y2 = Q
        if x1 == x2 and (y1 + y2) % self.p == 0:
            return None
        if P == Q:
            lam = (3 * x1 * x1 + self.a) * pow(2 * y1, -1, self.p) % self.p
        else:
            lam = (y2 - y1) * pow(x2 - x1, -1, self.p) % self.p
        x3 = (lam * lam - x1 - x2) % self.p
        y3 = (lam * (x1 - x3) - y1) % self.p
        return (x3, y3)

    def mul(self, k, P):
        R = None
        Qp = P
        while k > 0:
            if k & 1:
                R = self.add(R, Qp)
            Qp = self.add(Qp, Qp)
            k >>= 1
        return R


# secp256k1
P = 2 ** 256 - 2 ** 32 - 977
CURVE = ECCurve(P, 0, 7, (55066263022277343669578718895168534326250603453777594175500187360389116729240,
                          32670510020758816978083085130507043184471273380659243275938904335757337482424), 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F)


class ECDSA:
    def __init__(self, curve=CURVE):
        self.curve = curve

    def keygen(self):
        import random
        d = random.randrange(1, self.curve.n - 1)
        Q = self.curve.mul(d, self.curve.G)
        return d, Q

    def sign(self, d, msg_hash):
        z = msg_hash % self.curve.n
        while True:
            import random
            k = random.randrange(1, self.curve.n - 1)
            R = self.curve.mul(k, self.curve.G)
            r = R[0] % self.curve.n
            if r == 0:
                continue
            s = pow(k, -1, self.curve.n) * (z + r * d) % self.curve.n
            if s != 0:
                return r, s

    def verify(self, Q, msg_hash, sig):
        r, s = sig
        if not (1 <= r < self.curve.n and 1 <= s < self.curve.n):
            return False
        z = msg_hash % self.curve.n
        w = pow(s, -1, self.curve.n)
        u1 = z * w % self.curve.n
        u2 = r * w % self.curve.n
        P = self.curve.add(self.curve.mul(u1, self.curve.G), self.curve.mul(u2, Q))
        return P is not None and P[0] % self.curve.n == r
