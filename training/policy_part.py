class Policy:
    """Two-layer network that scores each legal step, trained offline by self-play (training/).
    Stored as scaled 16-bit integers: header, then Wg, Wa, b1, W2, b2, w3 by rows."""

    def __init__(self, text):
        raw = zlib.decompress(base64.b85decode(text))
        ng, na, h1, h2 = struct.unpack_from("<4H", raw)
        scales = struct.unpack_from("<7f", raw, 8)
        values = array("h")
        values.frombytes(raw[36:])
        at = 0
        parts = []
        for rows, cols, scale in ((h1, ng, scales[0]), (h1, na, scales[1]), (1, h1, scales[2]),
                                  (h2, h1, scales[3]), (1, h2, scales[4]), (1, h2, scales[5])):
            parts.append([[v * scale for v in values[at + r * cols:at + (r + 1) * cols]] for r in range(rows)])
            at += rows * cols
        self.wg, self.wa, (self.b1,), self.w2, (self.b2,), (self.w3,) = parts
        self.beta = scales[6]

    def scores(self, shared, steps):
        base = [b + sum(map(mul, w, shared)) for w, b in zip(self.wg, self.b1)]
        out = []
        for x in steps:
            h = [max(0.0, s + sum(map(mul, w, x))) for s, w in zip(base, self.wa)]
            h = [max(0.0, b + sum(map(mul, w, h))) for w, b in zip(self.w2, self.b2)]
            out.append(sum(map(mul, self.w3, h)) + self.beta * x[2])
        return out


