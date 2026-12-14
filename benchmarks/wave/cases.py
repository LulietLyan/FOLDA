"""Frozen inputs, methods and seeds per phase. Standard library only."""
import sys

SEEDS = {"screen": [5101, 5323, 5507]}
SHAPES = {"screen": [
    (256, 1024, 128), (512, 4096, 128), (256, 8192, 64), (128, 16384, 64),
    (128, 16384, 256), (512, 16384, 64),
    (13, 4, 4096, 64, 0), (512, 8, 16384, 64, 0),
    (4096, 2, 4096, 64, 0), (2048, 2, 4096, 128, 1536)]}
ROUNDS = {"screen": (3, 7)}


SEEDS["verify"] = [6029, 6271, 6551, 6763, 6991]
SHAPES["verify"] = [
    (160, 2048, 64), (384, 4096, 192), (320, 6144, 64), (448, 8192, 128),
    (192, 12288, 256), (640, 16384, 64),
    (7, 4, 8192, 128, 0), (384, 8, 16384, 64, 0), (1536, 4, 3072, 64, 768),
    (3072, 2, 6144, 128, 0), (4096, 1, 8192, 128, 2048), (6144, 1, 6144, 64, 0)]
ROUNDS["verify"] = (3, 12)
SEEDS["revisit"] = [7277, 7451, 7699, 7901, 8171]
SHAPES["revisit"] = [(512, 16384, 64), (512, 8, 16384, 64, 0)]
ROUNDS["revisit"] = (3, 12)
SEEDS["address"] = [8387, 8609, 8821, 9011, 9241]
SHAPES["address"] = [(384, 8, 16384, 64, 0), (512, 8, 16384, 64, 0),
                     (1536, 4, 3072, 64, 768)]
ROUNDS["address"] = (3, 12)
SEEDS["period"] = [9461, 9631, 9833, 10009, 10243]
SHAPES["period"] = SHAPES["address"][:2]
ROUNDS["period"] = (3, 12)
SEEDS["pressure"] = [10427, 10631, 10847, 11057, 11257]
SHAPES["pressure"] = [(448, 8, 16384, 64, 0), (640, 8, 16384, 64, 0),
                      (768, 4, 12288, 128, 0), (1792, 4, 3072, 64, 768)]
ROUNDS["pressure"] = (3, 12)
BLOCKS = (128, 96, 64, 48, 32, 16)
BUDGET = 8 << 20


def methods(shape, phase):
    if phase == "pressure":
        return {name: (48 if name == "small" else 128, 16, 1)
                for name in ("low", "recent", "ring", "pair", "small", "acc128")}
    if phase == "period":
        return {name: (128, 16, 1) for name in ("gap", "three", "uneven")}
    if phase == "address":
        return {name: (128, 16, 1) for name in
                ("first", "fixed_tmp", "two", "gap", "three")}
    if len(shape) == 3:
        m = shape[0]
        # block, vector workers, lookahead, per-reader delays, reuse
        variants = dict(whole=(m,), distinct=(16, 0, 0, (), False), s16=(16,),
                        late=(16, 0, 0, (0, 0, 1)), barrier=(16, 0, 0, (0, 0, m//16)),
                        accelerate=None)
        if phase in ("verify", "revisit"):
            variants.update(s64=(64,), p64=(64, 3, 1), p128=(128, 3, 1),
                            fit="fit", wait="wait", fresh="fresh", matrix="matrix")
            return variants
        for b in (32, 48, 64, 96, 128):
            variants[f"s{b}"] = (b,)
            variants[f"p{b}"] = (b, 3, 1)
        variants.update(wait48=(48, 3), wait96=(96, 3), p48fresh=(48, 3, 1, (), False))
        return variants
    if phase in ("verify", "revisit"):
        return dict(acc128=None, acc256=None, old=None, stream=None,
                    p128=(128, 16, 1), compact=(128, 16, 1, None, True),
                    p64=(64, 16, 1, None, True), fit="fit", wait="wait")
    # block, stripe, lookahead
    return dict(acc128=None, acc256=None, old=None, stream=None, serial=(128, 16, 0),
                p128=(128, 16, 1), p64=(64, 16, 1), p96=(96, 16, 1),
                p192=(192, 16, 1), p256=(256, 16, 1))


if __name__ == "__main__":
    print(*SEEDS[sys.argv[1]])
