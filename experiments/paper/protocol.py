"""Fixed before measurement. All counts use the same input and mask prefix."""
SEEDS = (19417, 19447, 19469, 19489, 19501)
MAIN = {
    "small": ("two",32,1024,4,2),
    "wide": ("two",128,4096,4,2),
    "tall": ("two",256,2048,4,2),
    "triple": ("three",192,3072,6,3),
    "mixed": ("mixed",128,4096,4,2),
    "scale": ("one",128,4096,4,1),
    "full": ("full",128,4096,4,4),
}
SWEEP = ("q2","q3","wide","q6")
READOUTS = {**MAIN, **{f"q{q}":("two",128,4096,q,2) for q in (2,3,6)}}
GQA = {"gqa128":128, "gqa512":512}
WARM, ROUNDS = 5, 25
PILOT_WARM, PILOT_ROUNDS = 3, 11
TOL = 1e-4
