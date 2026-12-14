"""Generate legal static execution plans for a row-major FP32 SwiGLU block."""
from dataclasses import dataclass
from pathlib import Path
import sys

D, R = 1024, 3072

@dataclass(frozen=True)
class Plan:
    name: str
    width: int = R
    rows: int = 0            # 0 means the full M
    down: str = "now"        # now, defer, or distinct
    backend: str = "Apple"
    chunk: int = 2048        # 0 means the whole pointwise expression

    def check(self):
        if self.width <= 0 or R % self.width or self.width % 16:
            raise ValueError("Hidden tiles must divide R and have complete NEON groups")
        if self.rows < 0 or self.chunk < 0 or self.chunk % 16:
            raise ValueError("Illegal pointwise or token tile")
        if self.down not in {"now", "defer", "distinct"}:
            raise ValueError("Invalid consumer placement")
        if self.backend not in {"Apple","MP","Max"}:
            raise ValueError("Unknown GEMM backend")
        if self.backend != "Apple" and (self.width != R or self.rows):
            raise ValueError("External entry points need compact weights")
        if self.down != "now" and self.width == R:
            raise ValueError("A separate hidden buffer requires multiple tiles")

    def emit(self):
        self.check()
        return ('{"%s",%d,%d,%d,%s,%s}' %
                (self.name,self.width,self.rows,self.chunk,self.down,self.backend))

plans = [Plan("whole"), Plan("full_act",chunk=0), Plan("rows64",rows=64),
         Plan("defer512",512,down="defer"), Plan("distinct512",512,down="distinct"),
         Plan("reuse512",512), Plan("reuse1024",1024),
         Plan("mpgemm",backend="MP"), Plan("maxmul",backend="Max")]

def emit():
    assert len({p.name for p in plans})==len(plans)
    return (f'constexpr int D={D}, R={R};\nconstexpr Plan plans[]={{\n'
            + ',\n'.join('    '+p.emit() for p in plans)+'\n};\n')

if __name__=="__main__":
    Path(sys.argv[1]).write_text(emit())
