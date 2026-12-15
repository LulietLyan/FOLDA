"""Save assembly for the experimental custom op in a trusted local build."""
from pathlib import Path
import json
import shlex
import subprocess

commands = json.loads(Path("build/compile_commands.json").read_text())
entry, = [c for c in commands if c["file"].endswith("/src/ggml.cpp")
          and "CMakeFiles/llama.dir/ggml.cpp.o" in c["command"]]
cmd = shlex.split(entry["command"])
assert cmd[-4]=="-o" and cmd[-2]=="-c" and cmd[-1]==entry["file"]
subprocess.run(cmd[:-4]+["-S",cmd[-1],"-o",str(Path("ggml.s").resolve())],
               cwd=entry["directory"],check=True)
