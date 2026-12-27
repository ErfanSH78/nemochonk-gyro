"""One start command for the three engine programs: it reads the model file and starts the program that runs it.

    python strata_start.py --engines DIR --config CONFIG.json [options of serve.server]

DIR is the output folder of tools/build_engines.py. CONFIG.json is a serve.server config ("args", "env", "host", "port").
A NemoChonk config needs only "args" (with --model FILE), "env", "host" and "port": that program has its own HTTP server.
"""
import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
QWEN = {2560: "strata-flash-next", 2048: "strata-q4-lite"}


def model_kind(path) -> tuple:
    """(architecture, embedding length) of a GGUF file."""
    with open(path, "rb") as f:
        def num(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

        def text():
            return f.read(num("Q")).decode("utf-8", "replace")

        def skip(kind):
            if kind == 8:
                f.seek(num("Q"), 1)
            elif kind == 9:
                item, count = num("I"), num("Q")
                if item in SIZES:
                    f.seek(SIZES[item] * count, 1)
                else:
                    for _ in range(count):
                        skip(item)
            else:
                f.seek(SIZES[kind], 1)

        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path} is not a GGUF file")
        num("I"), num("Q")
        arch = width = None
        for _ in range(num("Q")):
            key, kind = text(), num("I")
            if key == "general.architecture":
                arch = text()
            elif kind == 4 and key.endswith(".embedding_length"):
                width = num("I")
            else:
                skip(kind)
            if arch and width:
                break
        return arch, width


def program(path) -> str:
    if Path(path).is_dir():                     # only NemoChonk loads a folder
        return "strata-nemochonk"
    arch, width = model_kind(path)
    if arch == "nemochonk":
        return "strata-nemochonk"
    if arch == "qwen4exp" and width in QWEN:
        return QWEN[width]
    raise SystemExit(f"{path}: no program here runs {arch} with an embedding length of {width}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engines", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--print", action="store_true", dest="show", help="print the command and stop")
    own, rest = p.parse_known_args(argv)
    cfg = json.loads(Path(own.config).read_text(encoding="utf-8"))
    args = [str(a) for a in cfg["args"]]
    model = args[args.index("--native" if "--native" in args else "--model") + 1]
    name = program(model)
    exe = Path(own.engines).resolve() / (name + (".exe" if os.name == "nt" else ""))
    if not exe.is_file():
        raise SystemExit(f"{exe} is missing: run tools/build_engines.py first")
    env = dict(os.environ)
    if name == "strata-nemochonk":
        env.update({k: str(v) for k, v in (cfg.get("env") or {}).items()})
        cmd = [str(exe), *args]
        for key in ("host", "port"):
            if key in cfg and f"--{key}" not in args:
                cmd += [f"--{key}", str(cfg[key])]
        cmd += rest
    else:
        run = Path(own.config).with_suffix(".run.json")
        if not own.show:
            run.write_text(json.dumps({**cfg, "exe": str(exe)}, indent=1), encoding="utf-8")
        here = str(Path(__file__).resolve().parent)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [here, env.get("PYTHONPATH")]))
        cmd = [sys.executable, "-m", "serve.server", "--engine", "strata", "--config", str(run), *rest]
    if own.show:
        print(json.dumps(cmd))
        return 0
    if os.name != "nt":
        os.execvpe(cmd[0], cmd, env)            # a stop signal reaches the server itself
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
