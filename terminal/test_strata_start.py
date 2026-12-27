import json
import struct
import tempfile
import unittest
from pathlib import Path

import strata_start as s


def gguf(path, arch, width):
    def text(t):
        return struct.pack("<Q", len(t)) + t.encode()
    kv = [text("general.architecture") + struct.pack("<I", 8) + text(arch),
          text("x.names") + struct.pack("<IIQ", 9, 8, 2) + text("a") + text("bc"),
          text("x.numbers") + struct.pack("<IIQ", 9, 5, 3) + struct.pack("<iii", 1, 2, 3),
          text(arch + ".embedding_length") + struct.pack("<II", 4, width)]
    Path(path).write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))


class Start(unittest.TestCase):
    def test_program_by_model(self):
        with tempfile.TemporaryDirectory() as d:
            m = Path(d) / "m.gguf"
            for arch, width, want in [("nemochonk", 4096, "strata-nemochonk"), *(("qwen4exp", w, n) for w, n in s.QWEN.items())]:
                gguf(m, arch, width)
                self.assertEqual(s.program(m), want)
            gguf(m, "qwen4exp", 77)
            with self.assertRaises(SystemExit):
                s.program(m)

    def test_unknown_file(self):
        with tempfile.TemporaryDirectory() as d:
            m = Path(d) / "m.gguf"
            m.write_bytes(b"nope")
            with self.assertRaises(SystemExit):
                s.program(m)

    def test_folder_and_print(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(s.program(d), "strata-nemochonk")
            m, cfg, eng = Path(d) / "m.gguf", Path(d) / "c.json", Path(d) / "bin"
            gguf(m, "qwen4exp", 2560)
            eng.mkdir()
            (eng / ("strata-flash-next" + (".exe" if s.os.name == "nt" else ""))).write_bytes(b"")
            cfg.write_text(json.dumps({"args": ["--model", str(m)]}), encoding="utf-8")
            s.main(["--engines", str(eng), "--config", str(cfg), "--print"])
            self.assertEqual(list(Path(d).glob("*.run.json")), [])


if __name__ == "__main__":
    unittest.main()
