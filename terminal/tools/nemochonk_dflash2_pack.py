#!/usr/bin/env python3
"""Pack the DFlash2 drafter tlwu/NemoChonk-Nano-95B-A7B-DFlash2 for: strata-nemochonk --draft dflash2 --draft-model FILE

    python nemochonk_dflash2_pack.py model.safetensors config.json mask_row.f32 out.pack [--q8_0]

mask_row.f32: the 3072 floats of row 999 of the original model's embedding table (tok_embeddings.weight). GGUF files round that row to zero,
so the pack carries it. If the file does not exist, the script reads the row from Hugging Face (about 5 MB to download) and saves it there. Matrices become Q4_0 (0.3 GB; it proposed as many correct tokens as BF16 in our test) or, with --q8_0, Q8_0 (0.7 GB).
The drafter is causal inside its block of 16 rows, so the engine computes the first 8 only: the first drafts are the same.
"""
import json
import os
import struct
import sys
import urllib.request

import numpy as np

from dflash2_pack import SafeTensors, quant_q4_0, quant_q8_0

BLOCKS = {5: 3, 21: 12, 39: 22, 57: 32, 72: 99}      # target_layer_ids of the training code -> block of the engine; 99: the final normalized row


ORIGINAL = "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/main/"


def fetch(name, first=None, last=None):
    headers = {"User-Agent": "strata"} if first is None else {"User-Agent": "strata", "Range": "bytes=%d-%d" % (first, last)}
    with urllib.request.urlopen(urllib.request.Request(ORIGINAL + name, headers=headers), timeout=60) as reply:
        if first is None:
            return reply.read()
        data = reply.read(last - first + 1) if reply.status == 206 else b""
    if len(data) != last - first + 1:
        sys.exit("could not read a part of " + ORIGINAL + name)
    return data


def fetch_mask_row(path, row, width):
    files = json.loads(fetch("consolidated.safetensors.index.json"))["weight_map"]
    size = struct.unpack("<Q", fetch(files["tok_embeddings.weight"], 0, 7))[0]
    t = json.loads(fetch(files["tok_embeddings.weight"], 8, 7 + size))["tok_embeddings.weight"]
    if t["dtype"] != "BF16" or t["shape"][1] != width:
        sys.exit("unexpected embedding table: %s %s" % (t["dtype"], t["shape"]))
    at = 8 + size + t["data_offsets"][0] + row * width * 2
    data = fetch(files["tok_embeddings.weight"], at, at + width * 2 - 1)
    (np.frombuffer(data, "<u2").astype("<u4") << 16).tofile(path + ".tmp")
    os.replace(path + ".tmp", path)


def main():
    q4 = "--q8_0" not in sys.argv[1:]
    args = [a for a in sys.argv[1:] if a != "--q8_0"]
    if len(args) != 4:
        sys.exit(__doc__)
    with open(args[1], encoding="utf-8") as fh:
        cfg = json.load(fh)
    dc = cfg["dflash_config"]
    if not cfg["is_causal"] or dc["conv_kernel_size"] != 2 or [t for t in dc["target_layer_ids"] if t not in BLOCKS]:
        sys.exit("this drafter is not supported: it must be causal, with convolutions over two rows and target layers 5, 21, 39, 57 and 72")
    if not os.path.exists(args[2]):
        fetch_mask_row(args[2], dc["mask_token_id"], cfg["hidden_size"])
    mask = np.fromfile(args[2], "<f4")
    if mask.shape != (cfg["hidden_size"],) or not mask.any():
        sys.exit("mask_row.f32 must hold %d floats that are not all zero" % cfg["hidden_size"])
    st = SafeTensors(args[0])
    tensors = [("mask_embedding.weight", "f32", 1, mask.size, mask.tobytes())]
    for name in sorted(st.header):
        w = st.get_float32(name)
        rows, cols = (int(np.prod(w.shape[:-1])), w.shape[-1]) if w.ndim > 1 else (w.size, 1)
        if "codebook" in name and not q4:
            t = ("bf16", st.get_bf16_bits(name).tobytes())
        elif name.endswith("base_kernel") or w.ndim == 1:
            t = ("f32", w.astype("<f4").tobytes())
        else:
            t = ("q4_0", quant_q4_0(w)) if q4 else ("q8_0", quant_q8_0(w))
        tensors.append((name, t[0], rows, cols, t[1]))
    meta = {"hidden": cfg["hidden_size"], "layers": cfg["num_hidden_layers"], "heads": cfg["num_attention_heads"], "kv_heads": cfg["num_key_value_heads"],
            "head_dim": cfg["head_dim"], "inter": cfg["intermediate_size"], "window": cfg["sliding_window"], "rope_theta": cfg["rope_theta"],
            "eps": cfg["rms_norm_eps"], "block": 8, "conv_group": dc["conv_group_size"], "conv_kernel": 2, "mask_token": dc["mask_token_id"],
            "rank": dc["selector_rank"], "top_k": 16, "taps": ",".join(str(BLOCKS[t]) for t in dc["target_layer_ids"]), "vocab": cfg["vocab_size"],
            "source": "tlwu/NemoChonk-Nano-95B-A7B-DFlash2"}
    lines, off, offs = ["cfg %s %s" % kv for kv in meta.items()], 0, []
    for name, dtype, rows, cols, data in tensors:
        off = (off + 255) & ~255
        offs.append(off)
        lines.append("t %s %s %d %d %d %d" % (name, dtype, rows, cols, off, len(data)))
        off += len(data)
    index = ("\n".join(lines + ["end"]) + "\n").encode()
    index += b" " * (-(len(index) + 12) % 4096)
    with open(args[3], "wb") as out:
        out.write(b"DF2P" + struct.pack("<II", 1, len(index)) + index)
        for at, t in zip(offs, tensors):
            out.seek(12 + len(index) + at)
            out.write(t[4])
    print("wrote %s: %d tensors, %.1f MB" % (args[3], len(tensors), (12 + len(index) + off) / 1e6))


if __name__ == "__main__":
    main()
