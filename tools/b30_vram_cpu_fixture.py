#!/usr/bin/env python3
"""B30 CPU-only VRAM fixture: a synthetic BASALTMF v2 qwen4exp pack.

Generated verbatim from this tree's blood-engine/app/src/pack.blood inspect rules:
  - 64 KiB header: "BASALTMF" | u32 version=2 | u32 section count | u64 file_size | zeros
  - 128-byte directory entries: NUL-padded name(64) | u64 offset | u64 bytes | zeros(112..128)
  - offsets >= 2 MiB and 2 MiB-aligned, sections non-overlapping, within file_size
  - qwen4exp geometry: experts bytes == TOTAL_EXPERT_BYTES, experts.layout == the canonical
    v6 directory text, meta gguf_kv carries architecture + the four geometry keys
  - tokenizer profile (tokenizer.blood tokenizer_for): tokenizer.json pre=qwen4 model=gpt2
    vocab_size=248320 add_bos_token=false; one token type per vocabulary entry
    and merge sides present in the vocabulary

The experts blob is never read by the mock arm's inspect/serve path; the file is created
NTFS-sparse so only the header + small sections allocate. No .basalt model file is read
or written by this generator; the output is a fresh fixture under the caller's path.
"""
import os, struct, subprocess, sys

ALIGN = 2 * 1024 * 1024            # pack.blood ALIGN
HEADER = 65536                     # pack.blood HEADER
LAYERS, EXPERTS, EMBED, FF = 40, 256, 2048, 512
EMBED_VOCAB = 248320               # main.blood EMBED_VOCAB
GU_ROW = EMBED // 64 * 36          # 1152
D_ROW = FF // 64 * 36              # 288
GU_BYTES = FF * GU_ROW             # 589824
BLOB_BYTES = 2 * GU_BYTES + EMBED * D_ROW + 16   # 1769488
TOTAL_EXPERT_BYTES = BLOB_BYTES * EXPERTS * LAYERS  # 18119557120

META = ('{"gguf_kv":{"general.architecture":"qwen4exp",'
        '"qwen4exp.block_count":40,"qwen4exp.expert_count":256,'
        '"qwen4exp.embedding_length":2048,"qwen4exp.expert_feed_forward_length":512}}').encode()

def canonical_layout() -> bytes:
    head = (f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {EXPERTS}, "
            f"total {TOTAL_EXPERT_BYTES}); an NVFP4 blob ends in FP32 {{s_gate, s_up, s_down, 0}}\n")
    body = "".join(f"{layer} 40 40 {layer * EXPERTS * BLOB_BYTES} {BLOB_BYTES}\n" for layer in range(LAYERS))
    out = (head + body).encode()
    assert len(out) <= 4096, len(out)
    return out

TOKENIZER_JSON = ('{"pre":"qwen4","model":"gpt2","vocab_size":%d,"add_bos_token":false}' % EMBED_VOCAB).encode()
# vocab must yield exactly EMBED_VOCAB rows (bpe.cpp raw_.size() == max_id+1, adapter checks
# vocab_size()==248320): ids 0..248319, "a b" merge resolving to the in-vocab "ab" entry.
VOCAB_JSON = (b'{"a":0,"b":1,"ab":2,' +
              b','.join(b'"t%d":%d' % (i, i) for i in range(3, EMBED_VOCAB)) + b'}')
MERGES_TXT = b"a b\n"
TOKEN_TYPE_JSON = b"[" + b",".join([b"0"] * EMBED_VOCAB) + b"]"

# (name, offset, data)
SECTIONS = [
    ("meta", 0x200000, META),
    ("experts.layout", 0x400000, canonical_layout()),
    ("tokenizer/tokenizer.json", 0x600000, TOKENIZER_JSON),
    ("tokenizer/vocab.json", 0x800000, VOCAB_JSON),
    ("tokenizer/merges.txt", 0xC00000, MERGES_TXT),
    ("tokenizer/token_type.json", 0xE00000, TOKEN_TYPE_JSON),
    ("experts", 0x1000000, None),   # sparse blob, bytes only
]
EXPERTS_OFF, EXPERTS_BYTES = 0x1000000, TOTAL_EXPERT_BYTES
FILE_SIZE = EXPERTS_OFF + EXPERTS_BYTES
assert len(VOCAB_JSON) <= 0xC00000 - 0x800000, len(VOCAB_JSON)   # no section overlap

def build(path: str) -> None:
    if os.path.exists(path):
        os.remove(path)
    with open(path, "wb"):
        pass
    rc = subprocess.call(["fsutil", "sparse", "setflag", path],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if rc != 0:
        raise SystemExit(f"fsutil sparse setflag failed rc={rc}")
    hdr = bytearray(HEADER)
    hdr[0:8] = b"BASALTMF"
    struct.pack_into("<I", hdr, 8, 2)                      # version
    struct.pack_into("<I", hdr, 12, len(SECTIONS))         # count
    struct.pack_into("<Q", hdr, 16, FILE_SIZE)             # file_size
    for i, (name, off, data) in enumerate(SECTIONS):
        base = 64 + 128 * i
        nb = name.encode()
        assert len(nb) < 64
        hdr[base:base + len(nb)] = nb
        struct.pack_into("<Q", hdr, base + 64, off)
        struct.pack_into("<Q", hdr, base + 72, EXPERTS_BYTES if data is None else len(data))
    with open(path, "r+b") as f:
        f.write(bytes(hdr))
        for name, off, data in SECTIONS:
            if data is not None:
                f.seek(off)
                f.write(data)
        f.seek(FILE_SIZE - 1)   # pin EOF at the exact header-declared size
        f.write(b"\x00")
    size = os.path.getsize(path)
    assert size == FILE_SIZE, (size, FILE_SIZE)
    print(f"fixture {path}: size={size} sections={len(SECTIONS)} experts_bytes={EXPERTS_BYTES}")

if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "syn-qwen4exp.basalt")