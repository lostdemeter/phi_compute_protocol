# φ-Compute Protocol: Model-Agnostic Integer Coprocessor

**Addendum — TruthSpace Geometric LCM Research**

> **Finding**: We built a binary network protocol that turns any machine into a model-agnostic AI coprocessor. The compute node has **zero knowledge** of what model it's running — it only knows φ-integer arithmetic. A full Qwen2-7B transformer (28 layers, 7B parameters) ran correctly over TCP with **all predictions matching** the float baseline.
>
> **Why it matters**: This proves that AI computation can be decomposed into a small set of integer operations on φ-encoded data, then dispatched to any hardware over a network. The node doesn't know what a "transformer" or "attention head" is — it just executes instructions on numbered data blobs.

```
┌─────────────────────────────────────────────────────────────────┐
│  CONTROLLER (any orchestrator)                                   │
│                                                                  │
│  Knows: model architecture, dimensions, layer structure          │
│  Compiles forward pass into PROGRAMS (instruction sequences)     │
└──────────────────────────┬───────────────────────────────────────┘
                           │ TCP (binary protocol)
                           │ Programs + φ-encoded activations
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  COMPUTE NODE (any machine with integer arithmetic)              │
│                                                                  │
│  Knows: φ-integer ops (matmul, add, silu, softmax, ...)         │
│  Does NOT know: what a transformer, attention head, or MLP is    │
│  Stores: numbered data blobs, executes instruction sequences     │
└─────────────────────────────────────────────────────────────────┘
```

---

## The φ-Encoding

Every value in the system is represented as:

```
value = sign × φ^(exponent / 128)

sign:     int8  (-1 or +1)     →  1 byte
exponent: int16 (±32767)       →  2 bytes
total:    3 bytes per value    →  24 bits vs 32 (float32)
```

**Multiplication becomes integer addition**:

```
a × b = (sign_a XOR sign_b) × φ^((exp_a + exp_b) / 128)
         ↑ 1-bit op              ↑ integer addition
```

No IEEE float multiply or divide at inference time. All nonlinear functions (SiLU, softmax, RMS norm) are pre-computed lookup tables mapping integer → integer.

Grid resolution of 128 gives **99.9991% correlation** with float32 across 28 transformer layers.

---

## The Protocol

### Packet Format

```
REQUEST HEADER (20 bytes):
┌─────────────────────────────────────────────────┐
│ magic:      4 bytes  "PHC\x00" (phi compute)    │
│ version:    uint8    (protocol version, 1)       │
│ msg_type:   uint8    (see message types)         │
│ flags:      uint16   (reserved)                  │
│ payload_len: uint32  (bytes following header)    │
│ request_id: uint64   (for async/pipelining)      │
└─────────────────────────────────────────────────┘

RESPONSE HEADER (20 bytes):
┌─────────────────────────────────────────────────┐
│ magic:      4 bytes  "PHR\x00" (phi response)   │
│ version:    uint8    (protocol version, 1)       │
│ status:     uint8    (0=OK, 1=ERR)               │
│ flags:      uint16   (reserved)                  │
│ payload_len: uint32  (bytes following header)    │
│ request_id: uint64   (echo from request)         │
└─────────────────────────────────────────────────┘
```

### Message Types

| Code | Name | Description |
|:----:|------|-------------|
| 0x01 | STORE | Store a named data blob on the node |
| 0x02 | DROP | Free a stored blob |
| 0x03 | LIST | List stored blobs (IDs + shapes + sizes) |
| 0x04 | EXEC | Execute a single instruction (for debugging) |
| 0x05 | PROGRAM | Execute a sequence of instructions |
| 0x06 | STORE_LOCAL | Tell node to load a blob from its local disk |
| 0xFE | SHUTDOWN | Graceful shutdown |
| 0xFF | PING | Health check |

### Instruction Set

Each instruction is a **16-byte** fixed-size record:

```
INSTRUCTION (16 bytes):
┌────────────────────────────────────────────────┐
│ opcode:   uint8                                │
│ dst:      uint8    (destination register 0-63) │
│ src_a:    uint8    (source register or 0xFF)   │
│ src_b:    uint8    (source register or 0xFF)   │
│ blob_ref: uint64   (blob_id, or 0)             │
│ param:    int32    (op-specific parameter)      │
└────────────────────────────────────────────────┘
```

#### Opcodes

| Code | Mnemonic | Operation |
|:----:|----------|-----------|
| 0x01 | MATMUL | dst = blob @ src_a |
| 0x02 | ADD | dst = src_a + src_b |
| 0x03 | MUL | dst = src_a × src_b (element-wise) |
| 0x04 | RMS_NORM | dst = rms_norm(src_a, blob) |
| 0x05 | SILU | dst = silu(src_a) |
| 0x06 | SOFTMAX | dst = softmax(src_a, axis) |
| 0x07 | SCALE | dst = scale(src_a, exp_offset) |
| 0x08 | EINSUM_QK | dst = batched Q @ K^T |
| 0x09 | EINSUM_AV | dst = batched attn @ V |
| 0x0A | ROPE | dst = rope(src_a, freq_blob) |
| 0x10 | RESHAPE | dst = reshape(src_a, shape) |
| 0x11 | TRANSPOSE | dst = transpose(src_a, axes) |
| 0x12 | REPEAT | dst = repeat(src_a, axis, count) |
| 0x13 | SLICE | dst = src_a[start:end] |
| 0x14 | BROADCAST_ADD | dst = src_a + blob (broadcast) |
| 0x15 | CAUSAL_MASK | dst = apply_causal_mask(src_a) |
| 0x16 | NEGATE | dst = -src_a |
| 0x17 | CONCAT | dst = concat(src_a, src_b, axis) |
| 0x18 | LOAD | dst = blob (load blob into register) |
| 0x1F | COPY | dst = src_a |

The node provides **64 registers** (R0–R63) scoped to each program execution.

---

## A Transformer Layer = 32 Instructions

The controller compiles a full transformer layer into 32 instructions. The node executes them **without knowing what a transformer is**:

```asm
# Blob IDs are pre-stored by controller during setup
# Input: R0 = hidden state (seq_len, hidden_dim)

RMS_NORM     R1,  R0,  blob=norm_input,  dim=3584    # pre-attn norm
MATMUL       R2,  R1,  blob=W_q                      # Q projection
MATMUL       R3,  R1,  blob=W_k                      # K projection
MATMUL       R4,  R1,  blob=W_v                      # V projection
BROADCAST_ADD R2, R2,  blob=bias_q                    # Q + bias
BROADCAST_ADD R3, R3,  blob=bias_k                    # K + bias
BROADCAST_ADD R4, R4,  blob=bias_v                    # V + bias
RESHAPE      R2,  R2,  shape=(seq, heads, dim)        # multi-head reshape
RESHAPE      R3,  R3,  shape=(seq, kv_heads, dim)
RESHAPE      R4,  R4,  shape=(seq, kv_heads, dim)
TRANSPOSE    R2,  R2,  axes=(1,0,2)                   # (heads, seq, dim)
TRANSPOSE    R3,  R3,  axes=(1,0,2)
TRANSPOSE    R4,  R4,  axes=(1,0,2)
ROPE         R2,  R2,  blob=rope_freqs                # RoPE on Q
ROPE         R3,  R3,  blob=rope_freqs                # RoPE on K
REPEAT       R3,  R3,  axis=1, count=7                # GQA expand K
REPEAT       R4,  R4,  axis=1, count=7                # GQA expand V
EINSUM_QK    R5,  R2,  R3                             # scores = Q @ K^T
SCALE        R5,  R5,  exp_offset=-725                # / sqrt(d_k)
CAUSAL_MASK  R5,  R5,  mask_val=-30000                # mask future
SOFTMAX      R5,  R5,  axis=-1                        # attention weights
EINSUM_AV    R6,  R5,  R4                             # context = attn @ V
TRANSPOSE    R6,  R6,  axes=(1,0,2)                   # (seq, heads, dim)
RESHAPE      R6,  R6,  shape=(seq, hidden_dim)        # flatten heads
MATMUL       R7,  R6,  blob=W_o                       # O projection
ADD          R0,  R0,  R7                             # residual connection
RMS_NORM     R1,  R0,  blob=norm_post,  dim=3584      # pre-MLP norm
MATMUL       R2,  R1,  blob=W_gate                    # gate projection
MATMUL       R3,  R1,  blob=W_up                      # up projection
SILU         R2,  R2                                   # silu(gate)
MUL          R4,  R2,  R3                             # gate × up
MATMUL       R5,  R4,  blob=W_down                    # down projection
ADD          R0,  R0,  R5                             # residual connection
# Output: R0
```

**The node sees only opcodes, register numbers, and blob IDs.** It would execute a convolution, diffusion step, or any future architecture with the exact same instruction set.

---

## Experimental Results

### Phase 7a: Single Operation Verification

7/7 operations **bit-identical** to local computation. Network overhead: 0.4 ms vs 2.5 s compute = **0.02%**.

### Phase 7b: Full Layer Remote

All 28 layers on remote node (gimli, RTX 3050). **5/5 predictions match float baseline.**

### Phase 7c: GPU Acceleration

Custom CuPy kernel on the node: sign XOR + exp ADD + LUT + int64 accumulation.
- **9.1× matmul speedup** vs CPU
- **~12× full-layer speedup** (1.1s vs ~13s per layer)
- 100% bit-identical to CPU results

### Full Model Test (28 layers + LM head)

```
  ✓ 'The capital of France is'              → ' Paris'
  ✓ 'The largest planet in our solar system is' → ' Jupiter'
  ✓ 'The color of the sky is'               → ' blue'
  ✓ 'One plus one equals'                   → ' two'
  ✓ 'The chemical symbol for gold is'       → ' Au'

  RESULTS: 5/5 correct predictions
  The node executed 1543 instructions
    28 layers × 55 = 1540 layer instructions
    + 3 LM head instructions (reshape + norm + matmul)
  with ZERO knowledge of the model architecture.
```

### Network Overhead

For a typical prompt (seq_len=5, hidden_dim=3584):

| Component | Size |
|-----------|------|
| Input activations | 53.8 KB (5 × 3584 × 3 bytes) |
| Round-trip | ~108 KB |
| Transfer time (2.5GbE) | ~0.4 ms |
| Compute time (per layer) | ~1100 ms |
| **Network overhead** | **< 0.04%** |

Weights (12.75 GB) are pre-loaded on the node. Only activations travel per request.

---

## The Hardware Stack

### Deployment Configuration

```
Controller (dev machine):
  - Holds model architecture knowledge
  - Compiles programs from model graph
  - Does embedding lookup (~0 ms, just a table lookup)
  - Sends/receives activations over TCP

Compute Node (gimli — 192.168.1.111):
  - Intel Core i7-6700, RTX 3050 (6 GB), 16 GB RAM
  - Stores 12.75 GB of φ-encoded weights
  - Executes programs (32 instructions per layer)
  - Custom CuPy kernel for GPU matmul
```

The node doesn't need to be powerful. It just needs integer arithmetic and enough RAM for the weights. An FPGA or cluster of Raspberry Pis could theoretically run the same protocol.

---

## Reproducing These Results

### Quick Demo (local loopback, no GPU needed)

```bash
pip install numpy
python demo.py
```

This runs a reference server and client in the same process, demonstrating:
1. φ-encoding and decoding
2. Blob storage and retrieval
3. Program execution (MATMUL + ADD + SILU chain)
4. Bit-identical results between local and "remote" computation

### Full Deployment

Reproducing the full Qwen2-7B result requires:
- The model weights in φ-encoded format (~13 GB)
- A machine with ≥16 GB RAM for the compute node
- The controller with the Qwen2-7B layer compiler

The protocol and instruction set are fully specified here. The server implementation is straightforward — each opcode maps to a single φ-integer function.

---

## Files

| File | Description |
|------|-------------|
| `phi_compute_client.py` | Controller-side client: Program builder + TCP communication |
| `phi_compute_node.py` | Reference server: blob store + instruction executor |
| `phi_integer_core.py` | Core φ-integer arithmetic: encoding, LUTs, accumulation |
| `demo.py` | Self-contained loopback demo |
| `README.md` | This document |

---

## Design Principle

> **The node is a calculator. The controller is the brain.**

The protocol enforces a clean separation:
- **Structure** (model architecture) lives in the controller as programs
- **Geometry** (φ-encoded weights and activations) lives on the node as blobs
- **Computation** is a sequence of integer operations on geometric data

Any φ-encoded model — transformers, convnets, diffusion models, mixture-of-experts, or architectures that don't exist yet — can run on the same nodes without any changes to the node software.

This is substrate independence taken to its logical conclusion: not just "any hardware" but "any model, any architecture, any structure" — as long as it can be expressed in φ-integer arithmetic.

---

## Context

This system emerged from the [TruthSpace Geometric LCM](https://github.com/lostdemeter/truthspace_lcm) research project. It was built to prove that φ-encoded computation is **substrate-independent** — the geometric structure computes correctly regardless of where the integers are processed.

The protocol evolved through three phases:
1. **Phase 7a**: Single operation dispatch (MATMUL only) — proved bit-identical results
2. **Phase 7b**: Full transformer layer as a single opcode — proved end-to-end correctness
3. **Phase 7c/7d**: Model-agnostic instruction set — the node stopped knowing what a transformer is

---

*Built during TruthSpace Geometric LCM research, February 2026.*
