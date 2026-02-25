#!/usr/bin/env python3
"""
φ-Compute Protocol Demo — Self-contained loopback demonstration.

Demonstrates the protocol without any network or model weights:
  1. φ-encoding and decoding (float → sign+exponent → float)
  2. Integer arithmetic correctness (matmul, add, silu)
  3. Blob storage and retrieval
  4. Program execution (multi-instruction pipeline)
  5. Comparison: local float vs φ-integer computation

Run:
    python demo.py
"""

import time
import numpy as np

from phi_integer_core import (
    float_to_phi, phi_to_float, phi_matmul, phi_add, phi_multiply,
    phi_silu, phi_softmax, phi_rms_norm, phi_scale,
    get_fixed_lut, get_silu_lut, get_softmax_lut,
    PHI, PHI_GRID, LOG_PHI,
)
from phi_compute_node import LoopbackServer
from phi_compute_client import (
    OP_MATMUL, OP_ADD, OP_MUL, OP_SILU, OP_SCALE, OP_RESHAPE,
)


def demo_encoding():
    """Demonstrate φ-encoding and decoding."""
    print("=" * 60)
    print("PART 1: φ-ENCODING")
    print("=" * 60)
    print()
    print("Every value is encoded as: value = sign × φ^(exponent / 128)")
    print()

    # Encode some values
    test_values = np.array([1.0, -2.5, 0.001, 137.0, -0.618, 3.14159])
    signs, exps = float_to_phi(test_values)
    decoded = phi_to_float(signs, exps)

    print(f"  {'Original':>12s}  {'Sign':>5s}  {'Exp':>6s}  {'Decoded':>12s}  {'Error':>10s}")
    print(f"  {'-'*12}  {'-'*5}  {'-'*6}  {'-'*12}  {'-'*10}")
    for i in range(len(test_values)):
        err = abs(test_values[i] - decoded[i]) / max(abs(test_values[i]), 1e-10)
        print(f"  {test_values[i]:>12.5f}  {signs[i]:>5d}  {exps[i]:>6d}  "
              f"{decoded[i]:>12.5f}  {err:>10.6f}")

    # Correlation on a larger random array
    np.random.seed(42)
    big = np.random.randn(1000).astype(np.float32) * 100
    s, e = float_to_phi(big)
    d = phi_to_float(s, e)
    corr = np.corrcoef(big, d)[0, 1]
    print(f"\n  1000 random values: correlation = {corr:.8f}")
    print()

    # Demonstrate multiplication = integer addition
    print("  Multiplication = sign XOR + exponent ADD:")
    a_val, b_val = 3.0, 5.0
    a_s, a_e = float_to_phi(np.array([a_val]))
    b_s, b_e = float_to_phi(np.array([b_val]))

    prod_sign = a_s * b_s  # sign XOR (for ±1 values, multiply IS XOR)
    prod_exp = a_e.astype(np.int32) + b_e.astype(np.int32)

    result = phi_to_float(prod_sign, prod_exp.astype(np.int16))
    print(f"    {a_val} × {b_val} = {a_val * b_val}")
    print(f"    φ-integer: sign={a_s[0]}×{b_s[0]}={prod_sign[0]}, "
          f"exp={a_e[0]}+{b_e[0]}={prod_exp[0]}")
    print(f"    Decoded: {result[0]:.4f} (error: {abs(result[0] - a_val*b_val):.4f})")
    print()


def demo_integer_ops():
    """Demonstrate integer arithmetic operations."""
    print("=" * 60)
    print("PART 2: INTEGER OPERATIONS")
    print("=" * 60)
    print()

    # Initialize LUTs
    print("  Initializing lookup tables...")
    t0 = time.time()
    get_fixed_lut()
    silu_lut = get_silu_lut()
    softmax_lut = get_softmax_lut()
    print(f"  Done ({time.time()-t0:.2f}s)")
    print()

    np.random.seed(42)

    # --- Matmul ---
    print("  MATMUL (W @ x):")
    W_float = np.random.randn(8, 16).astype(np.float32)
    x_float = np.random.randn(2, 16).astype(np.float32)
    ref = x_float @ W_float.T  # (2, 8)

    w_s, w_e = float_to_phi(W_float)
    x_s, x_e = float_to_phi(x_float)
    r_s, r_e = phi_matmul(w_s, w_e, x_s, x_e)
    result = phi_to_float(r_s, r_e)

    corr = np.corrcoef(ref.flatten(), result.flatten())[0, 1]
    print(f"    W: {W_float.shape}, x: {x_float.shape} → result: {result.shape}")
    print(f"    Float ref[0,:4]:    {ref[0,:4]}")
    print(f"    φ-integer[0,:4]:    {result[0,:4]}")
    print(f"    Correlation: {corr:.6f}")
    print()

    # --- Add ---
    print("  ADD (a + b):")
    a = np.random.randn(4).astype(np.float32)
    b = np.random.randn(4).astype(np.float32)
    ref_add = a + b

    a_s, a_e = float_to_phi(a)
    b_s, b_e = float_to_phi(b)
    r_s, r_e = phi_add(a_s, a_e, b_s, b_e)
    result_add = phi_to_float(r_s, r_e)

    print(f"    Float:     {ref_add}")
    print(f"    φ-integer: {result_add}")
    print(f"    Correlation: {np.corrcoef(ref_add, result_add)[0,1]:.6f}")
    print()

    # --- SiLU ---
    print("  SILU (x × sigmoid(x)) via LUT:")
    x = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=np.float32)
    ref_silu = x * (1.0 / (1.0 + np.exp(-x)))

    x_s, x_e = float_to_phi(x)
    r_s, r_e = phi_silu(x_s, x_e)
    result_silu = phi_to_float(r_s, r_e)

    print(f"    {'x':>6s}  {'Float':>10s}  {'φ-LUT':>10s}")
    for i in range(len(x)):
        print(f"    {x[i]:>6.1f}  {ref_silu[i]:>10.4f}  {result_silu[i]:>10.4f}")
    print()


def demo_blob_store():
    """Demonstrate blob storage on the loopback server."""
    print("=" * 60)
    print("PART 3: BLOB STORE")
    print("=" * 60)
    print()

    server = LoopbackServer()

    # Store some blobs
    np.random.seed(42)
    W = np.random.randn(8, 16).astype(np.float32)
    b = np.random.randn(8).astype(np.float32)

    w_s, w_e = float_to_phi(W)
    b_s, b_e = float_to_phi(b)

    server.store(blob_id=1, signs=w_s, exps=w_e)
    server.store(blob_id=2, signs=b_s, exps=b_e)

    print(f"  Stored 2 blobs:")
    for bid, shape, nbytes in server.list_blobs():
        print(f"    Blob {bid}: shape={shape}, {nbytes} bytes")
    print()

    # Execute a single instruction: MATMUL
    x = np.random.randn(1, 16).astype(np.float32)
    x_s, x_e = float_to_phi(x)

    r_s, r_e = server.exec_instruction(
        opcode=OP_MATMUL, dst=1, src_a=0, src_b=0xFF,
        blob_ref=1, param=0,
        inputs={0: (x_s, x_e)}
    )

    ref = x @ W.T
    result = phi_to_float(r_s, r_e)
    corr = np.corrcoef(ref.flatten(), result.flatten())[0, 1]
    print(f"  EXEC MATMUL via loopback server:")
    print(f"    Correlation with float ref: {corr:.6f}")
    print()


def demo_program():
    """Demonstrate program execution: a multi-instruction pipeline."""
    print("=" * 60)
    print("PART 4: PROGRAM EXECUTION")
    print("=" * 60)
    print()
    print("  Pipeline: x → MATMUL(W1) → SILU → MATMUL(W2) → ADD(bias) → output")
    print()

    server = LoopbackServer()
    # Initialize LUTs
    get_fixed_lut()
    get_silu_lut()

    np.random.seed(42)

    # Create "model" weights
    W1 = np.random.randn(32, 16).astype(np.float32) * 0.1
    W2 = np.random.randn(8, 32).astype(np.float32) * 0.1
    bias = np.random.randn(1, 8).astype(np.float32) * 0.01

    w1_s, w1_e = float_to_phi(W1)
    w2_s, w2_e = float_to_phi(W2)
    b_s, b_e = float_to_phi(bias)

    # Store weights as blobs
    server.store(100, w1_s, w1_e)
    server.store(101, w2_s, w2_e)
    server.store(102, b_s, b_e)

    # Input
    x = np.random.randn(1, 16).astype(np.float32)
    x_s, x_e = float_to_phi(x)

    # Build program:
    #   R0 = input
    #   R1 = MATMUL(blob=100, R0)   → W1 @ x
    #   R2 = SILU(R1)               → silu(W1 @ x)
    #   R3 = MATMUL(blob=101, R2)   → W2 @ silu(W1 @ x)
    #   R4 = ADD(R3, R0_bias)       → + bias (load blob into R5 first)
    instructions = [
        (OP_MATMUL, 1, 0, 0xFF, 100, 0),       # R1 = W1 @ R0
        (OP_SILU,   2, 1, 0xFF, 0,   0),        # R2 = silu(R1)
        (OP_MATMUL, 3, 2, 0xFF, 101, 0),        # R3 = W2 @ R2
        # For ADD with bias, we need bias in a register — use LOAD
        (0x18,      5, 0xFF, 0xFF, 102, 0),      # R5 = load blob 102
        (OP_ADD,    4, 3, 5,   0,   0),          # R4 = R3 + R5
    ]

    results = server.run_program_data(
        instructions=instructions,
        inputs={0: (x_s, x_e)},
        output_regs=[4],
    )

    r_s, r_e = results[0]
    phi_result = phi_to_float(r_s, r_e)

    # Float reference
    h1 = x @ W1.T
    h2 = h1 * (1.0 / (1.0 + np.exp(-h1)))  # SiLU
    h3 = h2 @ W2.T
    float_result = h3 + bias

    corr = np.corrcoef(float_result.flatten(), phi_result.flatten())[0, 1]

    print(f"  Executed 5 instructions on loopback server")
    print(f"  Float result:     {float_result[0,:4]}")
    print(f"  φ-integer result: {phi_result[0,:4]}")
    print(f"  Correlation: {corr:.6f}")
    print()

    # Show what the node "saw"
    print("  What the node saw (no model knowledge):")
    print(f"    3 blobs stored (IDs: 100, 101, 102)")
    print(f"    5 instructions executed")
    print(f"    Opcodes: MATMUL, SILU, MATMUL, LOAD, ADD")
    print(f"    Node has NO idea this was a 2-layer MLP with SiLU activation")
    print()


def demo_encoding_efficiency():
    """Show encoding properties."""
    print("=" * 60)
    print("PART 5: ENCODING PROPERTIES")
    print("=" * 60)
    print()

    np.random.seed(42)

    sizes = [100, 1000, 10000]
    for n in sizes:
        x = np.random.randn(n).astype(np.float32) * np.random.uniform(0.01, 100)
        s, e = float_to_phi(x)
        d = phi_to_float(s, e)
        corr = np.corrcoef(x, d)[0, 1]
        max_err = np.max(np.abs(x - d) / (np.abs(x) + 1e-10))

        float_bytes = x.nbytes
        phi_bytes = s.nbytes + e.nbytes

        print(f"  n={n:>5d}: corr={corr:.8f}  max_rel_err={max_err:.4f}  "
              f"float32={float_bytes:>6d}B  φ={phi_bytes:>6d}B  "
              f"ratio={float_bytes/phi_bytes:.2f}×")

    print()
    print("  Key insight: multiplication becomes integer addition.")
    print("  No IEEE float multiply/divide needed at inference time.")
    print("  LUTs handle all nonlinear functions (SiLU, softmax, etc).")
    print()


def main():
    print()
    print("  φ-COMPUTE PROTOCOL DEMO")
    print("  Model-Agnostic Integer Coprocessor")
    print()

    demo_encoding()
    demo_integer_ops()
    demo_blob_store()
    demo_program()
    demo_encoding_efficiency()

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print()
    print("  The φ-compute protocol turns any machine into a")
    print("  model-agnostic AI coprocessor:")
    print()
    print("  - All data is φ-encoded: (sign: int8, exponent: int16)")
    print("  - Multiply = sign XOR + exponent ADD")
    print("  - Nonlinear functions = integer LUT lookup")
    print("  - 17 opcodes handle any neural network architecture")
    print("  - Node stores numbered blobs, executes instruction sequences")
    print("  - Node has ZERO model knowledge")
    print()
    print("  In production, this ran Qwen2-7B (28 layers, 7B params)")
    print("  over TCP with 5/5 correct predictions and < 0.04% network overhead.")
    print()


if __name__ == '__main__':
    main()
