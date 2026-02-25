"""
φ-Compute Node — Model-Agnostic Integer Coprocessor Server.

This is a reference implementation of the compute node. It:
  - Stores numbered data blobs (φ-encoded weights/activations)
  - Executes programs (sequences of integer instructions)
  - Has ZERO knowledge of what model is being run

The node is a calculator. The controller is the brain.

Usage:
    python phi_compute_node.py --port 7619
    python phi_compute_node.py --host 0.0.0.0 --port 7619  # listen on all interfaces
"""

import socket
import struct
import argparse
import threading
import time
import numpy as np

from phi_integer_core import (
    phi_matmul, phi_add, phi_multiply, phi_scale, phi_negate,
    phi_silu, phi_softmax, phi_rms_norm,
    phi_accumulate, float_to_phi, phi_to_float,
    get_fixed_lut, get_silu_lut, get_softmax_lut,
)
from phi_compute_client import (
    MAGIC_REQ, MAGIC_RSP, HEADER_SIZE, STATUS_OK, STATUS_ERR,
    MSG_STORE, MSG_DROP, MSG_LIST, MSG_EXEC, MSG_PROGRAM,
    MSG_SHUTDOWN, MSG_PING,
    OP_MATMUL, OP_ADD, OP_MUL, OP_RMS_NORM, OP_SILU, OP_SOFTMAX,
    OP_SCALE, OP_RESHAPE, OP_TRANSPOSE, OP_REPEAT, OP_SLICE,
    OP_BROADCAST_ADD, OP_CAUSAL_MASK, OP_NEGATE, OP_CONCAT,
    OP_LOAD, OP_COPY,
    INSTRUCTION_SIZE,
    decode_phi_tensor, encode_phi_tensor, encode_shape_entry,
)


# ---------------------------------------------------------------------------
# Blob Store
# ---------------------------------------------------------------------------
class BlobStore:
    """Stores named φ-encoded data blobs by integer ID."""

    def __init__(self):
        self.blobs = {}  # blob_id → (signs, exps)

    def store(self, blob_id, signs, exps):
        self.blobs[blob_id] = (signs.copy(), exps.copy())

    def get(self, blob_id):
        if blob_id not in self.blobs:
            raise KeyError(f"Blob {blob_id} not found")
        return self.blobs[blob_id]

    def drop(self, blob_id):
        self.blobs.pop(blob_id, None)

    def list_all(self):
        entries = []
        for bid, (signs, exps) in self.blobs.items():
            nbytes = signs.nbytes + exps.nbytes
            entries.append((bid, signs.shape, nbytes))
        return entries

    def clear(self):
        self.blobs.clear()


# ---------------------------------------------------------------------------
# Instruction Executor
# ---------------------------------------------------------------------------
class InstructionExecutor:
    """Executes φ-compute instructions on registers using blob store."""

    def __init__(self, blob_store):
        self.blobs = blob_store

    def execute(self, opcode, dst, src_a, src_b, blob_ref, param,
                registers, shape_table):
        """Execute a single instruction, updating registers in place."""

        if opcode == OP_MATMUL:
            w_s, w_e = self.blobs.get(blob_ref)
            x_s, x_e = registers[src_a]
            # Flatten to 2D for matmul
            orig_shape = x_s.shape
            if x_s.ndim > 2:
                x_s = x_s.reshape(-1, x_s.shape[-1])
                x_e = x_e.reshape(-1, x_e.shape[-1])
            r_s, r_e = phi_matmul(w_s, w_e, x_s, x_e)
            registers[dst] = (r_s, r_e)

        elif opcode == OP_ADD:
            a_s, a_e = registers[src_a]
            b_s, b_e = registers[src_b]
            r_s, r_e = phi_add(a_s, a_e, b_s, b_e)
            registers[dst] = (r_s, r_e)

        elif opcode == OP_MUL:
            a_s, a_e = registers[src_a]
            b_s, b_e = registers[src_b]
            r_s, r_e = phi_multiply(a_s, a_e, b_s, b_e)
            registers[dst] = (r_s, r_e)

        elif opcode == OP_RMS_NORM:
            x_s, x_e = registers[src_a]
            w_s, w_e = self.blobs.get(blob_ref)
            dim = param
            r_s, r_e = phi_rms_norm(x_s, x_e, w_s, w_e, dim)
            registers[dst] = (r_s, r_e)

        elif opcode == OP_SILU:
            x_s, x_e = registers[src_a]
            r_s, r_e = phi_silu(x_s, x_e)
            registers[dst] = (r_s, r_e)

        elif opcode == OP_SOFTMAX:
            x_s, x_e = registers[src_a]
            axis = param if param != 0 else -1
            r_s, r_e = phi_softmax(x_s, x_e, axis=axis)
            registers[dst] = (r_s, r_e)

        elif opcode == OP_SCALE:
            x_s, x_e = registers[src_a]
            r_s, r_e = phi_scale(x_s, x_e, param)
            registers[dst] = (r_s, r_e)

        elif opcode == OP_RESHAPE:
            x_s, x_e = registers[src_a]
            new_shape = tuple(shape_table[param])
            registers[dst] = (x_s.reshape(new_shape), x_e.reshape(new_shape))

        elif opcode == OP_TRANSPOSE:
            x_s, x_e = registers[src_a]
            axes = tuple(shape_table[param])
            registers[dst] = (np.transpose(x_s, axes), np.transpose(x_e, axes))

        elif opcode == OP_REPEAT:
            x_s, x_e = registers[src_a]
            axis = param & 0xFF
            count = (param >> 8) & 0xFFFFFF
            registers[dst] = (
                np.repeat(x_s, count, axis=axis),
                np.repeat(x_e, count, axis=axis)
            )

        elif opcode == OP_SLICE:
            x_s, x_e = registers[src_a]
            vals = shape_table[param]
            axis, start, end = vals[0], vals[1], vals[2]
            slices = [slice(None)] * x_s.ndim
            slices[axis] = slice(start, end)
            slices = tuple(slices)
            registers[dst] = (x_s[slices].copy(), x_e[slices].copy())

        elif opcode == OP_BROADCAST_ADD:
            x_s, x_e = registers[src_a]
            b_s, b_e = self.blobs.get(blob_ref)
            r_s, r_e = phi_add(x_s, x_e, b_s, b_e)
            registers[dst] = (r_s, r_e)

        elif opcode == OP_CAUSAL_MASK:
            x_s, x_e = registers[src_a]
            mask_val = np.int16(param)
            # Apply causal mask: set future positions to mask_val
            if x_s.ndim >= 2:
                seq_len = x_s.shape[-1]
                mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
                r_s = x_s.copy()
                r_e = x_e.copy()
                if r_s.ndim == 2:
                    r_s[mask] = 1
                    r_e[mask] = mask_val
                else:
                    for idx in np.ndindex(r_s.shape[:-2]):
                        r_s[idx][mask] = 1
                        r_e[idx][mask] = mask_val
                registers[dst] = (r_s, r_e)
            else:
                registers[dst] = (x_s.copy(), x_e.copy())

        elif opcode == OP_NEGATE:
            x_s, x_e = registers[src_a]
            r_s, r_e = phi_negate(x_s, x_e)
            registers[dst] = (r_s, r_e)

        elif opcode == OP_CONCAT:
            a_s, a_e = registers[src_a]
            b_s, b_e = registers[src_b]
            axis = param if param >= 0 else a_s.ndim + param
            registers[dst] = (
                np.concatenate([a_s, b_s], axis=axis),
                np.concatenate([a_e, b_e], axis=axis)
            )

        elif opcode == OP_LOAD:
            s, e = self.blobs.get(blob_ref)
            registers[dst] = (s.copy(), e.copy())

        elif opcode == OP_COPY:
            x_s, x_e = registers[src_a]
            registers[dst] = (x_s.copy(), x_e.copy())

        else:
            raise ValueError(f"Unknown opcode: 0x{opcode:02x}")


# ---------------------------------------------------------------------------
# Protocol Handler
# ---------------------------------------------------------------------------
class PhiComputeHandler:
    """Handles the binary protocol for a single client connection."""

    def __init__(self, conn, blob_store, executor):
        self.conn = conn
        self.blobs = blob_store
        self.executor = executor

    def recv_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.conn.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("Client disconnected")
            buf.extend(chunk)
        return bytes(buf)

    def send_response(self, status, payload, request_id=0):
        header = MAGIC_RSP + struct.pack('<BBH I Q',
            1, status, 0, len(payload), request_id)
        self.conn.sendall(header + payload)

    def handle_message(self):
        """Read and process one message. Returns False on shutdown."""
        raw = self.recv_exact(HEADER_SIZE)
        magic = raw[0:4]
        if magic != MAGIC_REQ:
            raise ValueError(f"Bad request magic: {magic!r}")

        msg_type = raw[5]
        payload_len = struct.unpack('<I', raw[8:12])[0]
        request_id = struct.unpack('<Q', raw[12:20])[0]

        payload = self.recv_exact(payload_len) if payload_len > 0 else b''

        try:
            if msg_type == MSG_PING:
                self.send_response(STATUS_OK, b'phi-compute-node v1', request_id)

            elif msg_type == MSG_STORE:
                offset = 0
                blob_id = struct.unpack('<Q', payload[offset:offset+8])[0]; offset += 8
                compressed = payload[offset]; offset += 1
                signs, exps, _ = decode_phi_tensor(payload, offset)
                self.blobs.store(blob_id, signs, exps)
                self.send_response(STATUS_OK, b'', request_id)

            elif msg_type == MSG_DROP:
                blob_id = struct.unpack('<Q', payload[0:8])[0]
                self.blobs.drop(blob_id)
                self.send_response(STATUS_OK, b'', request_id)

            elif msg_type == MSG_LIST:
                entries = self.blobs.list_all()
                resp = struct.pack('<I', len(entries))
                for bid, shape, nbytes in entries:
                    resp += struct.pack('<Q', bid)
                    resp += struct.pack('<B', len(shape))
                    for d in shape:
                        resp += struct.pack('<I', d)
                    resp += struct.pack('<Q', nbytes)
                self.send_response(STATUS_OK, resp, request_id)

            elif msg_type == MSG_EXEC:
                offset = 0
                instr_bytes = payload[offset:offset+INSTRUCTION_SIZE]; offset += INSTRUCTION_SIZE
                opcode, dst, src_a, src_b = struct.unpack('<BBBB', instr_bytes[0:4])
                blob_ref = struct.unpack('<Q', instr_bytes[4:12])[0]
                param = struct.unpack('<i', instr_bytes[12:16])[0]

                n_inputs = payload[offset]; offset += 1
                registers = {}
                for _ in range(n_inputs):
                    reg_id = payload[offset]; offset += 1
                    signs, exps, offset = decode_phi_tensor(payload, offset)
                    registers[reg_id] = (signs, exps)

                self.executor.execute(opcode, dst, src_a, src_b, blob_ref, param,
                                      registers, [])
                r_s, r_e = registers[dst]
                self.send_response(STATUS_OK, encode_phi_tensor(r_s, r_e), request_id)

            elif msg_type == MSG_PROGRAM:
                offset = 0
                n_instructions = struct.unpack('<H', payload[offset:offset+2])[0]; offset += 2
                n_inputs = payload[offset]; offset += 1
                n_outputs = payload[offset]; offset += 1
                n_shapes = payload[offset]; offset += 1

                # Parse shape table
                shape_table = []
                for _ in range(n_shapes):
                    n_vals = payload[offset]; offset += 1
                    vals = []
                    for _ in range(n_vals):
                        v = struct.unpack('<i', payload[offset:offset+4])[0]; offset += 4
                        vals.append(v)
                    shape_table.append(vals)

                # Parse instructions
                instructions = []
                for _ in range(n_instructions):
                    ib = payload[offset:offset+INSTRUCTION_SIZE]; offset += INSTRUCTION_SIZE
                    opcode, dst, src_a, src_b = struct.unpack('<BBBB', ib[0:4])
                    blob_ref = struct.unpack('<Q', ib[4:12])[0]
                    param = struct.unpack('<i', ib[12:16])[0]
                    instructions.append((opcode, dst, src_a, src_b, blob_ref, param))

                # Parse inputs
                registers = {}
                for _ in range(n_inputs):
                    reg_id = payload[offset]; offset += 1
                    signs, exps, offset = decode_phi_tensor(payload, offset)
                    registers[reg_id] = (signs, exps)

                # Parse output register list
                output_regs = []
                for _ in range(n_outputs):
                    output_regs.append(payload[offset]); offset += 1

                # Execute all instructions
                for opcode, dst, src_a, src_b, blob_ref, param in instructions:
                    self.executor.execute(opcode, dst, src_a, src_b, blob_ref, param,
                                          registers, shape_table)

                # Return requested outputs
                resp = b''
                for reg_id in output_regs:
                    r_s, r_e = registers[reg_id]
                    resp += encode_phi_tensor(r_s, r_e)
                self.send_response(STATUS_OK, resp, request_id)

            elif msg_type == MSG_SHUTDOWN:
                self.send_response(STATUS_OK, b'', request_id)
                return False

            else:
                self.send_response(STATUS_ERR,
                    f"Unknown message type: 0x{msg_type:02x}".encode(), request_id)

        except Exception as e:
            self.send_response(STATUS_ERR, str(e).encode('utf-8'), request_id)

        return True

    def run(self):
        """Process messages until shutdown or disconnect."""
        while True:
            try:
                if not self.handle_message():
                    break
            except ConnectionError:
                break


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------
class PhiComputeServer:
    """TCP server for the φ-compute node."""

    def __init__(self, host='0.0.0.0', port=7619):
        self.host = host
        self.port = port
        self.blob_store = BlobStore()
        self.executor = InstructionExecutor(self.blob_store)
        self._running = False

    def serve_forever(self):
        """Listen for connections and handle them sequentially."""
        # Initialize LUTs
        print("Initializing LUTs...")
        t0 = time.time()
        get_fixed_lut()
        get_silu_lut()
        get_softmax_lut()
        print(f"  LUTs ready ({time.time()-t0:.1f}s)")

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.bind((self.host, self.port))
        sock.listen(1)
        self._running = True

        print(f"φ-compute node listening on {self.host}:{self.port}")
        print(f"  Blobs: {len(self.blob_store.blobs)}")
        print(f"  Ready for connections.")

        try:
            while self._running:
                sock.settimeout(1.0)
                try:
                    conn, addr = sock.accept()
                except socket.timeout:
                    continue

                print(f"  Client connected: {addr}")
                handler = PhiComputeHandler(conn, self.blob_store, self.executor)
                try:
                    handler.run()
                except Exception as e:
                    print(f"  Client error: {e}")
                finally:
                    conn.close()
                    print(f"  Client disconnected: {addr}")

        except KeyboardInterrupt:
            print("\nShutting down...")
        finally:
            sock.close()

    def stop(self):
        self._running = False


# ---------------------------------------------------------------------------
# In-process "loopback" server for demos/testing
# ---------------------------------------------------------------------------
class LoopbackServer:
    """
    In-process server that processes messages without TCP.

    Used for demos and testing — same logic as the real server,
    but communicates via method calls instead of sockets.
    """

    def __init__(self):
        self.blob_store = BlobStore()
        self.executor = InstructionExecutor(self.blob_store)

    def store(self, blob_id, signs, exps):
        self.blob_store.store(blob_id, signs, exps)

    def drop(self, blob_id):
        self.blob_store.drop(blob_id)

    def list_blobs(self):
        return self.blob_store.list_all()

    def exec_instruction(self, opcode, dst, src_a, src_b, blob_ref, param,
                          inputs, shape_table=None):
        """Execute one instruction with provided input registers."""
        registers = dict(inputs)
        self.executor.execute(opcode, dst, src_a, src_b, blob_ref, param,
                              registers, shape_table or [])
        return registers[dst]

    def run_program_data(self, instructions, inputs, output_regs, shape_table=None):
        """
        Execute a program given as structured data.

        Args:
            instructions: list of (opcode, dst, src_a, src_b, blob_ref, param)
            inputs: dict of {reg_id: (signs, exps)}
            output_regs: list of register IDs to return
            shape_table: list of shape entries

        Returns:
            list of (signs, exps) for each output register
        """
        registers = dict(inputs)
        for opcode, dst, src_a, src_b, blob_ref, param in instructions:
            self.executor.execute(opcode, dst, src_a, src_b, blob_ref, param,
                                  registers, shape_table or [])
        return [registers[r] for r in output_regs]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='φ-Compute Node Server')
    parser.add_argument('--host', default='0.0.0.0', help='Bind address')
    parser.add_argument('--port', type=int, default=7619, help='Port')
    args = parser.parse_args()

    server = PhiComputeServer(args.host, args.port)
    server.serve_forever()


if __name__ == '__main__':
    main()
