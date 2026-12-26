# Decoding Server Message Format

Byte-level reference for the four data-plane RPCs the decoding server
accepts: `enqueue_syndromes`, `get_corrections`, `get_logical_measurements`,
and `reset_decoder`.

Source of truth in code:

| File | Contents |
|---|---|
| `libs/qec/include/cudaq/qec/realtime/decoder_rpc_wire_format.h` | Function IDs, payload structs, `RpcStatus`, size `static_assert`s |
| `libs/qec/lib/realtime/decoding-server-cqr/RpcSlot.h` | Request parsers and response writers |
| `libs/qec/lib/realtime/decoding-server-cqr/decoding_server_cqr.cpp` | Routing and handler-schema registration |
| `libs/qec/lib/realtime/decoding-server-cqr/DecodingSession.cpp` | Per-message semantics and status codes |
| `libs/qec/lib/realtime/simulation-cqr/simulation_cqr_device.cpp` | Client side: kernel API → wire |

## Conventions

- All scalars are little-endian.
- Payloads are tightly packed: no padding between fields, no trailing padding.
  `arg_len` / `result_len` are exact byte counts.
- 64-bit integers are registered as `CUDAQ_TYPE_INT64` (8 bytes) and
  interpreted as unsigned by the server. A negative `decoder_id` resolves to
  `INVALID_DECODER`.
- `bool` is `CUDAQ_TYPE_UINT8`: `0x00` = false, non-zero = true; send `0x01`.
- `CUDAQ_TYPE_BIT_PACKED` (`std::vector<bool>`): bit `i` is bit `i mod 8` of
  byte `i / 8` (LSB-first); unused high bits of the last byte are zero;
  `ceil(N/8)` data bytes. As a **request argument** it is preceded by a
  `uint64` element count `N` (this is what the `cc.device_call` lowering
  emits). As a **response result** there is no prefix; `result_len` is the
  byte count.
- `function_id = fnv1a_32(<callee name>)`.

## Framing

Request = 24-byte `RPCHeader` + payload. Response = 24-byte `RPCResponse` +
result payload (if any). Both from cudaq-realtime's `rpc_wire_format.h`.

```text
Offset   | Size | Request        | Response
---------+------+----------------+---------------------------------------
 0 ..  3 | 4    | magic          | magic       0x43555152 req / 0x43555153 resp
 4 ..  7 | 4    | function_id    | status      int32, 0 = OK
 8 .. 11 | 4    | arg_len        | result_len  0 on any error
12 .. 15 | 4    | request_id     | request_id  echoed
16 .. 23 | 8    | ptp_timestamp  | ptp_timestamp  echoed (0 if unused)
```

The server fills the response fields first and release-stores `magic` last.
Every request, including the fire-and-forget ones, gets a response; callers
that do not need it simply do not wait.

| RPC | `function_id` | `arg_len` | Result payload |
|---|---|---|---|
| `enqueue_syndromes` | `0x7ED8BE82` | `32 + ceil(N/8)` | none |
| `get_corrections` | `0x882D5BA1` | `17` | `ceil(R/8)` bytes |
| `get_logical_measurements` | `0x3056A149` | `25` | `ceil(R/8)` bytes |
| `reset_decoder` | `0x977A59CF` | `8` | none |

## `enqueue_syndromes`

Kernel API: `void enqueue_syndromes(uint64_t decoder_id, const std::vector<measure_result>& syndromes, uint64_t tag)`.
The wrapper emits the on-wire order `(decoder_id, counter = tag, syndrome_mapping_id = 0, syndrome_bits)`.

To select another configured mapping, use
`enqueue_syndromes_mapped(decoder_id, syndromes, tag, syndrome_mapping_id)`.
It uses the same RPC function ID and payload layout; the mapping ID selects a
row in the server configuration's `syndrome_mapping` table. A row with
`type: final` marks the terminal readout and ends the shot. The memory-experiment
generator emits mapping ID `0` for BULK and `1` for FINAL; other configurations
may assign different IDs. The `counter`/`tag` does not select a mapping or end
a shot. A configuration without explicit mappings accepts the default
pass-through BULK mapping, ID `0`.

Schema: `args = { INT64, INT64, INT64, BIT_PACKED }`, no results.

`N` = syndrome bits, `B = ceil(N/8)`:

```text
Offset       | Size | Field
-------------+------+---------------------------------------------------
24 .. 31     | 8    | decoder_id
32 .. 39     | 8    | counter             application breadcrumb (`tag`); position in the shot with require_sequential_counter
40 .. 47     | 8    | syndrome_mapping_id configured mapping row ID
48 .. 55     | 8    | element count == N  (the vector's own prefix)
56 .. 56+B-1 | B    | syndrome bits       LSB-first
```

Status:

| Condition | `status` |
|---|---|
| Accepted (not necessarily decoded) | `OK` |
| `arg_len < 32 + B`, `N == 0`, `N > 2^20`, or mapping ID not configured | `BAD_REQUEST`, session latched `failed` |
| Input queue full for `async_enqueue_wait_us` | `BUSY`, shot dropped |
| Shot dropped, by this request or an earlier one (see the status codes below) | `SYNDROMES_DROPPED` |

A decoder-side failure after acceptance cannot be reported here. The session
latches `failed` and the next `get_corrections` returns `INTERNAL_ERROR`; only
`reset_decoder` clears it.

## `get_corrections`

Kernel API: `std::vector<bool> get_corrections(uint64_t decoder_id, uint64_t return_size, bool reset)`.
The OUT vector's length is what the lowering sends as `return_size`.

Schema: `args = { INT64, INT64, UINT8 }`, `results = { BIT_PACKED }`.

Request (41 bytes total):

```text
Offset   | Size | Field
---------+------+-----------------------------------------
24 .. 31 | 8    | decoder_id
32 .. 39 | 8    | return_size == R
40       | 1    | reset        0x00 / 0x01, not padded
```

Response, `C = ceil(R/8)`:

```text
Offset       | Size | Field
-------------+------+-----------------------------------------
24 .. 24+C-1 | C    | corrections  LSB-first, no count prefix
```

| Condition | `status` | `result_len` |
|---|---|---|
| Decode complete, `R` == decoder observable count | `OK` | `C` |
| `arg_len < 17`, `R <= 0`, or `R != observable count` | `BAD_REQUEST` | 0 |
| No decode completed yet in this epoch, or `enqueues_per_shot` is set and the shot's FINAL round has not arrived | `NOT_READY` | 0 |
| `reset = 1` on a decoder with logical measurements before its shot has ended | `NOT_READY` | 0 |
| Session latched `failed`, or decoder threw | `INTERNAL_ERROR` | 0 |
| Shot dropped (see the status codes below) | `SYNDROMES_DROPPED` | 0 |

`reset = 1` clears the correction bits after copying them out (decoder
`clear_corrections()`); queued syndromes and decoder state survive. A decoder
with logical measurements applies every correction of the shot to them, so it
is consumed only once a FINAL round has ended the shot: a client polling with
`reset = 1` gets `NOT_READY` until then.

Example: `decoder_id = 1`, `return_size = 3`, `reset = 1`, `request_id = 7`;
corrections `{1, 0, 1}`:

```text
req:  52 51 55 43  A1 5B 2D 88  11 00 00 00  07 00 00 00  00×8
      01 00 00 00 00 00 00 00   03 00 00 00 00 00 00 00   01
resp: 53 51 55 43  00 00 00 00  01 00 00 00  07 00 00 00  00×8
      05
```

## `get_logical_measurements`

Kernel API: `std::vector<bool> get_logical_measurements(uint64_t decoder_id, uint64_t first, uint64_t return_size, bool reset)`.
Reads logical measurements `[first, first + R)`: the raw logical readout with
the decoder's corrections applied. Only a task graph with a logical output,
one a `logical_readout` node feeds, has them. Each is released once its
readout has arrived and every correction that can flip it is committed; all
are released by the FINAL round.

Schema: `args = { INT64, INT64, INT64, UINT8 }`, `results = { BIT_PACKED }`.

Request (49 bytes total):

```text
Offset   | Size | Field
---------+------+-----------------------------------------
24 .. 31 | 8    | decoder_id
32 .. 39 | 8    | first
40 .. 47 | 8    | return_size == R
48       | 1    | reset        0x00 / 0x01, not padded
```

Response, `C = ceil(R/8)`:

```text
Offset       | Size | Field
-------------+------+-------------------------------------------------
24 .. 24+C-1 | C    | logical measurements  LSB-first; bit i is first + i
```

| Condition | `status` | `result_len` |
|---|---|---|
| Every logical measurement in the range released | `OK` | `C` |
| `arg_len < 25`, `R = 0`, `[first, first + R)` runs past the logical measurements, or the decoder has none | `BAD_REQUEST` | 0 |
| One in the range not released yet, or before the shot has ended with `reset = 1` or `enqueues_per_shot` set | `NOT_READY` | 0 |
| Session latched `failed`, or decoder threw | `INTERNAL_ERROR` | 0 |
| Shot dropped (see the status codes below) | `SYNDROMES_DROPPED` | 0 |

`reset = 1` consumes the shot after copying, as `get_corrections` does. A
reset read of either result consumes the shot for both: after
`get_corrections` with `reset = 1`, this read answers `NOT_READY` until the
next shot releases. Read the logical measurements first, or read the
corrections with `reset = 0`. A `device_graph` ring does not register this
function: it serves only plain
decoders and single-node graphs, neither of which has logical measurements.

## `reset_decoder`

Kernel API: `void reset_decoder(uint64_t decoder_id)`. Full reset: clears
queued syndromes, corrections, and the `failed` latch.

Schema: `args = { INT64 }`, no results.

```text
Offset   | Size | Field
---------+------+------------
24 .. 31 | 8    | decoder_id
```

| Condition | `status` |
|---|---|
| Reset succeeded | `OK` |
| `arg_len < 8` | `BAD_REQUEST` |
| Decoder threw | `INTERNAL_ERROR`, session latched `failed` |

## Routing and status codes

Before parsing, the dispatcher checks `magic`, reads payload bytes 0..7 as
`decoder_id` to find the session, then dispatches on `function_id`. Any new
message must keep `decoder_id` at offset 24.

| `status` | Value | Meaning |
|---|---|---|
| `OK` | 0 | Success |
| `INVALID_DECODER` | 1 | `decoder_id` not registered |
| `BAD_REQUEST` | 2 | Bad magic, unknown `function_id`, or the per-RPC checks above |
| `INTERNAL_ERROR` | 3 | Decoder exception, or latched enqueue failure |
| `NOT_READY` | 4 | A read before its result is ready; retry |
| `BUSY` | 5 | `enqueue_syndromes` only, and only with `async_enqueue_wait_us` set to 0 or more: the decoder's input queue stayed full for that long and this round was not accepted |
| `SYNDROMES_DROPPED` | 6 | This shot's input is incomplete: an earlier round was answered `BUSY`, or (with `require_sequential_counter: true`) a request's `counter` was not its position in the shot (0, 1, 2, ...), or a round followed FINAL without a reset, or (with `enqueues_per_shot`) the shot did not end at the configured length. Further rounds are not accepted and no result exists until `reset_decoder` |

`arg_len` is validated as a lower bound; trailing bytes beyond the payload are
ignored. Senders should still emit exact lengths.
