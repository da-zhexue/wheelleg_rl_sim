"""Wire-protocol tests: CRC tables, frame codec, resynchronisation, layout.

The CRC expectations are deliberately *derived* in this file (bit at a time)
instead of being copied from ``crc.c``, so a transcription error in
``src/ctrl/protocol.py`` cannot hide.

Note on the parametrisation: ``crc.c`` documents CRC8 ``G(x) = x^8+x^5+x^4+1``
(poly 0x31) and CRC16-CCITT (poly 0x1021), but its tables are the **reflected**
(LSB-first) form, i.e. 0x8C and 0x8408 with the CRC shifted right.  Both readings
are implemented below; the tests pin the reflected one because that is what the
firmware actually computes, and assert the MSB-first reading does *not* match.
"""

from __future__ import annotations

import random
import struct

import numpy as np
import pytest

from ctrl import protocol as P

# =============================================================================
# Reference implementations (bit at a time, no tables)
# =============================================================================


def ref_crc8_lsb(data: bytes) -> int:
    """CRC8, reflected poly 0x8C (= reversal of 0x31), init 0xFF, no final xor."""
    crc = 0xFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc >> 1) ^ 0x8C) if (crc & 1) else (crc >> 1)
    return crc


def ref_crc16_lsb(data: bytes) -> int:
    """CRC-16, reflected poly 0x8408 (= reversal of 0x1021), init 0xFFFF."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc >> 1) ^ 0x8408) if (crc & 1) else (crc >> 1)
    return crc


def step8_lsb(state: int, poly: int, width: int) -> int:
    """The 8 reflected shifts of ``state``: what a table entry stores."""
    for _ in range(8):
        state = ((state >> 1) ^ poly) if (state & 1) else (state >> 1)
    return state & ((1 << width) - 1)


def step8_msb(state: int, poly: int, width: int) -> int:
    """The 8 MSB-first shifts of ``state``: the other (unused) parametrisation."""
    top = 1 << (width - 1)
    mask = (1 << width) - 1
    for _ in range(8):
        state = ((state << 1) ^ poly) & mask if (state & top) else (state << 1) & mask
    return state


def ref_crc8_msb(data: bytes) -> int:
    """The MSB-first reading of ``G(x) = x^8+x^5+x^4+1`` (poly 0x31)."""
    crc = 0xFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x31) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return crc


def ref_crc16_msb(data: bytes) -> int:
    """The MSB-first reading of CCITT (poly 0x1021)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


def table_driven(data: bytes, table: tuple[int, ...], width_bits: int) -> int:
    """The firmware's table update, written from crc.c by hand."""
    crc = 0xFF if width_bits == 8 else 0xFFFF
    mask = 0xFF if width_bits == 8 else 0xFFFF
    for byte in data:
        if width_bits == 8:
            crc = table[(crc ^ byte) & 0xFF]
        else:
            crc = (crc >> 8) ^ table[(crc ^ byte) & 0xFF]
        crc &= mask
    return crc


# =============================================================================
# CRC tables
# =============================================================================


def test_crc_tables_have_256_entries():
    assert len(P.CRC8_TABLE) == 256
    assert len(P.CRC16_TABLE) == 256
    assert all(0 <= v <= 0xFF for v in P.CRC8_TABLE)
    assert all(0 <= v <= 0xFFFF for v in P.CRC16_TABLE)


def test_crc8_table_matches_bitwise_lsb_first():
    """Every entry is the 8 reflected shifts of the table index."""
    assert list(P.CRC8_TABLE) == [step8_lsb(i, 0x8C, 8) for i in range(256)]


def test_crc16_table_matches_bitwise_lsb_first():
    assert list(P.CRC16_TABLE) == [step8_lsb(i, 0x8408, 16) for i in range(256)]


def test_crc_tables_are_the_reflected_variant_not_msb_first():
    """Document the actual parametrisation: the tables are LSB-first.

    ``crc.c``'s comment names polynomials 0x31 / 0x1021, but the MSB-first
    construction from those polynomials produces a different table.  The table
    (and therefore the firmware) wins; the reflected form 0x8C / 0x8408 is what
    is on the wire.
    """
    msb8 = [step8_msb(i, 0x31, 8) for i in range(256)]
    msb16 = [step8_msb(i, 0x1021, 16) for i in range(256)]
    assert list(P.CRC8_TABLE) != msb8, "tables unexpectedly match the MSB-first poly"
    assert list(P.CRC16_TABLE) != msb16
    # ... and the entries a coder checks first differ too:
    assert P.CRC8_TABLE[1] == 0x5E  # MSB-first 0x31 gives 0x31
    assert msb8[1] == 0x31
    assert P.CRC16_TABLE[1] == 0x1189
    # For a 16-bit MSB-first table over an 8-bit index the polynomial is never
    # reached (eight left shifts stay below 0x8000), so the "table" would just be
    # i << 8 -- a good illustration of why this reading cannot be the firmware's.
    assert msb16 == [i << 8 for i in range(256)]
    assert all(msb16[i] != P.CRC16_TABLE[i] for i in range(1, 256))
    # The full data path also differs (not just the table generator).
    assert ref_crc8_msb(b"123456789") != P.crc8(b"123456789")
    assert ref_crc16_msb(b"123456789") != P.crc16(b"123456789")


def test_crc_helpers_match_the_tables():
    rng = random.Random(1234)
    for _ in range(64):
        data = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 40)))
        assert P.crc8(data) == table_driven(data, P.CRC8_TABLE, 8)
        assert P.crc16(data) == table_driven(data, P.CRC16_TABLE, 16)
        assert P.crc8(data) == ref_crc8_lsb(data)
        assert P.crc16(data) == ref_crc16_lsb(data)


def test_crc_init_values_on_empty_input():
    assert P.crc8(b"") == 0xFF == P.CRC8_INIT
    assert P.crc16(b"") == 0xFFFF == P.CRC16_INIT


def test_crc_known_vectors():
    """``123456789`` -> the reflected CCITT value without the final xor."""
    payload = b"123456789"
    assert P.crc8(payload) == 0x0B
    # CRC-16/X-25 (reflected 0x1021, init 0xFFFF) is 0x906E with xorout 0xFFFF;
    # crc.c has no final xor, so the value here is its complement.
    assert P.crc16(payload) == 0x6F91
    assert P.crc16(payload) ^ 0xFFFF == 0x906E


def test_verify_semantics_match_crc_c():
    data = bytes([0xA5, 128, 0, 7])
    frame8 = data + bytes([P.crc8(data)])
    assert P.verify_crc8(frame8)
    assert not P.verify_crc8(frame8[:-1] + bytes([frame8[-1] ^ 0x01]))
    assert not P.verify_crc8(b"\x00\x01")  # too short, crc.c returns 0

    frame16 = data + struct.pack("<H", P.crc16(data))
    assert P.verify_crc16(frame16)
    assert not P.verify_crc16(frame16[:-1] + bytes([frame16[-1] ^ 0x01]))
    assert not P.verify_crc16(b"\x00\x01")


# =============================================================================
# Frame layout / sizes
# =============================================================================


def test_payload_sizes_match_the_firmware_structs():
    assert P.STATE_PAYLOAD_LEN == 128
    assert P.CTRL_PAYLOAD_LEN == 40
    assert P.STATE_STRUCT.size == 128
    assert P.CMD_STRUCT.size == 40
    assert len(P.RobotState().to_payload()) == 128
    assert len(P.RobotCommand().to_payload()) == 40
    assert P.FRAME_OVERHEAD == 9
    assert P.SOF == 0xA5
    assert P.CMD_ID_STATE == 0x0301
    assert P.CMD_ID_CTRL == 0x0302


def test_frame_is_little_endian_and_laid_out_like_nuc_c():
    payload = bytes(range(P.CTRL_PAYLOAD_LEN))
    frame = P.encode_frame(P.CMD_ID_CTRL, 0x1234, payload)
    assert len(frame) == 9 + P.CTRL_PAYLOAD_LEN

    assert frame[0] == 0xA5
    assert frame[1:3] == struct.pack("<H", P.CTRL_PAYLOAD_LEN)
    assert frame[3] == 0x34  # only the low byte of seq is on the wire
    assert frame[4] == P.crc8(frame[0:4])
    assert frame[5:7] == struct.pack("<H", 0x0302)
    assert frame[7:7 + P.CTRL_PAYLOAD_LEN] == payload
    assert frame[-2:] == struct.pack("<H", P.crc16(frame[:-2]))


def test_state_payload_field_placement():
    """Offsets of usb_vcp_state_t, checked against the packed C struct."""
    state = P.RobotState(
        tick_ms=0x01020304,
        seq=0x11,
        cmd_seq=0x22,
        status=P.STATUS_ENABLED | P.STATUS_USB_READY,
        error=0b100001,
        q_hip=np.array([1.0, -2.0, 3.0, -4.0], np.float32),
        dq_hip=np.array([0.5, 0.6, 0.7, 0.8], np.float32),
        dq_wheel=np.array([9.0, -9.0], np.float32),
        tau_hip=np.array([0.1, 0.2, 0.3, 0.4], np.float32),
        tau_wheel=np.array([0.5, 0.6], np.float32),
        pitch=0.11,
        roll=0.22,
        pitch_rate=0.33,
        roll_rate=0.44,
        yaw_rate=0.55,
        acc_b=np.array([1.5, 2.5, 3.5], np.float32),
        v_body=np.array([0.7, 0.8], np.float32),
        kp_hip=40.0,
        kd_hip=0.3,
    )
    blob = state.to_payload()
    assert struct.unpack("<I", blob[0:4])[0] == 0x01020304
    assert struct.unpack("<I", blob[4:8])[0] == 0x11
    assert struct.unpack("<I", blob[8:12])[0] == 0x22
    assert struct.unpack("<H", blob[12:14])[0] == state.status
    assert struct.unpack("<H", blob[14:16])[0] == 0b100001
    assert struct.unpack("<4f", blob[16:32]) == pytest.approx([1.0, -2.0, 3.0, -4.0])
    assert struct.unpack("<4f", blob[32:48]) == pytest.approx([0.5, 0.6, 0.7, 0.8])
    assert struct.unpack("<2f", blob[48:56]) == pytest.approx([9.0, -9.0])
    assert struct.unpack("<4f", blob[56:72]) == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert struct.unpack("<2f", blob[72:80]) == pytest.approx([0.5, 0.6])
    assert struct.unpack("<f", blob[80:84])[0] == pytest.approx(0.11, abs=1e-6)
    assert struct.unpack("<f", blob[84:88])[0] == pytest.approx(0.22, abs=1e-6)
    assert struct.unpack("<3f", blob[100:112]) == pytest.approx([1.5, 2.5, 3.5])
    assert struct.unpack("<2f", blob[112:120]) == pytest.approx([0.7, 0.8])
    assert struct.unpack("<f", blob[120:124])[0] == pytest.approx(40.0)
    assert struct.unpack("<f", blob[124:128])[0] == pytest.approx(0.3, abs=1e-6)

    # and back again
    decoded = P.RobotState.from_payload(blob)
    np.testing.assert_allclose(decoded.q_hip, state.q_hip)
    np.testing.assert_allclose(decoded.v_body, state.v_body)
    assert decoded.tick_ms == 0x01020304
    assert decoded.has_status(P.STATUS_ENABLED)
    assert decoded.enabled and decoded.usb_ready and not decoded.calibrated
    assert decoded.motor_errors == [1, 0, 0, 0, 0, 1]


def test_airborne_status_bits_fit_the_existing_payload():
    """``status`` bits 7/8 (per-leg "off the ground") must not change the layout."""
    assert P.STATUS_LEFT_AIRBORNE == 1 << 7
    assert P.STATUS_RIGHT_AIRBORNE == 1 << 8
    # neither bit collides with an existing one, and both fit the u16 field
    used = (
        P.STATUS_USB_READY,
        P.STATUS_RX_ALIVE,
        P.STATUS_ENABLED,
        P.STATUS_CALIBRATED,
        P.STATUS_CMD_TIMEOUT,
        P.STATUS_PS2_START,
        P.STATUS_ARMED,
        P.STATUS_LEFT_AIRBORNE,
        P.STATUS_RIGHT_AIRBORNE,
    )
    assert len(set(used)) == len(used)
    assert max(used) < 1 << 16

    state = P.RobotState(
        status=P.STATUS_ENABLED | P.STATUS_LEFT_AIRBORNE | P.STATUS_RIGHT_AIRBORNE
    )
    blob = state.to_payload()
    assert len(blob) == P.STATE_PAYLOAD_LEN == 128
    assert struct.unpack("<H", blob[12:14])[0] == state.status
    # the frame around it is still 9 + 128 bytes
    assert len(P.encode_frame(P.CMD_ID_STATE, 0, blob)) == 137


def test_airborne_bits_decode_into_named_properties():
    """The wire flags are per *physical* leg; the sim labels are the mirror image."""
    def decode(status: int) -> P.RobotState:
        return P.RobotState.from_payload(P.RobotState(status=status).to_payload())

    plain = decode(0)
    assert plain.airborne_left is False and plain.airborne_right is False

    left = decode(P.STATUS_LEFT_AIRBORNE)
    assert left.airborne_left is True and left.airborne_right is False

    right = decode(P.STATUS_RIGHT_AIRBORNE)
    assert right.airborne_left is False and right.airborne_right is True

    both = decode(P.STATUS_LEFT_AIRBORNE | P.STATUS_RIGHT_AIRBORNE)
    assert both.airborne_left and both.airborne_right
    # the other status helpers are unaffected
    assert both.enabled is False and both.armed is False


def test_command_payload_field_placement():
    command = P.RobotCommand(
        seq=0xDEADBEEF,
        enable=True,
        mode=3,
        flags=P.FLAG_CALIBRATE,
        q_hip=np.array([0.1, 0.2, 0.3, 0.4], np.float32),
        tau_wheel=np.array([-1.5, 1.5], np.float32),
        kp_hip=40.0,
        kd_hip=0.3,
    )
    blob = command.to_payload()
    assert struct.unpack("<I", blob[0:4])[0] == 0xDEADBEEF
    assert blob[4] == 1
    assert blob[5] == 3
    assert struct.unpack("<H", blob[6:8])[0] == P.FLAG_CALIBRATE
    assert struct.unpack("<4f", blob[8:24]) == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert struct.unpack("<2f", blob[24:32]) == pytest.approx([-1.5, 1.5])
    assert struct.unpack("<f", blob[32:36])[0] == pytest.approx(40.0)
    assert struct.unpack("<f", blob[36:40])[0] == pytest.approx(0.3, abs=1e-6)

    decoded = P.RobotCommand.from_payload(blob)
    assert decoded.seq == 0xDEADBEEF
    assert decoded.enable == 1
    assert decoded.has_flag(P.FLAG_CALIBRATE)
    np.testing.assert_allclose(decoded.tau_wheel, command.tau_wheel)


def test_payload_length_validation():
    with pytest.raises(ValueError):
        P.RobotState.from_payload(b"\x00" * 127)
    with pytest.raises(ValueError):
        P.RobotCommand.from_payload(b"\x00" * 41)
    with pytest.raises(ValueError):
        P.encode_frame(P.CMD_ID_CTRL, 0, b"\x00" * (P.MAX_PAYLOAD + 1))


# =============================================================================
# Encoder / incremental decoder
# =============================================================================


def _state_frame(seq: int = 0, q_hip=(0.1, 0.2, 0.3, 0.4)) -> bytes:
    state = P.RobotState(seq=seq, q_hip=np.array(q_hip, np.float32))
    return P.encode_frame(P.CMD_ID_STATE, seq, state.to_payload())


def test_encode_decode_roundtrip():
    state_payload = P.RobotState(seq=5, q_hip=np.arange(4, dtype=np.float32)).to_payload()
    ctrl_payload = P.RobotCommand(seq=9, enable=1).to_payload()
    stream = P.encode_frame(P.CMD_ID_STATE, 5, state_payload) + P.encode_frame(
        P.CMD_ID_CTRL, 9, ctrl_payload
    )
    frames, rest = P.decode_frames(stream)
    assert rest == b""
    assert [(f.cmd_id, f.seq, f.payload) for f in frames] == [
        (P.CMD_ID_STATE, 5, state_payload),
        (P.CMD_ID_CTRL, 9, ctrl_payload),
    ]
    assert P.RobotState.from_payload(frames[0].payload).seq == 5


@pytest.mark.parametrize("chunk", [1, 2, 3, 7, 8, 13, 64, 1000])
def test_stream_reassembly_with_chunked_input(chunk: int):
    stream = b"".join(_state_frame(seq=i) for i in range(6))
    buffer, frames = b"", []
    for start in range(0, len(stream), chunk):
        buffer += stream[start:start + chunk]
        got, buffer = P.decode_frames(buffer)
        frames.extend(got)
    assert [f.seq for f in frames] == list(range(6))
    assert buffer == b""


def test_random_chunk_boundaries():
    rng = random.Random(7)
    stream = b"".join(_state_frame(seq=i) for i in range(10))
    buffer, seqs = b"", []
    while stream:
        take = rng.randrange(1, 90)
        buffer += stream[:take]
        stream = stream[take:]
        got, buffer = P.decode_frames(buffer)
        seqs.extend(f.seq for f in got)
    got, buffer = P.decode_frames(buffer)
    seqs.extend(f.seq for f in got)
    assert seqs == list(range(10))
    assert buffer == b""


def test_partial_frame_is_returned_as_rest():
    frame = _state_frame()
    frames, rest = P.decode_frames(frame[:50])
    assert frames == []
    assert rest == frame[:50]
    frames, rest = P.decode_frames(rest + frame[50:])
    assert len(frames) == 1
    assert rest == b""


def test_corrupted_crc16_resyncs_on_the_next_frame():
    good = _state_frame(seq=1)
    bad = bytearray(_state_frame(seq=2))
    bad[20] ^= 0xFF  # inside the payload -> CRC16 fails
    last = _state_frame(seq=3)
    stats = P.ParserStats()
    frames, rest = P.decode_frames(good + bytes(bad) + last, stats)
    assert rest == b""
    assert [f.seq for f in frames] == [1, 3]
    assert stats.crc16_errors >= 1
    assert stats.frames == 2


def test_corrupted_crc8_resyncs():
    bad = bytearray(_state_frame(seq=1))
    bad[4] ^= 0xFF  # the CRC8 byte itself
    stats = P.ParserStats()
    frames, rest = P.decode_frames(bytes(bad) + _state_frame(seq=2), stats)
    assert rest == b""
    assert [f.seq for f in frames] == [2]
    assert stats.crc8_errors >= 1


def test_garbage_prefix_is_skipped():
    stats = P.ParserStats()
    stream = b"\x00\xff\xa5\x01\x02garbage" + _state_frame(seq=4)
    frames, rest = P.decode_frames(stream, stats)
    assert [f.seq for f in frames] == [4]
    assert rest == b""
    assert stats.garbage_bytes > 0
    # a trailing SOF with no length yet must be kept for the next chunk
    frames, rest = P.decode_frames(b"junk" + b"\xa5\x80", stats)
    assert frames == []
    assert rest == b"\xa5\x80"


def test_absurd_length_field_is_rejected_without_growing_the_buffer():
    stats = P.ParserStats()
    bogus = bytes([P.SOF, 0xFF, 0xFF, 0, 0, 0x01, 0x03])  # data_length 65535
    frames, rest = P.decode_frames(bogus + _state_frame(seq=8), stats)
    assert [f.seq for f in frames] == [8]
    assert rest == b""
    assert stats.bad_length >= 1


def test_decoder_never_raises_on_random_garbage():
    rng = random.Random(99)
    for _ in range(300):
        blob = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 120)))
        frames, rest = P.decode_frames(blob)
        assert isinstance(frames, list)
        assert isinstance(rest, bytes)


def test_unknown_cmd_id_is_returned_to_the_caller():
    frame = P.encode_frame(0x0A0B, 1, b"\x01\x02\x03")
    frames, _ = P.decode_frames(frame)
    assert len(frames) == 1
    assert frames[0].cmd_id == 0x0A0B
    assert frames[0].payload == b"\x01\x02\x03"


def test_frame_unpacks_like_the_documented_tuple():
    """``decode_frames`` yields ``(cmd_id, seq, payload)`` both ways round."""
    payload = P.RobotCommand(seq=3).to_payload()
    frames, _ = P.decode_frames(P.encode_frame(P.CMD_ID_CTRL, 9, payload))
    cmd_id, seq, data = frames[0]
    assert (cmd_id, seq, data) == (P.CMD_ID_CTRL, 9, payload)
    assert frames[0][0] == cmd_id and frames[0][2] == data
    assert len(frames[0]) == 3
    assert tuple(frames[0]) == (frames[0].cmd_id, frames[0].seq, frames[0].payload)


def test_decoder_accepts_bytearray_and_memoryview():
    frame = _state_frame(seq=2)
    for buf in (bytearray(frame), memoryview(frame)):
        frames, rest = P.decode_frames(buf)
        assert [f.seq for f in frames] == [2]
        assert rest == b""


def test_parser_stats_defaults():
    stats = P.ParserStats()
    assert stats.errors == 0
    assert (stats.frames, stats.crc8_errors, stats.crc16_errors) == (0, 0, 0)
