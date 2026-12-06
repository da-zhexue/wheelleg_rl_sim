"""USB-VCP wire protocol between the upper computer and the STM32 firmware.

This module is the Python mirror of ``wheelleg_rl/Module/USB_VCP/usb_vcp.h``
(frame layout, ``usb_vcp_state_t``, ``usb_vcp_cmd_t``) and of the CRC helpers in
``wheelleg_rl/BSP/algorithm/crc.c``.  The C contract is authoritative: every
field below appears in the same order, with the same type, and the payloads are
packed little-endian with 1-byte alignment (``__attribute__((packed))``), i.e.
``struct`` with ``"<"`` and no padding.

Frame format (identical to ``Module/NUC/nuc.c``)::

    [0]        SOF = 0xA5
    [1..2]     data_length  u16 LE   payload length, excluding the header and tail
    [3]        seq          u8       sender sequence (wraps at 256)
    [4]        crc8                  over [0..3], init 0xFF
    [5..6]     cmd_id       u16 LE
    [7..]      payload               data_length bytes
    [7+len..]  crc16        u16 LE    over [0..7+len-1], init 0xFFFF

    header = 7 bytes, tail = 2 bytes, total frame size = 9 + data_length

Note on ``USB_VCP_FRAME_HEADER_LEN``: an earlier revision of ``usb_vcp.h``
defined it as 9, which is the *total* framing overhead (7-byte header + 2-byte
CRC16), not the header.  The firmware parser has since been corrected to the
7/9 split above, so the concrete sizes on the wire are::

    control frame  0x0302, 40-byte payload  ->  49 bytes
    state frame    0x0301, 128-byte payload -> 137 bytes

(``HEADER_LEN`` and ``FRAME_OVERHEAD`` below carry those two numbers, and
``STATE_PAYLOAD_LEN`` / ``CTRL_PAYLOAD_LEN`` the payload sizes.)  Both were
verified in both directions against the C parser at read-chunk sizes
1/13/17/49/64/137.

A USB full-speed packet carries at most 64 bytes, so a single frame is split
over several OUT packets; :func:`decode_frames` is an incremental parser for the
resulting byte stream and resynchronises on garbage instead of raising.

CRC parametrisation
-------------------
``crc.c`` documents the CRC8 generator as ``G(x) = x^8 + x^5 + x^4 + 1``
(= 0x131, i.e. poly 0x31) and the CRC16 table as the usual CCITT polynomial
0x1021.  Both tables in that file are, however, the **reflected** (LSB-first)
form of those polynomials -- CRC8 poly 0x8C (the bit reversal of 0x31) and CRC16
poly 0x8408 (the bit reversal of 0x1021) -- and the update is done LSB-first:

    crc8  = CRC8_TABLE[(crc8 ^ byte) & 0xFF]              (an 8-bit CRC, so the
                                                           shifted-out high byte
                                                           is always zero)
    crc16 = (crc16 >> 8) ^ CRC16_TABLE[(crc16 ^ byte) & 0xFF]

which is exactly what ``Get_CRC8_Check_Sum`` / ``Get_CRC16_Check_Sum`` do.  The
tables below are copied verbatim from ``crc.c``; ``tests/test_protocol.py``
re-derives them with a bit-at-a-time LSB-first implementation and verifies that
the MSB-first reading of the documented polynomials does *not* reproduce them.
The table wins: the reflected parametrisation is the one on the wire.

Verify semantics (as in ``crc.c``)
---------------------------------
``Verify_CRC8_Check_Sum(p, n)``  compares ``crc8(p[0:n-1])`` with ``p[n-1]``.
``Verify_CRC16_Check_Sum(p, n)`` compares the low byte of
``crc16(p[0:n-2])`` with ``p[n-2]`` and the high byte with ``p[n-1]`` (little
endian on the wire); the firmware calls it with ``n = data_length + 9``, i.e. the
CRC is computed over the header *and* the payload.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "CRC8_INIT",
    "CRC16_INIT",
    "CRC8_TABLE",
    "CRC16_TABLE",
    "crc8",
    "crc16",
    "verify_crc8",
    "verify_crc16",
    "SOF",
    "HEADER_LEN",
    "TAIL_LEN",
    "FRAME_OVERHEAD",
    "CMD_ID_STATE",
    "CMD_ID_CTRL",
    "STATE_PAYLOAD_LEN",
    "CTRL_PAYLOAD_LEN",
    "MAX_PAYLOAD",
    "STATUS_USB_READY",
    "STATUS_RX_ALIVE",
    "STATUS_ENABLED",
    "STATUS_CALIBRATED",
    "STATUS_CMD_TIMEOUT",
    "STATUS_PS2_START",
    "STATUS_ARMED",
    "STATUS_LEFT_AIRBORNE",
    "STATUS_RIGHT_AIRBORNE",
    "FLAG_CALIBRATE",
    "Frame",
    "ParserStats",
    "encode_frame",
    "decode_frames",
    "RobotState",
    "RobotCommand",
]

# =============================================================================
# CRC (BSP/algorithm/crc.c)
# =============================================================================

CRC8_INIT = 0xFF
"""``CRC8_INIT`` of crc.c."""

CRC16_INIT = 0xFFFF
"""``CRC_INIT`` of crc.c."""

#: ``CRC8_TAB[256]`` of crc.c -- copied verbatim (reflected poly 0x8C, init 0xFF).
CRC8_TABLE: tuple[int, ...] = (
    0x00, 0x5E, 0xBC, 0xE2, 0x61, 0x3F, 0xDD, 0x83, 0xC2, 0x9C, 0x7E, 0x20,
    0xA3, 0xFD, 0x1F, 0x41, 0x9D, 0xC3, 0x21, 0x7F, 0xFC, 0xA2, 0x40, 0x1E,
    0x5F, 0x01, 0xE3, 0xBD, 0x3E, 0x60, 0x82, 0xDC, 0x23, 0x7D, 0x9F, 0xC1,
    0x42, 0x1C, 0xFE, 0xA0, 0xE1, 0xBF, 0x5D, 0x03, 0x80, 0xDE, 0x3C, 0x62,
    0xBE, 0xE0, 0x02, 0x5C, 0xDF, 0x81, 0x63, 0x3D, 0x7C, 0x22, 0xC0, 0x9E,
    0x1D, 0x43, 0xA1, 0xFF, 0x46, 0x18, 0xFA, 0xA4, 0x27, 0x79, 0x9B, 0xC5,
    0x84, 0xDA, 0x38, 0x66, 0xE5, 0xBB, 0x59, 0x07, 0xDB, 0x85, 0x67, 0x39,
    0xBA, 0xE4, 0x06, 0x58, 0x19, 0x47, 0xA5, 0xFB, 0x78, 0x26, 0xC4, 0x9A,
    0x65, 0x3B, 0xD9, 0x87, 0x04, 0x5A, 0xB8, 0xE6, 0xA7, 0xF9, 0x1B, 0x45,
    0xC6, 0x98, 0x7A, 0x24, 0xF8, 0xA6, 0x44, 0x1A, 0x99, 0xC7, 0x25, 0x7B,
    0x3A, 0x64, 0x86, 0xD8, 0x5B, 0x05, 0xE7, 0xB9, 0x8C, 0xD2, 0x30, 0x6E,
    0xED, 0xB3, 0x51, 0x0F, 0x4E, 0x10, 0xF2, 0xAC, 0x2F, 0x71, 0x93, 0xCD,
    0x11, 0x4F, 0xAD, 0xF3, 0x70, 0x2E, 0xCC, 0x92, 0xD3, 0x8D, 0x6F, 0x31,
    0xB2, 0xEC, 0x0E, 0x50, 0xAF, 0xF1, 0x13, 0x4D, 0xCE, 0x90, 0x72, 0x2C,
    0x6D, 0x33, 0xD1, 0x8F, 0x0C, 0x52, 0xB0, 0xEE, 0x32, 0x6C, 0x8E, 0xD0,
    0x53, 0x0D, 0xEF, 0xB1, 0xF0, 0xAE, 0x4C, 0x12, 0x91, 0xCF, 0x2D, 0x73,
    0xCA, 0x94, 0x76, 0x28, 0xAB, 0xF5, 0x17, 0x49, 0x08, 0x56, 0xB4, 0xEA,
    0x69, 0x37, 0xD5, 0x8B, 0x57, 0x09, 0xEB, 0xB5, 0x36, 0x68, 0x8A, 0xD4,
    0x95, 0xCB, 0x29, 0x77, 0xF4, 0xAA, 0x48, 0x16, 0xE9, 0xB7, 0x55, 0x0B,
    0x88, 0xD6, 0x34, 0x6A, 0x2B, 0x75, 0x97, 0xC9, 0x4A, 0x14, 0xF6, 0xA8,
    0x74, 0x2A, 0xC8, 0x96, 0x15, 0x4B, 0xA9, 0xF7, 0xB6, 0xE8, 0x0A, 0x54,
    0xD7, 0x89, 0x6B, 0x35,
)

#: ``wCRC_Table[256]`` of crc.c -- copied verbatim (reflected 0x1021, init 0xFFFF).
CRC16_TABLE: tuple[int, ...] = (
    0x0000, 0x1189, 0x2312, 0x329B, 0x4624, 0x57AD, 0x6536, 0x74BF,
    0x8C48, 0x9DC1, 0xAF5A, 0xBED3, 0xCA6C, 0xDBE5, 0xE97E, 0xF8F7,
    0x1081, 0x0108, 0x3393, 0x221A, 0x56A5, 0x472C, 0x75B7, 0x643E,
    0x9CC9, 0x8D40, 0xBFDB, 0xAE52, 0xDAED, 0xCB64, 0xF9FF, 0xE876,
    0x2102, 0x308B, 0x0210, 0x1399, 0x6726, 0x76AF, 0x4434, 0x55BD,
    0xAD4A, 0xBCC3, 0x8E58, 0x9FD1, 0xEB6E, 0xFAE7, 0xC87C, 0xD9F5,
    0x3183, 0x200A, 0x1291, 0x0318, 0x77A7, 0x662E, 0x54B5, 0x453C,
    0xBDCB, 0xAC42, 0x9ED9, 0x8F50, 0xFBEF, 0xEA66, 0xD8FD, 0xC974,
    0x4204, 0x538D, 0x6116, 0x709F, 0x0420, 0x15A9, 0x2732, 0x36BB,
    0xCE4C, 0xDFC5, 0xED5E, 0xFCD7, 0x8868, 0x99E1, 0xAB7A, 0xBAF3,
    0x5285, 0x430C, 0x7197, 0x601E, 0x14A1, 0x0528, 0x37B3, 0x263A,
    0xDECD, 0xCF44, 0xFDDF, 0xEC56, 0x98E9, 0x8960, 0xBBFB, 0xAA72,
    0x6306, 0x728F, 0x4014, 0x519D, 0x2522, 0x34AB, 0x0630, 0x17B9,
    0xEF4E, 0xFEC7, 0xCC5C, 0xDDD5, 0xA96A, 0xB8E3, 0x8A78, 0x9BF1,
    0x7387, 0x620E, 0x5095, 0x411C, 0x35A3, 0x242A, 0x16B1, 0x0738,
    0xFFCF, 0xEE46, 0xDCDD, 0xCD54, 0xB9EB, 0xA862, 0x9AF9, 0x8B70,
    0x8408, 0x9581, 0xA71A, 0xB693, 0xC22C, 0xD3A5, 0xE13E, 0xF0B7,
    0x0840, 0x19C9, 0x2B52, 0x3ADB, 0x4E64, 0x5FED, 0x6D76, 0x7CFF,
    0x9489, 0x8500, 0xB79B, 0xA612, 0xD2AD, 0xC324, 0xF1BF, 0xE036,
    0x18C1, 0x0948, 0x3BD3, 0x2A5A, 0x5EE5, 0x4F6C, 0x7DF7, 0x6C7E,
    0xA50A, 0xB483, 0x8618, 0x9791, 0xE32E, 0xF2A7, 0xC03C, 0xD1B5,
    0x2942, 0x38CB, 0x0A50, 0x1BD9, 0x6F66, 0x7EEF, 0x4C74, 0x5DFD,
    0xB58B, 0xA402, 0x9699, 0x8710, 0xF3AF, 0xE226, 0xD0BD, 0xC134,
    0x39C3, 0x284A, 0x1AD1, 0x0B58, 0x7FE7, 0x6E6E, 0x5CF5, 0x4D7C,
    0xC60C, 0xD785, 0xE51E, 0xF497, 0x8028, 0x91A1, 0xA33A, 0xB2B3,
    0x4A44, 0x5BCD, 0x6956, 0x78DF, 0x0C60, 0x1DE9, 0x2F72, 0x3EFB,
    0xD68D, 0xC704, 0xF59F, 0xE416, 0x90A9, 0x8120, 0xB3BB, 0xA232,
    0x5AC5, 0x4B4C, 0x79D7, 0x685E, 0x1CE1, 0x0D68, 0x3FF3, 0x2E7A,
    0xE70E, 0xF687, 0xC41C, 0xD595, 0xA12A, 0xB0A3, 0x8238, 0x93B1,
    0x6B46, 0x7ACF, 0x4854, 0x59DD, 0x2D62, 0x3CEB, 0x0E70, 0x1FF9,
    0xF78F, 0xE606, 0xD49D, 0xC514, 0xB1AB, 0xA022, 0x92B9, 0x8330,
    0x7BC7, 0x6A4E, 0x58D5, 0x495C, 0x3DE3, 0x2C6A, 0x1EF1, 0x0F78,
)


def crc8(data: bytes) -> int:
    """``Get_CRC8_Check_Sum(data, len(data), 0xFF)`` of crc.c."""
    crc = CRC8_INIT
    for byte in data:
        crc = CRC8_TABLE[(crc ^ byte) & 0xFF]
    return crc


def crc16(data: bytes) -> int:
    """``Get_CRC16_Check_Sum(data, len(data), 0xFFFF)`` of crc.c."""
    crc = CRC16_INIT
    for byte in data:
        crc = (crc >> 8) ^ CRC16_TABLE[(crc ^ byte) & 0xFF]
    return crc


def verify_crc8(frame: bytes) -> bool:
    """``Verify_CRC8_Check_Sum(frame, len(frame))``: last byte is the CRC8."""
    return len(frame) > 2 and crc8(frame[:-1]) == frame[-1]


def verify_crc16(frame: bytes) -> bool:
    """``Verify_CRC16_Check_Sum(frame, len(frame))``: last two bytes are LE CRC16."""
    if len(frame) <= 2:
        return False
    return crc16(frame[:-2]) == (frame[-2] | (frame[-1] << 8))


# =============================================================================
# Frame format
# =============================================================================

SOF = 0xA5
"""``USB_VCP_SOF``: frame start byte."""

HEADER_LEN = 7
"""SOF(1) + length(2) + seq(1) + crc8(1) + cmd_id(2)."""

TAIL_LEN = 2
"""CRC16, little endian."""

FRAME_OVERHEAD = HEADER_LEN + TAIL_LEN
"""9 bytes of framing in total, i.e. ``total = 9 + data_length``.

``usb_vcp.h`` calls this number ``USB_VCP_FRAME_HEADER_LEN``; it is the header
*plus* the CRC16 tail, not the header alone.
"""

CMD_ID_STATE = 0x0301
"""MCU -> upper computer: :class:`RobotState`, 128-byte payload."""

CMD_ID_CTRL = 0x0302
"""Upper computer -> MCU: :class:`RobotCommand`, 40-byte payload."""

STATE_PAYLOAD_LEN = 128
CTRL_PAYLOAD_LEN = 40

MAX_PAYLOAD = 256
"""Largest ``data_length`` the parser accepts (``USB_VCP_RX_BUF_SIZE``).

Anything longer is treated as a false header and resynchronised, which keeps the
receive buffer bounded even when a corrupted length field claims 65535 bytes.
"""

#: ``usb_vcp_state_t`` -- the C struct is packed, so no alignment padding.
STATE_STRUCT = struct.Struct("<IIIHH4f4f2f4f2f5f3f2f2f")
#: ``usb_vcp_cmd_t`` -- the C struct is packed, so no alignment padding.
CMD_STRUCT = struct.Struct("<IBBH4f2f2f")


def _check_layout() -> None:
    """Fail at import time if an edit stops matching the firmware structs."""
    for name, st, expected in (
        ("usb_vcp_state_t", STATE_STRUCT, STATE_PAYLOAD_LEN),
        ("usb_vcp_cmd_t", CMD_STRUCT, CTRL_PAYLOAD_LEN),
    ):
        if st.size != expected:
            raise RuntimeError(
                f"{name} layout is {st.size} bytes, but usb_vcp.h declares "
                f"{expected}: fix the struct format in src/ctrl/protocol.py"
            )


_check_layout()

# =============================================================================
# status / flags bitfields (usb_vcp.h)
# =============================================================================

STATUS_USB_READY = 1 << 0
STATUS_RX_ALIVE = 1 << 1
STATUS_ENABLED = 1 << 2
STATUS_CALIBRATED = 1 << 3
STATUS_CMD_TIMEOUT = 1 << 4
STATUS_PS2_START = 1 << 5
STATUS_ARMED = 1 << 6
"""``USB_VCP_STATUS_ARMED``: the firmware's master switch is closed, i.e. it will
power the motors and follow ``enable``.  With ``CHASSIS_ARM_FROM_HOST`` = 1
(default) that means "host enable + calibrated + fresh control frames"; with 0 it
means the PS2 pad's ○ was pressed (``STATUS_PS2_START``)."""

STATUS_LEFT_AIRBORNE = 1 << 7
"""``USB_VCP_STATUS_LEFT_AIRBORNE``: the **physical left** leg is off the ground.

The firmware raises it from ``ground_detection(&vmc_l, MotionAccel_n[2])``
(``wheelleg_rl/APP/chassis.c``, see ``wheelleg_lrq``'s ``chassis_task.c:415``
for the reference call).  Note the side naming: "left" here is the robot's
physical left leg, while the *simulation* calls that leg ``LEGS[1]`` / "R"
(``model.LEGS``), so the observation term swaps the two flags -- see
:func:`wheelleg_ctrl.build_observation`.

``status`` is an ordinary ``uint16_t`` of the 128-byte payload, so these two new
bits do **not** change the frame layout: a firmware that does not send them yet
simply leaves them at 0 ("not airborne"), which is the safe default."""

STATUS_RIGHT_AIRBORNE = 1 << 8
"""``USB_VCP_STATUS_RIGHT_AIRBORNE``: the **physical right** leg is off the ground
(firmware ``ground_detection(&vmc_r, ...)``; that leg is the simulation's
``LEGS[0]`` / "L").  See :data:`STATUS_LEFT_AIRBORNE` for the naming caveat."""

FLAG_CALIBRATE = 1 << 0
"""``USB_VCP_FLAG_CALIBRATE``: latch the current hip angles as the PPO zero pose."""


# =============================================================================
# Frame codec
# =============================================================================


@dataclass(frozen=True)
class Frame:
    """One decoded frame: ``(cmd_id, seq, payload)`` with named access.

    It is a dataclass for readability but also unpacks and indexes like the
    ``(cmd_id, seq, payload)`` tuple of the protocol description, so both
    ``cmd_id, seq, payload = frame`` and ``frame[2]`` work.
    """

    cmd_id: int
    seq: int
    payload: bytes

    def __iter__(self):
        return iter((self.cmd_id, self.seq, self.payload))

    def __getitem__(self, index):
        return (self.cmd_id, self.seq, self.payload)[index]

    def __len__(self) -> int:
        return 3


def encode_frame(cmd_id: int, seq: int, payload: bytes) -> bytes:
    """Build one wire frame around ``payload``.

    Args:
        cmd_id: ``USB_VCP_CMD_ID_*``.
        seq: 8-bit sender sequence; only the low byte is transmitted.
        payload: frame data (128 bytes for a state frame, 40 for a control one).

    Returns:
        ``9 + len(payload)`` bytes ready for ``link.write()``.
    """
    if not 0 <= len(payload) <= MAX_PAYLOAD:
        raise ValueError(f"payload length {len(payload)} outside [0, {MAX_PAYLOAD}]")
    head = (
        bytes((SOF,))
        + struct.pack("<H", len(payload))
        + bytes((seq & 0xFF,))
    )
    frame = head + bytes((crc8(head),)) + struct.pack("<H", cmd_id & 0xFFFF) + payload
    return frame + struct.pack("<H", crc16(frame))


@dataclass
class ParserStats:
    """Counters of an incremental :func:`decode_frames` session."""

    frames: int = 0
    crc8_errors: int = 0
    crc16_errors: int = 0
    bad_length: int = 0
    garbage_bytes: int = 0

    @property
    def errors(self) -> int:
        """Total number of rejected candidates."""
        return self.crc8_errors + self.crc16_errors + self.bad_length


def decode_frames(
    buf: bytes, stats: ParserStats | None = None
) -> tuple[list[Frame], bytes]:
    """Parse every complete, valid frame at the head of ``buf``.

    The parser is incremental: bytes that do not yet form a complete frame are
    returned as ``rest`` and should be prepended to the next chunk.  Garbage,
    false headers and CRC failures never raise -- the parser skips one byte and
    looks for the next ``SOF`` ("resynchronise"), which is what the firmware side
    does with ``NucRxCallback`` as well.

    Args:
        buf: accumulated receive buffer (``bytes``/``bytearray``/``memoryview``).
        stats: optional counters, updated in place (kept out of the function
            result so that the return type stays the documented 2-tuple).

    Returns:
        ``(frames, rest)`` -- the :class:`Frame` objects completed by this chunk
        (oldest first, each unpacking as ``(cmd_id, seq, payload)``) and the
        incomplete tail to keep.
    """
    if not isinstance(buf, bytes):
        buf = bytes(buf)
    out: list[Frame] = []
    view = memoryview(buf)
    total = len(buf)
    i = 0
    while True:
        # -- locate a header -------------------------------------------------
        idx = buf.find(SOF, i)
        if idx < 0:
            if stats is not None:
                stats.garbage_bytes += total - i
            return out, b""
        if idx > i and stats is not None:
            stats.garbage_bytes += idx - i
        i = idx

        if total - i < HEADER_LEN:
            return out, buf[i:]

        data_length = buf[i + 1] | (buf[i + 2] << 8)
        if data_length > MAX_PAYLOAD:
            # A false header, or a corrupted length field: skip it.
            if stats is not None:
                stats.bad_length += 1
            i += 1
            continue

        if not verify_crc8(view[i:i + 5]):
            if stats is not None:
                stats.crc8_errors += 1
            i += 1
            continue

        end = i + FRAME_OVERHEAD + data_length
        if end > total:
            # The frame is split over the next USB packets.
            return out, buf[i:]

        if not verify_crc16(view[i:end]):
            if stats is not None:
                stats.crc16_errors += 1
            i += 1
            continue

        cmd_id = buf[i + 5] | (buf[i + 6] << 8)
        out.append(
            Frame(
                cmd_id=cmd_id,
                seq=buf[i + 3],
                payload=buf[i + HEADER_LEN:end - TAIL_LEN],
            )
        )
        if stats is not None:
            stats.frames += 1
        i = end


# =============================================================================
# usb_vcp_state_t
# =============================================================================


@dataclass
class RobotState:
    """Python mirror of ``usb_vcp_state_t`` (128 bytes, ``cmd_id`` 0x0301).

    Field order, types and units are exactly those of ``usb_vcp.h``.  Array
    fields are ``numpy.float32`` so they can be fed straight into the policy
    observation; scalars are plain ``int``/``float``.

    Joint quantities use the PPO action order of
    ``src/ppo/wheelleg_ppo/tasks/actions.py``:
    ``[L_A, L_E, R_A, R_E, L_wheel, R_wheel]``; sign conventions follow the
    simulation (pitch nose-up +, roll right-tilt +, yaw rate left-turn +).

    Firmware-side contract (confirmed with ``wheelleg_rl``):

    * ``q_hip`` is already relative to the calibrated zero pose -- the firmware
      subtracts ``hip_zero[]`` before sending, so the observation must not
      subtract anything again (``q_hip == 0`` is the training's default stance).
    * ``dq_wheel`` are the simulation's own joint velocities: index 0 is
      ``wheel_joint_1`` (positive = forward rolling, VESC 0x19 / physical right
      wheel) and index 1 is ``wheel_joint_2`` (positive = **backward** rolling,
      VESC 0x1A / physical left wheel).  The firmware computes them as
      ``WHEEL_DIR[i] * erpm / VESC_SPEED_COE * WHEEL_DPS2RAD`` with
      ``WHEEL_DIR = {-1, -1}``, i.e. they are sim-frame values ready to use.
    * ``v_body[1]`` (lateral) is 0 today: there is no lateral sensor and only
      ``v_body[0]`` is filled from ``observe_task``'s Kalman filter.
    * ``acc_b`` is the raw ``ins.MotionAccel_b``; its axis order has not been
      checked on the real robot and nothing in the observation uses it.
    * ``status`` bits 7 / 8 are the per-leg "off the ground" flags of the
      firmware's ``ground_detection()`` (:data:`STATUS_LEFT_AIRBORNE` /
      :data:`STATUS_RIGHT_AIRBORNE`).  They fit in the existing 128-byte payload;
      older firmware leaves them 0.
    """

    tick_ms: int = 0
    seq: int = 0
    cmd_seq: int = 0
    status: int = 0
    error: int = 0

    q_hip: np.ndarray = field(default_factory=lambda: np.zeros(4, np.float32))
    dq_hip: np.ndarray = field(default_factory=lambda: np.zeros(4, np.float32))
    dq_wheel: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))
    tau_hip: np.ndarray = field(default_factory=lambda: np.zeros(4, np.float32))
    tau_wheel: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))

    pitch: float = 0.0
    roll: float = 0.0
    pitch_rate: float = 0.0
    roll_rate: float = 0.0
    yaw_rate: float = 0.0

    acc_b: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))
    v_body: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))

    kp_hip: float = 0.0
    kd_hip: float = 0.0

    # -- codec ---------------------------------------------------------------
    @classmethod
    def from_payload(cls, payload: bytes | memoryview) -> "RobotState":
        """Unpack a 128-byte state payload.

        Raises:
            ValueError: if ``payload`` is not exactly 128 bytes.
        """
        if len(payload) != STATE_PAYLOAD_LEN:
            raise ValueError(
                f"state payload must be {STATE_PAYLOAD_LEN} bytes, got {len(payload)}"
            )
        (tick_ms, seq, cmd_seq, status, error,
         q0, q1, q2, q3,
         dq0, dq1, dq2, dq3,
         dw0, dw1,
         th0, th1, th2, th3,
         tw0, tw1,
         pitch, roll, pitch_rate, roll_rate, yaw_rate,
         ax, ay, az,
         vb0, vb1,
         kp_hip, kd_hip) = STATE_STRUCT.unpack(bytes(payload))
        return cls(
            tick_ms=tick_ms,
            seq=seq,
            cmd_seq=cmd_seq,
            status=status,
            error=error,
            q_hip=np.array([q0, q1, q2, q3], dtype=np.float32),
            dq_hip=np.array([dq0, dq1, dq2, dq3], dtype=np.float32),
            dq_wheel=np.array([dw0, dw1], dtype=np.float32),
            tau_hip=np.array([th0, th1, th2, th3], dtype=np.float32),
            tau_wheel=np.array([tw0, tw1], dtype=np.float32),
            pitch=pitch,
            roll=roll,
            pitch_rate=pitch_rate,
            roll_rate=roll_rate,
            yaw_rate=yaw_rate,
            acc_b=np.array([ax, ay, az], dtype=np.float32),
            v_body=np.array([vb0, vb1], dtype=np.float32),
            kp_hip=kp_hip,
            kd_hip=kd_hip,
        )

    def to_payload(self) -> bytes:
        """Pack the state into 128 bytes (only used by tests / loopback)."""
        return STATE_STRUCT.pack(
            int(self.tick_ms) & 0xFFFFFFFF,
            int(self.seq) & 0xFFFFFFFF,
            int(self.cmd_seq) & 0xFFFFFFFF,
            int(self.status) & 0xFFFF,
            int(self.error) & 0xFFFF,
            *[float(v) for v in self.q_hip],
            *[float(v) for v in self.dq_hip],
            *[float(v) for v in self.dq_wheel],
            *[float(v) for v in self.tau_hip],
            *[float(v) for v in self.tau_wheel],
            float(self.pitch),
            float(self.roll),
            float(self.pitch_rate),
            float(self.roll_rate),
            float(self.yaw_rate),
            *[float(v) for v in self.acc_b],
            *[float(v) for v in self.v_body],
            float(self.kp_hip),
            float(self.kd_hip),
        )

    # -- bitfield helpers ----------------------------------------------------
    def has_status(self, bit: int) -> bool:
        """True if ``bit`` (one of ``STATUS_*``) is set in ``status``."""
        return bool(self.status & bit)

    @property
    def usb_ready(self) -> bool:
        return self.has_status(STATUS_USB_READY)

    @property
    def enabled(self) -> bool:
        return self.has_status(STATUS_ENABLED)

    @property
    def calibrated(self) -> bool:
        return self.has_status(STATUS_CALIBRATED)

    @property
    def cmd_timeout(self) -> bool:
        return self.has_status(STATUS_CMD_TIMEOUT)

    @property
    def ps2_start(self) -> bool:
        return self.has_status(STATUS_PS2_START)

    @property
    def armed(self) -> bool:
        """True when the firmware's master switch is closed (motors powered).

        With ``CHASSIS_ARM_FROM_HOST`` = 1 this follows the host's ``enable``
        (plus calibration and fresh frames); with 0 it mirrors ``ps2_start``.
        """
        return self.has_status(STATUS_ARMED)

    @property
    def airborne_left(self) -> bool:
        """True if the **physical left** leg is off the ground.

        This mirrors the wire bit (:data:`STATUS_LEFT_AIRBORNE`) one to one, like
        every other field of the C struct.  The simulation's leg labels are the
        other way round (``model.LEGS[0]`` "L" is the physical right side), so
        :func:`wheelleg_ctrl.build_observation` swaps the two flags when it fills
        the ``airborne_left`` / ``airborne_right`` observation entries.
        """
        return self.has_status(STATUS_LEFT_AIRBORNE)

    @property
    def airborne_right(self) -> bool:
        """True if the **physical right** leg is off the ground
        (:data:`STATUS_RIGHT_AIRBORNE`)."""
        return self.has_status(STATUS_RIGHT_AIRBORNE)

    @property
    def motor_errors(self) -> list[int]:
        """Per-motor error bits as ``[L_A, L_E, R_A, R_E, L_wheel, R_wheel]``."""
        return [(self.error >> i) & 0x1 for i in range(6)]


# =============================================================================
# usb_vcp_cmd_t
# =============================================================================


@dataclass
class RobotCommand:
    """Python mirror of ``usb_vcp_cmd_t`` (40 bytes, ``cmd_id`` 0x0302).

    Firmware-side contract (confirmed with ``wheelleg_rl``):

    * ``enable = 0`` means "zero torque" in ``chassis_control()`` (the hips get
      explicit ``-kd * dq`` damping only when the firmware's own 200 ms control
      frame watchdog fires).  Sending ``enable = 0`` is therefore the right way
      to make the robot go limp, and it is safe to repeat as a 100 Hz heartbeat.
    * ``flags`` bit 0 (``USB_VCP_FLAG_CALIBRATE``) is edge-detected by the
      firmware, which is why :meth:`wheelleg_ctrl.WheelLegController.calibrate`
      repeats it on consecutive frames; it is only honoured while the PS2 master
      switch is off.
    * ``kp_hip = kd_hip = 0`` makes the firmware use its own defaults (40 / 0.3 in
      ``wheelleg_rl/APP/chassis.h``); :class:`wheelleg_ctrl.WheelLegController`
      always sends the training gains (120 / 0.4) explicitly, so those firmware
      defaults are only a fallback for an older/other host.
    * The hip target goes through the firmware's own ``HIP_Q_DIR`` sign table and
      PPO index -> motor mapping ``[0x03, 0x01, 0x02, 0x04]`` (wheels
      ``[0x19, 0x1A]``), so this module always speaks the simulation frame.
    """

    seq: int = 0
    enable: int = 0
    mode: int = 0
    flags: int = 0

    q_hip: np.ndarray = field(default_factory=lambda: np.zeros(4, np.float32))
    tau_wheel: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))
    kp_hip: float = 0.0
    kd_hip: float = 0.0

    def to_payload(self) -> bytes:
        """Pack the command into the 40 bytes the firmware parses."""
        return CMD_STRUCT.pack(
            int(self.seq) & 0xFFFFFFFF,
            1 if self.enable else 0,
            int(self.mode) & 0xFF,
            int(self.flags) & 0xFFFF,
            *[float(v) for v in self.q_hip],
            *[float(v) for v in self.tau_wheel],
            float(self.kp_hip),
            float(self.kd_hip),
        )

    @classmethod
    def from_payload(cls, payload: bytes | memoryview) -> "RobotCommand":
        """Unpack a 40-byte control payload (only used by tests / loopback)."""
        if len(payload) != CTRL_PAYLOAD_LEN:
            raise ValueError(
                f"control payload must be {CTRL_PAYLOAD_LEN} bytes, got {len(payload)}"
            )
        seq, enable, mode, flags, q0, q1, q2, q3, tw0, tw1, kp_hip, kd_hip = (
            CMD_STRUCT.unpack(bytes(payload))
        )
        return cls(
            seq=seq,
            enable=enable,
            mode=mode,
            flags=flags,
            q_hip=np.array([q0, q1, q2, q3], dtype=np.float32),
            tau_wheel=np.array([tw0, tw1], dtype=np.float32),
            kp_hip=kp_hip,
            kd_hip=kd_hip,
        )

    def has_flag(self, bit: int) -> bool:
        """True if ``bit`` (one of ``FLAG_*``) is set in ``flags``."""
        return bool(self.flags & bit)
