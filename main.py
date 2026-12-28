#!/usr/bin/env python3
"""Night Shift at the Tiny Lighthouse -- one-image entry runner.

The picture itself (``entry.png``: a sleepy penguin keeper polishing the
lamp while two tiny boats cross the dark water) is committed next to this
script.  Running the script is the whole job:

1. Walk the PNG chunk by chunk, verifying every chunk's CRC, so a
   truncated or corrupted download fails loudly instead of being shipped.
2. Confirm the image is exactly 1024x1024 and no larger than 1 MiB, as the
   bounty requires.
3. Copy it, atomically, to ``$MAKEFUN_OUTPUT_DIR/entry.png``
   (``/output/entry.png`` when the variable is unset).

Only the standard library is used, so the runner works anywhere Python 3
does, with nothing to install.
"""

import binascii
import os
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENTRY = HERE / "entry.png"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
EXPECTED_SIZE = (1024, 1024)
MAX_BYTES = 1024 * 1024  # 1 MiB


class EntryProblem(Exception):
    """Raised when entry.png does not meet the bounty requirements."""


def walk_chunks(data: bytes) -> list[tuple[str, bytes]]:
    """Return [(chunk_type, payload), ...], checking framing and CRCs.

    A PNG is a signature followed by chunks of the form
    length(4) + type(4) + payload(length) + crc32(type + payload)(4).
    Anything that does not parse exactly to the end of the file is an
    error: trailing junk after IEND usually means a bad copy.
    """
    if not data.startswith(PNG_SIGNATURE):
        raise EntryProblem("entry.png does not start with the PNG signature")

    chunks: list[tuple[str, bytes]] = []
    offset = len(PNG_SIGNATURE)
    while offset < len(data):
        if offset + 8 > len(data):
            raise EntryProblem(f"truncated chunk header at byte {offset}")
        (length,) = struct.unpack_from(">I", data, offset)
        kind = data[offset + 4 : offset + 8]
        payload_start = offset + 8
        payload_end = payload_start + length
        if payload_end + 4 > len(data):
            raise EntryProblem(
                f"chunk {kind!r} at byte {offset} runs past end of file"
            )
        payload = data[payload_start:payload_end]
        (stored_crc,) = struct.unpack_from(">I", data, payload_end)
        actual_crc = binascii.crc32(kind + payload) & 0xFFFFFFFF
        if stored_crc != actual_crc:
            raise EntryProblem(
                f"CRC mismatch in {kind.decode('ascii', 'replace')} chunk "
                f"at byte {offset}: stored {stored_crc:#010x}, "
                f"computed {actual_crc:#010x}"
            )
        chunks.append((kind.decode("ascii"), payload))
        offset = payload_end + 4

    if not chunks or chunks[0][0] != "IHDR":
        raise EntryProblem("first PNG chunk is not IHDR")
    if chunks[-1][0] != "IEND":
        raise EntryProblem("last PNG chunk is not IEND; file may be truncated")
    return chunks


def check_dimensions(chunks: list[tuple[str, bytes]]) -> None:
    ihdr = chunks[0][1]
    if len(ihdr) != 13:
        raise EntryProblem(f"IHDR payload is {len(ihdr)} bytes, expected 13")
    width, height = struct.unpack_from(">II", ihdr)
    if (width, height) != EXPECTED_SIZE:
        raise EntryProblem(
            f"entry.png is {width}x{height}, "
            f"expected {EXPECTED_SIZE[0]}x{EXPECTED_SIZE[1]}"
        )
    # IHDR tail: compression and filter methods are defined as 0 by the
    # spec, and interlace is 0 (none) or 1 (Adam7); anything else is a
    # file no decoder is obliged to read.
    compression, filter_method, interlace = ihdr[10], ihdr[11], ihdr[12]
    if compression != 0 or filter_method != 0 or interlace not in (0, 1):
        raise EntryProblem(
            f"unsupported IHDR methods: compression={compression}, "
            f"filter={filter_method}, interlace={interlace}"
        )
    if not any(kind == "IDAT" for kind, _ in chunks):
        raise EntryProblem("entry.png has no IDAT chunk; there is no image data")


def load_entry() -> bytes:
    if not ENTRY.is_file():
        raise EntryProblem(f"missing {ENTRY}")
    data = ENTRY.read_bytes()
    if len(data) > MAX_BYTES:
        raise EntryProblem(
            f"entry.png is {len(data)} bytes, over the 1 MiB limit"
        )
    check_dimensions(walk_chunks(data))
    return data


def publish(data: bytes) -> Path:
    """Write the image to the output directory without a partial-file window."""
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "entry.png"
    staging = output_dir / ".entry.png.partial"
    staging.write_bytes(data)
    staging.chmod(0o644)
    os.replace(staging, target)  # atomic on the same filesystem
    return target


def main() -> int:
    try:
        data = load_entry()
    except EntryProblem as problem:
        print(f"error: {problem}", file=sys.stderr)
        return 1
    target = publish(data)
    print(
        f"lamp lit: wrote {target} "
        f"({len(data)} bytes, {EXPECTED_SIZE[0]}x{EXPECTED_SIZE[1]} PNG)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
