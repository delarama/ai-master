"""Day 12 — Vision: describing and extracting from images.

Images go in a user message as an `image` content block, before the text that
asks about them. Two jobs:

1. **Describe**: free-text description of a photo.
2. **Extract**: read specific fields off an image (here, a car dashboard: the
   odometer, fuel level and warning lights) into a typed object with Day 06's
   `messages.parse`, with nulls for anything not visible.

The checks before sending matter as much as the call: detect the real format
from the file's bytes (not its extension), and reject unsupported types and
oversized files locally instead of paying for a failed request.

Usage:
    python day12_vision.py photo.jpg     # describe + extract from your photo
    python day12_vision.py               # describe a generated test image
"""

import base64
import struct
import sys
import zlib
from pathlib import Path
from typing import Literal

import anthropic
from pydantic import BaseModel, Field

from common import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    final_answer,
    friendly_api_errors,
    make_client,
    parsed_or_raise,
)

MediaType = Literal["image/jpeg", "image/png", "image/gif", "image/webp"]

MAX_IMAGE_BYTES = 5 * 1024 * 1024  # per-image API limit for base64 images
# Checked against the encoded size (4 bytes per 3), so raw files must be ~3.75 MB or less;
# that is the conservative reading and never lets an over-limit image through.
MAX_RAW_IMAGE_BYTES = MAX_IMAGE_BYTES // 4 * 3
MAX_IMAGE_SIDE = 8000  # pixels; larger images are rejected by the API

# Leading bytes ("magic numbers") identify the format regardless of file name.
_SIGNATURES: list[tuple[bytes, MediaType]] = [
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
]


def detect_media_type(data: bytes) -> MediaType:
    """The image's real media type from its bytes; ValueError if unsupported."""
    for signature, media_type in _SIGNATURES:
        if data.startswith(signature):
            return media_type
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("unsupported image format (use PNG, JPEG, GIF or WebP)")


def image_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) read from the file header, or None if it can't be read cheaply."""
    # Length checks first: a truncated upload must give None, not a struct.error.
    if data.startswith(b"\x89PNG") and data[12:16] == b"IHDR" and len(data) >= 24:
        width, height = struct.unpack(">II", data[16:24])
        return width, height
    if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
        width, height = struct.unpack("<HH", data[6:10])
        return width, height
    if data.startswith(b"\xff\xd8"):
        return _jpeg_size(data)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return _webp_size(data)
    return None


# Every start-of-frame marker (baseline, progressive, lossless, arithmetic...):
# C0-CF except C4 (Huffman tables), C8 (reserved) and CC (arithmetic conditioning).
_JPEG_SOF = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


def _jpeg_size(data: bytes) -> tuple[int, int] | None:
    """Walk JPEG segments to the start-of-frame marker, which holds the size."""
    pos = 2
    while pos + 9 < len(data):
        if data[pos] != 0xFF:
            return None
        if data[pos + 1] == 0xFF:  # fill byte before a marker
            pos += 1
            continue
        marker, length = data[pos + 1], struct.unpack(">H", data[pos + 2 : pos + 4])[0]
        if marker in _JPEG_SOF:
            height, width = struct.unpack(">HH", data[pos + 5 : pos + 9])
            return width, height
        pos += 2 + length
    return None


def _webp_size(data: bytes) -> tuple[int, int] | None:
    """Read the canvas size from the first WebP chunk (lossy, lossless or extended)."""
    chunk = data[12:16]
    if chunk == b"VP8X" and len(data) >= 30:  # extended: 24-bit (size - 1) fields
        width = int.from_bytes(data[24:27], "little") + 1
        height = int.from_bytes(data[27:30], "little") + 1
        return width, height
    if chunk == b"VP8L" and len(data) >= 25 and data[20] == 0x2F:  # lossless: 14-bit fields
        bits = int.from_bytes(data[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if chunk == b"VP8 " and len(data) >= 30 and data[23:26] == b"\x9d\x01\x2a":  # lossy
        width, height = struct.unpack("<HH", data[26:30])
        return width & 0x3FFF, height & 0x3FFF
    return None


def image_block(data: bytes) -> anthropic.types.ImageBlockParam:
    """Validate image bytes and wrap them as a base64 image content block."""
    if 4 * ((len(data) + 2) // 3) > MAX_IMAGE_BYTES:
        raise ValueError(
            f"image is {len(data) / 1_048_576:.2f} MB ({MAX_IMAGE_BYTES // 1_048_576} MB "
            f"once base64-encoded is the limit); resize it under "
            f"{MAX_RAW_IMAGE_BYTES / 1_048_576:.2f} MB (about 1568 px on the long edge is plenty)"
        )
    media_type = detect_media_type(data)
    size = image_size(data)
    if size and max(size) > MAX_IMAGE_SIDE:
        raise ValueError(
            f"image is {size[0]}x{size[1]} px; the API limit is {MAX_IMAGE_SIDE} px per side "
            "(about 1568 px on the long edge is plenty)"
        )
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": media_type,
            "data": base64.standard_b64encode(data).decode("ascii"),
        },
    }


def make_test_png(width: int = 120, height: int = 40) -> bytes:
    """A tiny PNG of red, green and blue stripes, so the demo runs without a photo."""

    def chunk(kind: bytes, payload: bytes) -> bytes:
        body = kind + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body))

    colours = [(220, 40, 40), (40, 170, 70), (40, 80, 220)]
    rows = b"".join(
        b"\x00" + b"".join(bytes(colours[x * 3 // width]) for x in range(width))
        for _ in range(height)
    )
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def describe_image(client: anthropic.Anthropic, data: bytes) -> str:
    """Free-text description of an image."""
    response = client.messages.create(
        model=DEFAULT_MODEL,
        max_tokens=DEFAULT_MAX_TOKENS,
        messages=[
            {
                "role": "user",
                "content": [
                    image_block(data),  # image first, then the question
                    {"type": "text", "text": "Describe this image in two or three sentences."},
                ],
            }
        ],
    )
    return final_answer(response)  # with a warning line if cut off or refused


class DashboardReading(BaseModel):
    """What to read off a photo of a car's instrument cluster."""

    odometer_km: int | None = Field(
        description="Odometer in km (convert miles); null if unreadable"
    )
    fuel_level_percent: int | None = Field(description="Approximate fuel level 0-100, or null")
    warning_lights: list[str] = Field(description="Names of any lit warning lights")
    is_dashboard: bool = Field(description="False if the image isn't a car dashboard at all")


def check_reading(reading: DashboardReading) -> list[str]:
    """Rules a schema can't express, as Day 06's check_listing. Empty list = looks sane.

    The model reads the photo; these catch readings no real dashboard shows,
    like 140% fuel or a negative odometer, before anyone relies on them.
    """
    problems = []
    if reading.fuel_level_percent is not None and not 0 <= reading.fuel_level_percent <= 100:
        problems.append(f"fuel level {reading.fuel_level_percent}% is outside 0-100")
    if reading.odometer_km is not None and reading.odometer_km < 0:
        problems.append("odometer can't be negative")
    if not reading.is_dashboard and (
        reading.odometer_km is not None or reading.fuel_level_percent is not None
    ):
        problems.append("readings given for an image that isn't a dashboard")
    return problems


def extract_dashboard(client: anthropic.Anthropic, data: bytes) -> DashboardReading:
    """Read structured fields from a dashboard photo (Day 06's parse, now with an image)."""
    response = client.messages.parse(
        model=DEFAULT_MODEL,
        max_tokens=DEFAULT_MAX_TOKENS,
        system="Read only what is visible. Use null rather than guessing.",
        messages=[
            {
                "role": "user",
                "content": [image_block(data), {"type": "text", "text": "Read this dashboard."}],
            }
        ],
        output_format=DashboardReading,
    )
    return parsed_or_raise(response, "reading")


if __name__ == "__main__":
    with friendly_api_errors():
        client = make_client()
        if len(sys.argv) > 1:
            image = Path(sys.argv[1]).read_bytes()
            print(describe_image(client, image))
            reading = extract_dashboard(client, image)
            print(reading.model_dump_json(indent=2))
            for problem in check_reading(reading):
                print(f"warning: {problem}")
        else:
            print("No image given; describing a generated test image.\n")
            print(describe_image(client, make_test_png()))
