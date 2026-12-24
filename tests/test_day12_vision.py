import base64
import struct
import zlib
from types import SimpleNamespace

import pytest
from sdk_fake import fake_client

from day12_vision import (
    MAX_IMAGE_BYTES,
    MAX_RAW_IMAGE_BYTES,
    DashboardReading,
    describe_image,
    detect_media_type,
    extract_dashboard,
    image_block,
    make_test_png,
)

PNG = make_test_png()


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (PNG, "image/png"),
        (b"\xff\xd8\xff\xe0" + b"0" * 20, "image/jpeg"),
        (b"GIF89a" + b"0" * 20, "image/gif"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "image/webp"),
    ],
)
def test_detect_media_type_from_magic_bytes(data, expected):
    assert detect_media_type(data) == expected


@pytest.mark.parametrize("data", [b"%PDF-1.7 not an image", b"", b"BM bitmap"])
def test_unsupported_formats_are_rejected(data):
    with pytest.raises(ValueError, match="unsupported image format"):
        detect_media_type(data)


def test_image_block_shape_and_round_trip():
    block = image_block(PNG)
    assert block["type"] == "image"
    assert block["source"]["type"] == "base64"
    assert block["source"]["media_type"] == "image/png"
    assert base64.standard_b64decode(block["source"]["data"]) == PNG


def test_oversized_images_are_rejected_before_sending():
    too_big = PNG + b"\x00" * MAX_IMAGE_BYTES
    with pytest.raises(ValueError, match="resize it under 3.75 MB"):
        image_block(too_big)


def test_image_limit_is_checked_on_the_base64_size():
    # 4.5 MB raw is under 5 MB, but its base64 payload (6 MB) is not.
    with pytest.raises(ValueError, match="once base64-encoded"):
        image_block(PNG + b"\x00" * (MAX_IMAGE_BYTES * 9 // 10))
    at_limit = PNG + b"\x00" * (MAX_RAW_IMAGE_BYTES - len(PNG))
    assert len(image_block(at_limit)["source"]["data"]) <= MAX_IMAGE_BYTES


def test_make_test_png_is_a_valid_png():
    assert PNG.startswith(b"\x89PNG\r\n\x1a\n")
    length, kind = struct.unpack(">I4s", PNG[8:16])
    width, height = struct.unpack(">II", PNG[16:24])
    assert (kind, length, width, height) == (b"IHDR", 13, 120, 40)
    # every chunk's CRC must match, or decoders reject the file
    pos = 8
    while pos < len(PNG):
        (size,) = struct.unpack(">I", PNG[pos : pos + 4])
        body = PNG[pos + 4 : pos + 8 + size]
        (crc,) = struct.unpack(">I", PNG[pos + 8 + size : pos + 12 + size])
        assert zlib.crc32(body) == crc
        pos += 12 + size


def test_describe_puts_image_before_the_question():
    client = fake_client()
    client.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="Three coloured stripes.")],
        stop_reason="end_turn",
    )
    assert describe_image(client, PNG) == "Three coloured stripes."
    content = client.messages.create.call_args.kwargs["messages"][0]["content"]
    assert [part["type"] for part in content] == ["image", "text"]


def test_describe_flags_a_refused_or_cut_off_description():
    client = fake_client()
    client.messages.create.return_value = SimpleNamespace(content=[], stop_reason="refusal")
    assert "[warning: " in describe_image(client, PNG)


def test_extract_dashboard_parses_into_model():
    reading = DashboardReading(
        odometer_km=92000, fuel_level_percent=40, warning_lights=["check engine"], is_dashboard=True
    )
    client = fake_client()
    client.messages.parse.return_value = SimpleNamespace(
        parsed_output=reading, stop_reason="end_turn"
    )

    assert extract_dashboard(client, PNG) == reading
    kwargs = client.messages.parse.call_args.kwargs
    assert kwargs["output_format"] is DashboardReading
    assert kwargs["messages"][0]["content"][0]["type"] == "image"


def test_extract_dashboard_raises_when_nothing_parsed():
    client = fake_client()
    client.messages.parse.return_value = SimpleNamespace(parsed_output=None, stop_reason="refusal")
    with pytest.raises(ValueError, match="stop_reason=refusal"):
        extract_dashboard(client, PNG)


def test_dashboard_fields_are_nullable_where_unreadable():
    schema = DashboardReading.model_json_schema()["properties"]
    assert {"type": "null"} in schema["odometer_km"]["anyOf"]
    assert {"type": "null"} in schema["fuel_level_percent"]["anyOf"]


def jpeg_header(width, height, sof=0xC0):
    """Just enough JPEG: SOI, an APP0 segment, then a start-of-frame with the size."""
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + b"\x00" * 9
    sof_segment = b"\xff" + bytes([sof]) + struct.pack(">HBHH", 17, 8, height, width)
    return b"\xff\xd8" + app0 + sof_segment + b"\x00" * 16


def webp_header(kind: bytes, width: int, height: int) -> bytes:
    """Just enough of a WebP file for its size to be read, per the RIFF/VP8 specs."""
    if kind == b"VP8X":
        body = b"\x00" * 4 + (width - 1).to_bytes(3, "little") + (height - 1).to_bytes(3, "little")
    elif kind == b"VP8L":
        body = b"\x2f" + ((width - 1) | (height - 1) << 14).to_bytes(4, "little")
    else:
        body = b"\x00" * 3 + b"\x9d\x01\x2a" + struct.pack("<HH", width, height)
    return b"RIFF\x00\x00\x00\x00WEBP" + kind + struct.pack("<I", len(body)) + body


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (make_test_png(30, 7), (30, 7)),
        (b"GIF89a" + struct.pack("<HH", 64, 48) + b"\x00" * 8, (64, 48)),
        (jpeg_header(321, 123), (321, 123)),
        (jpeg_header(1600, 900, sof=0xC2), (1600, 900)),  # progressive JPEG
        (jpeg_header(640, 480, sof=0xC3), (640, 480)),  # lossless JPEG
        (b"\xff\xd8\xff" + jpeg_header(50, 60)[2:], (50, 60)),  # 0xFF fill byte before a marker
        (webp_header(b"VP8X", 9000, 20), (9000, 20)),
        (webp_header(b"VP8L", 300, 200), (300, 200)),
        (webp_header(b"VP8 ", 1024, 768), (1024, 768)),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", None),  # truncated: no size, still allowed
    ],
)
def test_image_size_reads_headers(data, expected):
    from day12_vision import image_size

    assert image_size(data) == expected


def test_images_over_8000px_are_rejected():
    with pytest.raises(ValueError, match="8001x1 px"):
        image_block(make_test_png(8001, 1))
    with pytest.raises(ValueError, match="limit is 8000 px"):
        image_block(jpeg_header(100, 9000))
    with pytest.raises(ValueError, match="9000x20 px"):
        image_block(webp_header(b"VP8X", 9000, 20))
    assert image_block(make_test_png(8000, 1))["type"] == "image"


@pytest.mark.parametrize(
    "truncated",
    [
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x01",  # PNG cut inside IHDR
        b"GIF89a\x01",  # GIF cut inside the size
        b"\xff\xd8\xff\xe0\x00",  # JPEG cut inside the first segment
        b"RIFF\x00\x00\x00\x00WEBPVP8 ",  # WebP with no frame header
    ],
)
def test_truncated_headers_give_no_size_instead_of_crashing(truncated):
    from day12_vision import image_size

    assert image_size(truncated) is None
    image_block(truncated)  # still a valid block: the API judges the pixels


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"odometer_km": 92000, "fuel_level_percent": 60}, None),
        ({"odometer_km": None, "fuel_level_percent": None}, None),
        ({"odometer_km": 92000, "fuel_level_percent": 140}, "outside 0-100"),
        ({"odometer_km": -5, "fuel_level_percent": 50}, "negative"),
        ({"odometer_km": 92000, "fuel_level_percent": None, "is_dashboard": False}, "isn't a dash"),
    ],
)
def test_check_reading_flags_impossible_dashboard_values(fields, problem):
    from day12_vision import DashboardReading, check_reading

    reading = DashboardReading(warning_lights=[], **{"is_dashboard": True, **fields})
    problems = check_reading(reading)
    assert problems == [] if problem is None else any(problem in p for p in problems)
