import base64
import struct
import zlib
from types import SimpleNamespace

import pytest
from sdk_fake import fake_client

from day12_vision import (
    MAX_IMAGE_BYTES,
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
    with pytest.raises(ValueError, match="resize it under 5 MB"):
        image_block(too_big)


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
        content=[SimpleNamespace(type="text", text="Three coloured stripes.")]
    )
    assert describe_image(client, PNG) == "Three coloured stripes."
    content = client.messages.create.call_args.kwargs["messages"][0]["content"]
    assert [part["type"] for part in content] == ["image", "text"]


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
