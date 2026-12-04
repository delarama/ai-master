# Day 12 — Vision: describing and extracting from images

**Script:** `day12_vision.py`

## What it shows
- An image is a content block: `{"type": "image", "source": {"type": "base64", "media_type": ..., "data": ...}}`. Put it **before** the text that asks about it.
- **Describe**: plain `messages.create` with an image + question returns free text.
- **Extract**: `messages.parse(output_format=DashboardReading)` (Day 06) works the same with an image in the message. Nullable fields let the model say "not visible" instead of guessing.
- **Check before sending**: the real format comes from the file's **magic bytes**, not its extension (a `.jpg` can be a PNG). Unsupported formats and files over 5 MB are rejected locally, before paying for a failed request.
- `make_test_png()` writes a valid PNG in pure Python (IHDR, zlib-compressed rows, CRCs), so the demo runs without a photo or an imaging library.

## Takeaways
- Supported types: JPEG, PNG, GIF, WebP. Resize large photos (around 1568 px on the long edge is plenty); bigger images cost more tokens without helping.
- Vision is good at reading and describing, and weaker at precise counting, small text and exact measurements, so validate extracted numbers like any other model output.
- Ask for nulls explicitly ("use null rather than guessing"). It's the difference between "unreadable" and a made-up odometer reading.
- Images in a message are untrusted input too: text inside a photo can carry instructions, so treat it as data (Day 11).
