"""Tests for image_chat.py: image preparation, chat turns, messages, and streaming."""

import io

import pytest
from fakes import FakeClient, make_image
from image_chat import (
    DEFAULT_QUESTION,
    EARLIER_IMAGE,
    MAX_SIDE,
    SYSTEM_PROMPT,
    ImageChat,
    ImageError,
    Stats,
    Turn,
    latest_image,
    prepare_image,
    to_messages,
    turns_from_chat,
)
from PIL import Image


def test_prepare_image_shrinks_a_big_photo_and_keeps_its_shape(tmp_path):
    path = make_image(tmp_path / "big.png", size=(3000, 2000))

    image = prepare_image(path)

    assert (image.width, image.height) == (MAX_SIDE, 853)
    assert image.original == (3000, 2000)
    assert image.data[:2] == b"\xff\xd8"  # JPEG
    assert Image.open(io.BytesIO(image.data)).size == (MAX_SIDE, 853)


def test_prepare_image_never_enlarges_a_small_image(tmp_path):
    image = prepare_image(make_image(tmp_path / "small.png", size=(400, 300)))
    assert (image.width, image.height) == image.original == (400, 300)


def test_prepare_image_turns_a_phone_photo_upright(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: the camera was turned by 90 degrees
    path = make_image(tmp_path / "phone.jpg", size=(300, 200), exif=exif)

    image = prepare_image(path)

    assert (image.width, image.height) == (200, 300)


def test_prepare_image_rejects_a_file_that_is_not_an_image(tmp_path):
    path = tmp_path / "notes.png"
    path.write_text("not an image")
    with pytest.raises(ImageError, match=r"notes\.png is not an image"):
        prepare_image(path)


def test_turns_from_chat_reads_gradio_parts_and_merges_user_messages():
    history = [
        {"role": "user", "content": [{"type": "file", "file": {"path": "/tmp/tray.jpg"}}]},
        {"role": "user", "content": [{"type": "text", "text": "What is on the tray?"}]},
        {"role": "assistant", "content": "A curry and an apple."},
        {"role": "user", "content": {"path": "/tmp/sign.jpg"}},
        {"role": "user", "content": "And this?"},
    ]

    turns = turns_from_chat(history)

    assert turns == [
        Turn("user", "What is on the tray?", ["/tmp/tray.jpg"]),
        Turn("assistant", "A curry and an apple."),
        Turn("user", "And this?", ["/tmp/sign.jpg"]),
    ]
    assert latest_image(turns) == "/tmp/sign.jpg"
    assert latest_image([Turn("user", "Hello")]) is None


def test_to_messages_sends_only_the_newest_image():
    turns = [
        Turn("user", "What is on the tray?", ["tray.jpg"]),
        Turn("assistant", "A curry."),
        Turn("user", "", ["sign.jpg"]),
        Turn("assistant", "TODAY: LENTIL SOUP"),
        Turn("user", "Is it vegan?"),
    ]

    messages = to_messages(turns, b"sign-jpeg")

    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert messages[1] == {"role": "user", "content": f"{EARLIER_IMAGE} What is on the tray?"}
    assert messages[3] == {"role": "user", "content": DEFAULT_QUESTION, "images": [b"sign-jpeg"]}
    assert messages[5] == {"role": "user", "content": "Is it vegan?"}
    assert sum("images" in message for message in messages) == 1


def test_ask_streams_the_answer_and_fills_in_the_stats():
    client = FakeClient(reply="A red apple on a plate.", prompt_tokens=640)
    chat = ImageChat(client=client, model="fake-vision")
    stats = Stats()

    pieces = list(chat.ask([Turn("user", "What is it?", ["a.jpg"])], b"jpeg", stats))

    assert "".join(pieces) == "A red apple on a plate."
    assert len(pieces) == 6  # word by word
    assert stats.prompt_tokens == 640 and stats.seconds >= 0
    call = client.calls[0]
    assert call["model"] == "fake-vision" and call["stream"] is True
    assert call["options"] == {"temperature": 0}
    assert call["messages"][-1]["images"] == [b"jpeg"]
