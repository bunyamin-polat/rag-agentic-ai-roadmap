"""Tests for finder.py: the catalog, ranking with filters, the prompt, the cache, and streaming."""

import io

import numpy as np
import pytest
from fakes import FakeClient, FakeEmbed, make_catalog
from finder import (
    ANY,
    PHOTO_RULE,
    StyleFinder,
    answer_messages,
    load_catalog,
    rank,
    read_photo,
    zscores,
)
from PIL import Image


@pytest.fixture
def catalog(tmp_path):
    return make_catalog(tmp_path / "catalog")


def unit(*values):
    vector = np.array(values, dtype=float)
    return vector / np.linalg.norm(vector)


def test_load_catalog_reads_every_field(catalog):
    products = load_catalog(catalog)
    assert [p.id for p in products] == ["D01", "J01", "S04", "B04"]
    assert products[0].price == 59.0 and products[0].color == "red"
    assert products[0].image == catalog / "images" / "D01.jpg"


def test_zscores_have_mean_zero_and_spread_one():
    scores = zscores(np.array([0.5, 0.6, 0.7, 0.8]))
    assert scores.mean() == pytest.approx(0) and scores.std() == pytest.approx(1)
    assert list(zscores(np.array([0.4, 0.4]))) == [0.0, 0.0]


def test_rank_with_one_query_uses_cosine_and_applies_the_filters(catalog):
    products = load_catalog(catalog)
    vectors = np.array([unit(1, 0), unit(0.9, 0.1), unit(0.5, 0.5), unit(0.95, 0.05)])
    photo = unit(1, 0)

    assert [m.product.id for m in rank(products, vectors, photo=photo)] == [
        "D01",
        "B04",
        "J01",
        "S04",
    ]
    assert [m.product.id for m in rank(products, vectors, photo=photo, k=2)] == ["D01", "B04"]
    by_category = rank(products, vectors, photo=photo, category="accessory")
    assert [m.product.id for m in by_category] == ["B04"]
    cheap = rank(products, vectors, photo=photo, max_price=60)
    assert [m.product.id for m in cheap] == ["D01", "B04"]
    assert rank(products, vectors, photo=photo, category="shoes", max_price=100) == []


def test_rank_with_a_photo_and_words_adds_z_scores(catalog):
    products = load_catalog(catalog)
    vectors = np.array([unit(1, 0), unit(0, 1), unit(0.6, 0.8), unit(0.8, 0.6)])
    photo, text = unit(1, 0), unit(0, 1)

    matches = rank(products, vectors, photo=photo, text=text)

    # The photo alone ranks D01 first, the words alone J01. Together, the two products that
    # score well on both come first.
    assert {m.product.id for m in matches[:2]} == {"S04", "B04"}
    expected = zscores(vectors @ photo) + zscores(vectors @ text)
    assert matches[0].score == pytest.approx(expected.max())


def test_rank_needs_a_query(catalog):
    with pytest.raises(ValueError, match="photo vector"):
        rank(load_catalog(catalog), np.zeros((4, 2)))


def test_answer_messages_list_the_products_and_add_the_photo_rule_only_with_a_photo(catalog):
    products = load_catalog(catalog)
    matches = rank(products, np.eye(4), text=np.array([0, 0, 0, 1.0]), k=2)

    without = answer_messages(matches, "something red", None)
    assert PHOTO_RULE not in without[0]["content"]
    assert "images" not in without[1]
    assert "The customer's wish: something red" in without[1]["content"]
    assert "- Knitted scarf (B04): red, wool, $29" in without[1]["content"]

    with_photo = answer_messages(matches, "", b"jpeg", category="accessory")
    assert with_photo[0]["content"].endswith(PHOTO_RULE)
    assert with_photo[1]["images"] == [b"jpeg"]
    assert (
        "category 'accessory' that go well with the item in the photo" in with_photo[1]["content"]
    )


def test_read_photo_shrinks_and_turns_upright(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # the camera was turned by 90 degrees
    Image.new("RGB", (3000, 2000), "red").save(tmp_path / "phone.jpg", exif=exif)

    data = read_photo(tmp_path / "phone.jpg")

    assert data[:2] == b"\xff\xd8"
    assert Image.open(tmp_path / "phone.jpg").size == (3000, 2000)
    assert Image.open(io.BytesIO(data)).size == (853, 1280)


def test_catalog_vectors_are_cached_by_model_and_catalog(catalog, tmp_path):
    embed = FakeEmbed()
    cache = tmp_path / "cache"
    first = StyleFinder(catalog, cache=cache, embed=embed, embed_model="fake-embed:1b")
    vectors = first.vectors

    second = StyleFinder(catalog, cache=cache, embed=embed, embed_model="fake-embed:1b")
    assert np.allclose(second.vectors, vectors)
    assert len(embed.calls) == 1  # the second finder read the cache file
    (name,) = [path.name for path in cache.iterdir()]
    assert name.startswith("fake-embed-1b-")

    assert StyleFinder(catalog, cache=cache, embed=embed, embed_model="other-model").vectors.size
    assert len(embed.calls) == 2  # another model, another cache file


def test_the_cache_follows_the_photos_not_the_prices(catalog, tmp_path):
    embed = FakeEmbed()
    cache = tmp_path / "cache"
    assert StyleFinder(catalog, cache=cache, embed=embed).vectors.size

    items = catalog / "items.csv"
    lines = items.read_text(encoding="utf-8").splitlines()
    first = lines[1].split(",")
    first[5] = str(float(first[5]) + 10)  # a new price: the photos stay the same
    items.write_text("\n".join([lines[0], ",".join(first), *lines[2:]]) + "\n", encoding="utf-8")
    assert StyleFinder(catalog, cache=cache, embed=embed).vectors.size
    assert len(embed.calls) == 1

    photo = next((catalog / "images").iterdir())
    Image.new("RGB", (64, 64), (12, 34, 56)).save(photo)  # a new photo under the same name
    assert StyleFinder(catalog, cache=cache, embed=embed).vectors.size
    assert len(embed.calls) == 2


def test_find_embeds_the_photo_and_the_wish_in_one_call(catalog):
    embed = FakeEmbed()
    finder = StyleFinder(catalog, embed=embed)
    assert finder.vectors.shape == (4, 8)  # embed the catalog first

    matches = finder.find(b"photo-bytes", "  a scarf  ", category=ANY, max_price=100)

    assert embed.calls[-1] == [{"image": b"photo-bytes"}, "a scarf"]
    assert all(m.product.price <= 100 for m in matches)
    with pytest.raises(ValueError, match="Add a photo"):
        finder.find(None, "  ")


def test_explain_streams_the_answer(catalog):
    client = FakeClient(reply="The Knitted scarf ($29) matches.")
    finder = StyleFinder(catalog, embed=FakeEmbed(), client=client, vision_model="fake-vision")
    matches = finder.find(None, "a scarf")

    pieces = list(finder.explain(matches, "a scarf", None))

    assert "".join(pieces) == "The Knitted scarf ($29) matches."
    call = client.calls[0]
    assert call["model"] == "fake-vision" and call["stream"] is True
    assert call["options"] == {"temperature": 0}
