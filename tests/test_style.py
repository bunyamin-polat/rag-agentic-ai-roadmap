"""Tests for roadmap.style: the chart style, the titles, the labels, and the heatmap."""

import matplotlib

matplotlib.use("Agg")  # no window
import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from roadmap import style


@pytest.fixture(autouse=True)
def fresh_style():
    """Every test starts with the roadmap style and leaves Matplotlib as it was."""
    with matplotlib.rc_context():
        style.use_style()
        yield
        plt.close("all")


def test_charts_are_sharp():
    assert matplotlib.rcParams["figure.dpi"] >= 100
    assert matplotlib.rcParams["savefig.dpi"] >= 200


def test_the_series_colors_are_the_default_color_cycle():
    colors = [entry["color"] for entry in matplotlib.rcParams["axes.prop_cycle"]]
    assert tuple(colors) == style.SERIES
    assert len(set(style.SERIES)) == len(style.SERIES)


def test_only_installed_fonts_are_used():
    """A missing font makes Matplotlib print a warning for every text."""
    assert matplotlib.rcParams["font.family"] == style._installed_fonts()
    assert "DejaVu Sans" in style._installed_fonts()  # comes with Matplotlib


def test_a_sign_that_the_first_font_lacks_comes_from_the_next_font(recwarn):
    """Helvetica Neue has no arrow: without a second font, the chart shows an empty box."""
    fig, ax = plt.subplots()
    ax.set_xlabel("text → photo")
    fig.canvas.draw()
    assert not [str(w.message) for w in recwarn if "missing from font" in str(w.message)]


def test_title_adds_a_subtitle_only_when_there_is_one():
    _, (one, two) = plt.subplots(1, 2)
    style.title(one, "Only a title")
    style.title(two, "A title", "and how to read the chart")
    assert one.get_title(loc="left") == "Only a title" and not one.texts
    assert [text.get_text() for text in two.texts] == ["and how to read the chart"]


def test_bar_labels_take_a_format_or_texts():
    _, (one, two) = plt.subplots(1, 2)
    one.bar(["a", "b"], [0.5, 0.25])
    style.bar_labels(one, "{:.0%}")
    two.bar(["a", "b"], [1, 2])
    style.bar_labels(two, ["one", "two"])
    assert [text.get_text() for text in one.texts] == ["50%", "25%"]
    assert [text.get_text() for text in two.texts] == ["one", "two"]


@pytest.mark.parametrize("dark_is_low", [False, True])
def test_heatmap_writes_white_numbers_on_dark_cells(dark_is_low):
    _, ax = plt.subplots()
    style.heatmap(ax, np.array([[1.0, 0.0], [0.0, 1.0]]), ["a", "b"], 0, 1, dark_is_low)
    colors = {text.get_text(): text.get_color() for text in ax.texts}
    dark, light = ("0.00", "1.00") if dark_is_low else ("1.00", "0.00")
    assert colors[dark] == "white"
    assert colors[light] == style.INK


def test_save_writes_a_sharp_file_and_its_folder(tmp_path):
    fig, ax = plt.subplots(figsize=(4, 2))
    ax.plot([1, 2])
    style.save(fig, tmp_path / "assets" / "chart.png")
    assert Image.open(tmp_path / "assets" / "chart.png").width > 4 * 180
