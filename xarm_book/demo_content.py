"""Books and holder name tags of the presentation demo, and the images made for them.

Two covers are public-domain first-edition covers from Wikimedia Commons and one was supplied by the user, see
demo_textures/downloaded/SOURCES.md. A cover image that is missing is replaced by a plain cover with the book's title.
Run this file to (re)write the images into demo_textures/.
"""

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

TEXTURES = Path(__file__).parent / "demo_textures"
FONTS = Path("/usr/share/fonts/truetype")
NARROW = FONTS / "liberation/LiberationSansNarrow-Regular.ttf"

# category: text on its name tag
CATEGORIES = {"humanities": "Humanities", "liberal_arts": "Liberal Arts", "science": "Science"}
# Label layouts of the test design, left to right as seen from the robot.
LAYOUTS = {
    "P1": ("humanities", "liberal_arts", "science"),
    "P2": ("liberal_arts", "humanities", "science"),
    "P3": ("humanities", "science", "liberal_arts"),
    "P4": ("science", "humanities", "liberal_arts"),
    "P5": ("liberal_arts", "science", "humanities"),
    "P6": ("science", "liberal_arts", "humanities"),
}
# One book per category: downloaded cover image, and the color of its spine.
BOOKS = {
    "humanities": dict(title="The Great Gatsby", image="gatsby.jpg", spine=(28, 62, 104)),
    "liberal_arts": dict(title="The Wonderful Wizard of Oz", image="oz.jpg", spine=(150, 178, 120)),
    "science": dict(title="The Science of Science", image="science_of_science.webp", spine=(62, 60, 124)),
}
COVER_PIXELS = (780, 1000)
TAG_PIXELS = (900, 540)


def cover_path(category):
    return TEXTURES / f"cover_{category}.png"


def tag_path(category):
    return TEXTURES / f"tag_{category}.png"


def _font(font_file, size):
    # Pillow's own font stands in where the Liberation fonts are not installed.
    return ImageFont.truetype(str(font_file), size) if Path(font_file).exists() else ImageFont.load_default(size)


def _fit(draw, text, font_file, max_width, max_size):
    """Largest font, up to max_size, at which the text is no wider than max_width."""
    size = max_size
    while size > 10:
        font = _font(font_file, size)
        if draw.textlength(text, font=font) <= max_width:
            return font
        size -= 4
    return font


def draw_cover(category):
    """The downloaded cover, stretched by a few percent to the proportions of the demo book."""
    book = BOOKS[category]
    source = TEXTURES / "downloaded" / book["image"]
    if source.exists():
        return Image.open(source).convert("RGB").resize(COVER_PIXELS, Image.LANCZOS)
    image = Image.new("RGB", COVER_PIXELS, (245, 244, 240))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, COVER_PIXELS[0], 70), fill=book["spine"])
    y = 260
    for word in book["title"].upper().split():
        font = _fit(draw, word, NARROW, COVER_PIXELS[0] * 0.8, 170)
        left, top, right, bottom = draw.textbbox((0, 0), word, font=font)
        draw.text(((COVER_PIXELS[0] - (right - left)) / 2 - left, y - top), word, font=font, fill=book["spine"])
        y += bottom - top + 30
    return image


def draw_tag(category):
    """Black narrow lettering on white paper, like the printed cards in the lab."""
    image = Image.new("RGB", TAG_PIXELS, (250, 250, 248))
    draw = ImageDraw.Draw(image)
    text = CATEGORIES[category]
    # Narrow letters stretched tall, as on the real cards.
    font = _fit(draw, text, NARROW, TAG_PIXELS[0] * 0.86, 200)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    line = Image.new("RGB", (right - left + 8, bottom - top + 8), (250, 250, 248))
    ImageDraw.Draw(line).text((4 - left, 4 - top), text, font=font, fill=(20, 20, 20))
    tall = line.resize((line.width, int(TAG_PIXELS[1] * 0.62)), Image.LANCZOS)
    image.paste(tall, ((TAG_PIXELS[0] - tall.width) // 2, (TAG_PIXELS[1] - tall.height) // 2))
    return image


def _save(image, path):
    # Written under another name, then moved into place. An open simulator reloads a texture as soon as its file
    # changes, and crashed once when it read a half-written image.
    partial = path.with_name(path.name + ".partial")
    image.save(partial, format="PNG")
    os.replace(partial, path)


def write_images(force=False):
    TEXTURES.mkdir(exist_ok=True)
    for category in CATEGORIES:
        for path, draw in ((cover_path(category), draw_cover), (tag_path(category), draw_tag)):
            if force or not path.exists():
                _save(draw(category), path)


if __name__ == "__main__":
    write_images(force=True)
    print(f"Wrote covers and name tags to {TEXTURES}")
