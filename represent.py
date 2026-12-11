# helpers to read the attributes (brand, size, refresh rate, ...) from a product
# and the generic brand list from wikipedia

import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Option 1: title q-grams
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Option 2: normalized key features
# ---------------------------------------------------------------------------
# Every shop names the same specification differently ('brand' vs 'brand name',
# 'refresh rate' vs 'screen refresh rate'). We look at all keys that mean the
# same thing, take the value, and write it in ONE standard form.
# If a shop has no such key, we try to read the value from the title instead.

BRAND_KEYS = ["brand", "brand name"]
SIZE_KEYS = ["screen size class", "screen size", "display size",
             "screen size (measured diagonally)"]
REFRESH_KEYS = ["screen refresh rate", "refresh rate", "standard refresh rate"]
RESOLUTION_KEYS = ["vertical resolution", "maximum resolution",
                   "native resolution", "recommended resolution", "resolution"]

PANEL_TYPES = ["oled", "led", "plasma", "lcd"]  # order matters: 'oled' contains 'led'


WIKIPEDIA_BRANDS_PATH = Path(__file__).parent / "brands_wikipedia_raw.txt"


# turn a wikipedia company name into one brand word: 'LG Electronics' -> 'lg'
def brand_word(company_name):
    name = re.sub(r"\(.*?\)", " ", company_name.lower())
    name = re.split(r"[,/]", name)[0]
    return name.split()[0]


# brand list from wikipedia's 'list of television manufacturers', not from the data
def load_wikipedia_brands(path=WIKIPEDIA_BRANDS_PATH):
    with open(path, encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    return {brand_word(name) for name in names}


# value of the first key in keys that the product has, else None
def first_value(features, keys):
    for key in keys:
        if key in features:
            return features[key]
    return None


# brand = first word of the brand field that is in the list, otherwise the first title word in the list
def find_brand(product, brands):
    value = first_value(product["features"], BRAND_KEYS)
    if value:
        for word in value.split():
            if word in brands:
                return word
        return None
    for word in product["title"].split():  # fall back on the title
        if word in brands:
            return word
    return None


# screen size in whole inches
def find_size(product):
    for text in [first_value(product["features"], SIZE_KEYS), product["title"]]:
        if text:
            match = re.search(r"(\d+)(?:\.\d+)?inch", text)
            if match:
                return match.group(1)
    return None


# refresh rate in hz
def find_refresh(product):
    for text in [first_value(product["features"], REFRESH_KEYS), product["title"]]:
        if text:
            match = re.search(r"(\d+)hz", text)
            if match:
                return match.group(1)
    return None


# resolution as 720p, 1080p or 4k
def find_resolution(product):
    texts = [first_value(product["features"], RESOLUTION_KEYS), product["title"]]
    for text in texts:
        if not text:
            continue
        if re.search(r"4k|2160p|3840", text):
            return "4k"
        if re.search(r"1080[pi]|1920 x 1080", text):
            return "1080p"
        if re.search(r"720p|1366 x 768|1280 x 720", text):
            return "720p"
    return None


# panel type (oled / led / plasma / lcd) from the title or 'tv type'
def find_panel(product):
    text = product["title"] + " " + product["features"].get("tv type", "")
    for panel in PANEL_TYPES:
        if panel in text:
            return panel
    return None


# ---------------------------------------------------------------------------
# One entry point for all options
# ---------------------------------------------------------------------------
