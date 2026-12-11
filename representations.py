# all the product representations in one place
# name -> (function that gives {id: set of tokens}, short description)

import re

from reference import msmp_plus_sets, msmp_sets, title_model_words
from represent import (load_wikipedia_brands, find_brand, find_size, find_refresh,
                       find_resolution, find_panel)

_BRANDS = None  # the wikipedia brand list, loaded once


# use the same brand list everywhere
def set_brand_list(brands):
    global _BRANDS
    _BRANDS = brands


# same generic list for every product set
def brands_for(products):
    global _BRANDS
    if _BRANDS is None:
        _BRANDS = load_wikipedia_brands()
    return _BRANDS


# 'yes' if the title has the word or a matching key says yes
def find_yes(product, key_words, title_word):
    if re.search(rf"\b{title_word}\b", product["title"]):
        return "yes"
    for key, value in product["features"].items():
        if any(w in key for w in key_words) and value.startswith("yes"):
            return "yes"
    return None


# our seven attributes in one standard form, from whatever key the shop uses (or the title)
# e.g. {'brand:lg', 'size:47', 'refresh:120hz', 'res:1080p', 'panel:led'}, missing ones are left out
def attribute_tokens(product, brands):
    values = {
        "brand": find_brand(product, brands),
        "size": find_size(product),
        "refresh": (find_refresh(product) or "") and find_refresh(product) + "hz",
        "res": find_resolution(product),
        "panel": find_panel(product),
        "3d": find_yes(product, ["3d"], "3d"),
        "smart": find_yes(product, ["smart"], "smart"),
    }
    return {f"{name}:{value}" for name, value in values.items() if value}


# model codes from the title (only for attr_code, which we dont use)
def model_code_tokens(product):
    codes = set()
    for word in title_model_words(product):
        word = word.replace("-", "")
        if (len(word) >= 5 and re.search(r"[a-z]", word) and re.search(r"\d", word)
                and not re.fullmatch(r"[\d.]+(inch|hz|p|i|k)", word)):
            codes.add("code:" + word)
    return codes


# all title model words, no filter, hyphens removed
def plain_title_model_words(product):
    return {word.replace("-", "") for word in title_model_words(product)}


def attr_mw_sets(products):
    brands = brands_for(products)
    return {p["id"]: attribute_tokens(p, brands) | plain_title_model_words(p) for p in products}


# all cleaned title words, hyphens removed
def all_title_words(product):
    return {word.replace("-", "") for word in product["title"].split()} - {""}


def attr_words_sets(products):
    brands = brands_for(products)
    return {p["id"]: attribute_tokens(p, brands) | all_title_words(p) for p in products}


def attr_sets(products):
    brands = brands_for(products)
    return {p["id"]: attribute_tokens(p, brands) for p in products}


def attr_code_sets(products):
    brands = brands_for(products)
    return {p["id"]: attribute_tokens(p, brands) | model_code_tokens(p) for p in products}


REPRESENTATIONS = {
    # Benchmarks from earlier work
    "msmp_plus": (msmp_plus_sets,
                  "MSMP+ benchmark: title and key-value model words (Hartveld et al. 2018)"),
    "msmp": (msmp_sets,
             "MSMP reference: title model words only (van Dam et al. 2016)"),

    # Proposed representation and variants
    "attr": (attr_sets,
             "Attribute tokens only: brand, size, refresh rate, resolution, panel, 3D and smart TV"),
    "attr_code": (attr_code_sets,
                  "Attribute tokens plus model codes from the title (not used: "
                  "model IDs may not receive special treatment)"),
    "attr_mw": (attr_mw_sets,
                "Proposed method: attribute tokens plus all title model words"),
    "attr_words": (attr_words_sets,
                   "Robustness check: attribute tokens plus all cleaned title words")}
