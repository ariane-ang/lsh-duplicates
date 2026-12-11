# the benchmark representation: MSMP+ model words (Hartveld et al. 2018, algorithm 1)
# a product gets a token for:
#   a title model word that is in its own title or in one of its values
#   a value model word (a value that is a number, letters stripped)

import re

# Title model words (MSMP, van Dam et al. 2016; also used by MSMP+)
TITLE_MODEL_WORD = re.compile(r"[a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*")

# Value model words (MSMP+): a decimal number, optionally followed by letters
VALUE_MODEL_WORD = re.compile(r"^\d+(\.\d+)?[a-zA-Z]+$|^\d+(\.\d+)?$")
NUMBER_PART = re.compile(r"^\d+(\.\d+)?")


# all title model words of one product
def title_model_words(product):
    return {m.group(0) for m in TITLE_MODEL_WORD.finditer(product["title"])}


# values that are a number (+ maybe letters), letters stripped: '46inch' -> '46'
def value_model_words(product):
    words = set()
    for value in product["features"].values():
        if VALUE_MODEL_WORD.match(value):
            words.add(NUMBER_PART.match(value).group(0))
    return words


# {product id: set of tokens} following MSMP+ algorithm 1
def msmp_plus_sets(products):
    # the vocabulary of title model words over all products in this set (MW_title)
    vocabulary = set()
    for p in products:
        vocabulary |= title_model_words(p)

    sets = {}
    for p in products:
        # all separate words in the title and in the values of this product
        words = set(p["title"].split())
        for value in p["features"].values():
            words |= set(value.split())

        tokens = title_model_words(p)       # rule (a): its own title model words
        tokens |= vocabulary & words        # rules (a)+(b): title model words of any product,
                                            # appearing as a whole word in its title or values
        tokens |= value_model_words(p)      # rule (c)
        sets[p["id"]] = tokens
    return sets


# MSMP: only the title model words
def msmp_sets(products):
    return {p["id"]: title_model_words(p) for p in products}
