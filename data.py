import json
import re


# Clean general text
def clean_text(text):

    # Remove encoding errors and convert to lowercase
    text = text.replace("Â", "")
    text = text.lower()

    # Standardize hyphens
    text = text.replace("–", "-")
    text = text.replace("—", "-")

    # Standardize inches
    text = re.sub(r'(\d)\s*-?\s*(?:"|”|“|\'\'|inches\b|inch\b|in\.)',
                  r"\1inch", text)

    # Standardize hertz
    text = re.sub(r"(\d)\s*-?\s*(hertz|hz)\b",
                  r"\1hz", text)

    # Remove unnecessary punctuation
    text = re.sub(r"[()\[\],;:]", " ", text)

    # Remove standalone hyphens
    text = re.sub(r"(^|\s)-(\s|$)", " ", text)

    # Remove extra spaces
    text = " ".join(text.split())

    return text


# Clean text exactly as described in MSMP+ (Hartveld et al. 2018, Table 1),
# without any of our extra rules. Only used for the extra comparison run.
def clean_text_msmp_plus(text):

    # Convert to lowercase
    text = text.lower()

    # Standardize inches: '"', 'inches', 'inch', '-inch', ' inch' -> 'inch'
    # (spaces and hyphens in front of the unit are removed)
    text = re.sub(r'(\d)[\s-]*(?:"|inches\b|inch\b)', r"\1inch", text)

    # Standardize hertz: 'hertz', 'hz', '-hz', ' hz' -> 'hz'
    text = re.sub(r"(\d)[\s-]*(?:hertz|hz)\b", r"\1hz", text)

    return text


# Clean product titles

def clean_title(title):

    title = clean_text(title)

    # Remove shop names
    shop_names = [
        "newegg.com",
        "best buy",
        "bestbuy",
        "thenerds.net",
        "amazon.com"
    ]

    for name in shop_names:
        title = title.replace(name, "")

    # Remove product condition
    title = title.replace("refurbished", "")

    # Remove slashes used as separators, but keep fractions like 1/2
    title = re.sub(r"(?<!\d)/|/(?!\d)", " ", title)

    # Remove the diagonal measurement ('64.7inch diag.', '49.5inch diagonal size',
    # '31.5inch measured diagonally', '64.5 diagonal size'):
    # it repeats the screen size, is written differently per shop and is often broken
    # (Best Buy's 49½" became '4912inch'), which caused false model-word conflicts
    title = re.sub(r"\S*\d(?:inch|')?\s*(?:measured\s+)?diag(?:onally|onal|\.)?(?:\s+size)?",
                   " ", title)

    # Remove leftover standalone hyphens and extra spaces
    title = re.sub(r"(^|\s)-(\s|$)", " ", title)
    title = " ".join(title.split())

    return title


# Clean feature keys
def clean_key(key):

    key = key.lower()
    key = key.strip()
    key = key.rstrip(":")
    key = " ".join(key.split())

    return key


# only the MSM paper's cleaning: lowercase, drop commas and slashes, fix spaces (used for the replications)
def clean_text_msm(text):
    text = re.sub(r"[,/]", " ", text.lower())
    return " ".join(text.split())


# load and flatten the dataset
# cleaning="ours"      -> MSMP+ cleaning plus our extra rules (main comparison)
# cleaning="msmp_plus" -> only the MSMP+ cleaning
# cleaning="msm"       -> only the MSM paper's cleaning
def load_products(path, cleaning="ours"):

    with open(path, encoding="utf-8") as file:
        data = json.load(file)

    products = []

    for model_id, offers in data.items():

        for offer in offers:

            # Clean the key-value pairs
            features = {}

            for key, value in offer["featuresMap"].items():

                if cleaning == "ours":
                    cleaned_key = clean_key(key)
                    cleaned_value = clean_text(value)
                elif cleaning == "msm":
                    cleaned_key = clean_text_msm(key)
                    cleaned_value = clean_text_msm(value)
                else:
                    cleaned_key = key.lower()
                    cleaned_value = clean_text_msmp_plus(value)

                features[cleaned_key] = cleaned_value

            # Clean the title
            if cleaning == "ours":
                title = clean_title(offer["title"])
            elif cleaning == "msm":
                title = clean_text_msm(offer["title"])
            else:
                title = clean_text_msmp_plus(offer["title"])

            # Create a product dictionary
            product = {
                "id": len(products),
                "shop": offer["shop"],
                "title": title,
                "raw_title": offer["title"],
                "features": features,
                "model_id": model_id
            }

            products.append(product)

    return products
