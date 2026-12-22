import json, os, numpy as np
from . import config as C, llm
import re

def load_images(path="data/images.json"):
    items = json.load(open(path))

    for it in items:
        assert os.path.exists(
            os.path.join("static/images", it["filename"])
        ), f"missing {it['filename']}"

    return items


def image_text(it):
    return f"search_document: {it['title']}. {', '.join(it['keywords'])}. {it['description']}"


def build_image_index(items):
    return llm.embed([image_text(i) for i in items])

IMAGE_CUES = {
    "img_001": r"\b(bells?)\b",

    "img_002": r"\b(rubber bands?|elastic bands?)\b",

    "img_003": r"\b(vocal cords?|voice|larynx|speech|speaking)\b",

    "img_004": r"\b(musical instruments?|guitars?|sitars?|drums?|tabla|flutes?|violins?|strings?|membranes?)\b",

    "img_005": r"\b(compressions?|rarefactions?|longitudinal waves?|tuning forks?)\b",

    "img_006": r"\b(reflection|reflected|reflects?|echo|echoes|angle of incidence)\b"
}

def pick_image(query, answer_text, items, img_vecs, grounded=True):

    if not grounded:
        return None

    # Find images explicitly relevant to the question
    eligible = [
        j for j, it in enumerate(items)
        if it["id"] in IMAGE_CUES
        and re.search(
            IMAGE_CUES[it["id"]],
            query,
            re.IGNORECASE
        )
    ]

    # No confidently matching image
    if not eligible:
        return None

    qv = llm.embed([
        "search_query: " + query,
        "search_query: " + answer_text[:500]
    ])

    s = (
        0.6 * (img_vecs @ qv[0])
        + 0.4 * (img_vecs @ qv[1])
    )

    ql = (query + " " + answer_text).lower()

    for j in eligible:
        s[j] += 0.03 * sum(
            k.lower() in ql
            for k in items[j]["keywords"]
        )

    j = max(eligible, key=lambda idx: s[idx])

    if s[j] < C.IMG_MIN_SIM:
        return None

    return {
        **items[j],
        "url": f"/static/images/{items[j]['filename']}",
        "score": round(float(s[j]), 3)
    }
