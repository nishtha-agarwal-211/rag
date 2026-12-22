import sys
import json
import numpy as np

from app import extract, chunker, llm, rag, images, config as C


pdf = sys.argv[1]

pages = extract.extract_pages(pdf)
chunks = chunker.chunk_pages(pages)

vecs = np.vstack([
    llm.embed([
        "search_document: " + c["text"]
        for c in chunks[i:i + 16]
    ])
    for i in range(0, len(chunks), 16)
])

items = images.load_images()
iv = images.build_image_index(items)

ok_gate = 0
ok_ans = 0
ok_img = 0

gold = json.load(open("tests/golden.json"))

print("MIN_SIM:", C.MIN_SIM)
print("IMG_MIN_SIM:", C.IMG_MIN_SIM)
print("Total chunks:", len(chunks))

for g in gold:

    r = rag.answer(g["q"], chunks, vecs)

    img = images.pick_image(
        g["q"],
        r["answer"],
        items,
        iv,
        r["grounded"]
    )

    iid = img["id"] if img else None

    # Check answer/refusal decision
    if g.get("expect_refusal"):
        gate_ok = not r["grounded"]
        a_ok = gate_ok

    else:
        gate_ok = r["grounded"]

        a_ok = gate_ok and all(
            word.lower() in r["answer"].lower()
            for word in g.get("expect_words", [])
        )

    # Check selected image
    i_ok = iid == g["expect_image"]

    ok_gate += gate_ok
    ok_ans += a_ok
    ok_img += i_ok

    print("\nQuestion:", g["q"])
    print("Answer:", r["answer"])
    print("Similarity:", round(r["top_score"], 3))
    print("Expected image:", g["expect_image"])
    print("Actual image:", iid)
    print("Gating:", "PASS" if gate_ok else "FAIL")
    print("Answer:", "PASS" if a_ok else "FAIL")
    print("Image:", "PASS" if i_ok else "FAIL")


total = len(gold)

print("\n========== FINAL RESULTS ==========")

print(f"Answer gating: {ok_gate}/{total}")
print(f"Answer checks: {ok_ans}/{total}")
print(f"Image accuracy: {ok_img}/{total}")

print(f"Gating accuracy: {ok_gate / total * 100:.2f}%")
print(f"Answer check rate: {ok_ans / total * 100:.2f}%")
print(f"Image accuracy: {ok_img / total * 100:.2f}%")
