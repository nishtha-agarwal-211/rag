import sys
import json
import numpy as np

from app import extract, chunker, llm


pdf = sys.argv[1]
pages = extract.extract_pages(pdf)

gold = json.load(open("tests/golden.json"))

questions = [
    g for g in gold
    if not g.get("expect_refusal")
]

queries = llm.embed([
    "search_query: " + g["q"]
    for g in questions
])


for size in [80, 140, 250]:

    chunks = chunker.chunk_pages(
        pages,
        target_words=size,
        overlap_words=30
    )

    vectors = np.vstack([
        llm.embed([
            "search_document: " + c["text"]
            for c in chunks[i:i + 16]
        ])
        for i in range(0, len(chunks), 16)
    ])

    evidence_hits = 0

    print(f"\n========== CHUNK SIZE: {size} ==========")
    print("Total chunks:", len(chunks))

    for g, qv in zip(questions, queries):

        sims = vectors @ qv

        top_indices = np.argsort(-sims)[:4]

        context = " ".join(
            chunks[i]["text"]
            for i in top_indices
        ).lower()

        evidence_found = all(
            word.lower() in context
            for word in g.get("expect_words", [])
        )

        evidence_hits += evidence_found

        print("\nQuestion:", g["q"])
        print("Top score:", round(float(sims.max()), 3))
        print("Keyword evidence:", evidence_found)

        if not evidence_found:
            print("Retrieved context:", context)

    print("\nTotal chunks:", len(chunks))

    print(
        f"Keyword evidence: "
        f"{evidence_hits}/{len(questions)}"
    )
