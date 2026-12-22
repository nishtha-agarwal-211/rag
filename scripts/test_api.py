import httpx
import pymupdf

BASE_URL = "http://127.0.0.1:8000"

client = httpx.Client(timeout=240)


def check(name, response, expected):
    result = "PASS" if response.status_code == expected else "FAIL"

    print(
        f"{name}: {result} "
        f"(Expected {expected}, Got {response.status_code})"
    )


# Invalid PDF
r = client.post(
    BASE_URL + "/upload",
    files={"file": ("fake.pdf", b"Not a PDF", "application/pdf")}
)

check("Fake PDF upload", r, 400)


# Unknown topic
r = client.post(
    BASE_URL + "/chat",
    json={
        "topicId": "unknown123",
        "question": "What is sound?"
    }
)

check("Unknown topic ID", r, 404)


# Invalid topic ID
r = client.post(
    BASE_URL + "/chat",
    json={
        "topicId": "../../etc",
        "question": "What is sound?"
    }
)

check("Invalid topic ID", r, 400)


# Empty question
r = client.post(
    BASE_URL + "/chat",
    json={
        "topicId": "sound",
        "question": ""
    }
)

check("Empty question", r, 422)


# Whitespace question
r = client.post(
    BASE_URL + "/chat",
    json={
        "topicId": "sound",
        "question": "     "
    }
)

check("Whitespace question", r, 422)


# Too long question
r = client.post(
    BASE_URL + "/chat",
    json={
        "topicId": "sound",
        "question": "a" * 5000
    }
)

check("Long question", r, 422)


# Image-only PDF
doc = pymupdf.open()
page = doc.new_page()

page.insert_image(
    page.rect,
    filename="static/images/VocalCordsDiagram.png"
)

pdf_bytes = doc.tobytes()
doc.close()

r = client.post(
    BASE_URL + "/upload",
    files={
        "file": ("scanned.pdf", pdf_bytes, "application/pdf")
    }
)

check("Image-only PDF", r, 422)


# Test image endpoint
r = client.get(BASE_URL + "/images/sound")

check("List images", r, 200)


client.close()
