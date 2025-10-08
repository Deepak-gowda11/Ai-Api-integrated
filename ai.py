import os
from google import genai
from google.genai import types

# Prerequisite: export GEMINI_API_KEY=your_key
client = genai.Client()

MODEL = "gemini-2.5-flash"  # or "gemini-2.5-pro" for more complex labels

SYSTEM_INSTRUCTIONS = """You are a compliance assistant.
Extract animal-derived ingredients from the provided feed label image.
Return ONLY valid JSON with fields:
- animal_derived_present: true/false
- detected_animals: array of categories (e.g., bovine, porcine, poultry, fish, ovine, insect)
- matched_terms: array of exact strings found on the label indicating animal-derived ingredients
- rationale: short explanation
If no animal-derived ingredients are present, set animal_derived_present=false and leave arrays empty.
"""

def read_image_bytes(path):
    with open(path, "rb") as f:
        return f.read()

def analyze_feed_label_image(image_path: str) -> str:
    img_bytes = read_image_bytes(image_path)

    contents = [
        types.Content(role="system", parts=[types.Part(text=SYSTEM_INSTRUCTIONS)]),
        types.Content(role="user", parts=[
            types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")
        ])
    ]

    response = client.models.generate_content(
        model=MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0
        ),
    )

    return response.text  # Best candidate JSON string

if __name__ == "__main__":
    result_json = analyze_feed_label_image("feed_label.jpg")
    print(result_json)  # check the code
