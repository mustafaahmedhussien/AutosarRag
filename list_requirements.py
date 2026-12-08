"""
Helper for building the test set.
Pulls every requirement ID ([SWS_...], [SRS_...], [ECUC_...]) out of a spec PDF,
with its page and the start of its text, into a CSV you can browse in Excel.
Pick ~30-50 requirements from it and write one question for each.

Usage:
    python list_requirements.py AUTOSAR_CP_SWS_CANInterface.pdf
    -> writes requirements.csv
"""
import csv   # to write the output spreadsheet
import re    # regular expressions, to find the IDs
import sys   # command-line argument

import pymupdf as fitz  # PyMuPDF

# Matches an ID in square brackets, e.g. "[SWS_CANIF_00837]"; group(1) is the ID without brackets.
ID_PATTERN = re.compile(r"\[((?:SWS|SRS|ECUC)_[A-Za-z0-9]+_\d{5})\]")


def main():
    # Step 1: check the argument and open the PDF.
    if len(sys.argv) != 2:
        sys.exit("Usage: python list_requirements.py <spec.pdf>")
    doc = fitz.open(sys.argv[1])

    # Join the pages but remember where each page starts, to map back to page numbers.
    full_text, page_starts = "", []
    for i, page in enumerate(doc):
        page_starts.append((len(full_text), i + 1))           # (character offset, page number)
        full_text += " ".join(page.get_text().split()) + " "  # page text with whitespace collapsed

    def page_of(pos):
        # Find the last page that starts at or before character position `pos`.
        page = 1
        for start, num in page_starts:
            if start > pos:
                break
            page = num
        return page

    # Step 2: find every ID; keep the first time each one appears.
    matches = list(ID_PATTERN.finditer(full_text))
    rows, seen = [], set()
    for i, m in enumerate(matches):
        req_id = m.group(1)
        if req_id in seen:          # keep only the first (defining) occurrence
            continue
        seen.add(req_id)
        # The requirement's text = everything up to the next ID, cut to 300 characters.
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        text = full_text[m.end():end].strip()[:300]
        rows.append({"id": req_id, "page": page_of(m.start()), "text": text})

    # Step 3: write the rows to requirements.csv (id, page, text).
    with open("requirements.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "page", "text"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Found {len(rows)} unique requirement IDs -> requirements.csv")


if __name__ == "__main__":
    main()
