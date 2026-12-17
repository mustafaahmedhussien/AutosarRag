"""
Stage 3 - structure-aware ingest.
Instead of fixed-size windows, every requirement ([SWS_...] / [ECUC_...])
becomes its own chunk, with its section heading attached. Text between
requirements (intros, notes, figures) becomes "prose" chunks for its section.
Page headers/footers are cut off, and words broken across lines are rejoined.

Usage:
    python ingest_structured.py AUTOSAR_CP_SWS_CANInterface.pdf
    python ingest_structured.py AUTOSAR_CP_SWS_CANInterface.pdf --preview 5   # print chunks, store nothing
"""
# --- Imports ---------------------------------------------------------------
import argparse   # reads command-line options (pdf path, --module, --preview)
import os         # to check whether the database folder exists
import re         # regular expressions, to find requirement IDs and fix broken words
import shutil     # to delete the old database folder
import uuid       # unique random IDs for stored chunks

import pymupdf    # PyMuPDF: reads the PDF (same library as `fitz` in ingest.py)
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# --- Settings --------------------------------------------------------------
DB_PATH = "./qdrant_data"
COLLECTION = "autosar"          # same collection as stage 1, so ask.py / evaluate.py just work
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

HEADER_BOTTOM = 95   # points from the top: everything above is the page header
FOOTER_TOP = 795     # everything below is the page footer ("48 of 255  Document ID ...")
MAX_CHARS = 1800     # longer chunks get split (bge-small reads ~512 tokens)

# Matches a requirement ID at the START of a line, e.g. "[SWS_CANIF_00837]"
# or a configuration constraint like "[SWS_CANIF_CONSTR_00001]".
# The part inside ( ) is captured, so m.group(1) gives "SWS_CANIF_00837" without brackets.
DEF_RE = re.compile(r"^\[((?:SWS|ECUC)_[A-Za-z0-9]+(?:_CONSTR)?_\d{5})\]", re.MULTILINE)


# ---------- 1. read the body text, line by line, with page numbers ----------
def read_lines(doc):
    lines = []
    for pno, page in enumerate(doc, start=1):
        # Only read the rectangle between the header and the footer of the page.
        clip = pymupdf.Rect(0, HEADER_BOTTOM, page.rect.width, FOOTER_TOP)
        for line in page.get_text(clip=clip).splitlines():
            if line.strip():                       # skip empty lines
                lines.append((pno, line.strip()))  # keep (page number, line text)
    return lines


# ---------- 2. find section headings using the PDF's own table of contents ----------
def tag_sections(doc, lines):
    """Return a list of (page, line, section) where section is e.g. '7.11.2 Buffer characteristics'."""
    # Build a lookup from the PDF's bookmarks: section number -> (title, page).
    # e.g. "7.11.2" -> ("Buffer characteristics", 48)
    toc = {}
    for _level, title, page in doc.get_toc():
        num, _, name = title.partition(" ")   # split "7.11.2 Buffer ..." at the first space
        toc[num] = (name.strip(), page)

    # Walk through the lines, remembering which section we are currently in.
    tagged, section = [], ""
    i = 0
    while i < len(lines):
        page, text = lines[i]
        num = text.split(" ")[0]   # first word of the line, maybe a section number
        # It is a heading only if that number is in the TOC and the page is about right.
        if num in toc and abs(toc[num][1] - page) <= 1:
            name = toc[num][0]
            rest = text[len(num):].strip()   # the text after the number on the same line
            # heading is either "7.13 Receive data flow" on one line, or the number and title on two lines
            if rest and name.startswith(rest[:12]):
                section = f"{num} {name}"   # new current section
                i += 1                      # skip the heading line itself
                continue
            if not rest and i + 1 < len(lines) and name.startswith(lines[i + 1][1][:12]):
                section = f"{num} {name}"
                i += 2                      # skip both heading lines
                continue
        # Normal body line: keep it, labelled with the section it belongs to.
        tagged.append((page, text, section))
        i += 1
    return tagged


def fix_breaks(text):
    """Rejoin identifiers and words that the PDF split across lines."""
    text = re.sub(r"_-\n", "_", text)                     # CAN_-\nCS_SLEEP -> CAN_CS_SLEEP
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)  # transmis-\nsion, CanI-\nfRxSduIds
    return " ".join(text.split())                          # remaining newlines -> spaces


def split_long(text, prefix, size=MAX_CHARS):
    """Split an over-long chunk, repeating the context prefix on every part."""
    if len(text) <= size:
        return [text]   # short enough: keep as one piece
    parts, start = [], 0
    while start < len(text):
        parts.append(text[start:start + size])
        start += size - 200   # 200 characters of overlap between parts
    # The first part already has the prefix (added by the caller); the others get
    # "<prefix> (cont.)" so each piece still says which requirement/section it is from.
    return [parts[0]] + [f"{prefix} (cont.) {p}" for p in parts[1:]]


# ---------- 3. cut into requirement chunks and prose chunks ----------
def build_chunks(tagged, module):
    chunks = []

    # group consecutive lines by section, then split each section at requirement definitions
    groups, current = [], None
    for page, text, section in tagged:
        if current is None or current["section"] != section:   # section changed: start a new group
            current = {"section": section, "lines": []}
            groups.append(current)
        current["lines"].append((page, text))

    for g in groups:
        section = g["section"]
        if not section or section.startswith("6 "):  # title pages/TOC, and the tracing table: skip
            continue
        # Glue the section's lines back into one string.
        text = "\n".join(t for _, t in g["lines"])
        # character offset -> page, so each chunk knows where it came from
        offsets, pos = [], 0
        for page, t in g["lines"]:
            offsets.append((pos, page))   # this line starts at character `pos` and is on `page`
            pos += len(t) + 1             # +1 for the "\n" added by the join above

        def page_at(p):
            # Page of the last line that starts at or before character position p.
            return max((pg for off, pg in offsets if off <= p), default=offsets[0][1])

        # a real definition opens a ⌈ ... ⌋ block before the next ID; IDs merely listed in tables don't
        cands = list(DEF_RE.finditer(text))   # every ID at the start of a line (candidates)
        defs = [m for j, m in enumerate(cands)
                if "⌈" in text[m.end():cands[j + 1].start() if j + 1 < len(cands) else len(text)]]
        prose_start = 0   # where the not-yet-used prose text begins
        for k, m in enumerate(defs):
            # The requirement can run at most until the next definition (or end of section).
            nxt = defs[k + 1].start() if k + 1 < len(defs) else len(text)
            body = text[m.start():nxt]
            # a requirement ends at its closing bracket; anything after it is prose (notes, intros)
            open_b, close_b = body.find("⌈"), body.find("⌋")
            end = m.start() + close_b + 1 if 0 <= open_b < close_b else nxt

            # Text between the previous requirement and this one becomes a prose chunk.
            add_prose(chunks, text[prose_start:m.start()], module, section, page_at(prose_start))
            req_id = m.group(1)
            # Header line put on top of every chunk, e.g. "CanIf | 7.13 Receive data flow | SWS_CANIF_00415".
            # It helps both search (the words are embedded) and the LLM (it sees where the text is from).
            prefix = f"{module} | {section} | {req_id}"
            for part in split_long(fix_breaks(text[m.start():end]), prefix):
                chunks.append({"kind": "requirement", "req_id": req_id, "section": section,
                               "page": page_at(m.start()), "text": f"{prefix}\n{part}"})
            prose_start = end   # prose continues right after this requirement's closing bracket

        # Whatever is left after the last requirement in the section is prose too.
        add_prose(chunks, text[prose_start:], module, section, page_at(prose_start))
    return chunks


# Clean a piece of non-requirement text and append it to `chunks` as prose chunk(s).
def add_prose(chunks, raw, module, section, page):
    text = fix_breaks(raw)
    if len(text) < 80:                        # leftover fragments, figure labels etc.
        return
    prefix = f"{module} | {section}"          # prose has no requirement ID in its header
    for part in split_long(text, prefix):
        chunks.append({"kind": "prose", "req_id": None, "section": section,
                       "page": page, "text": f"{prefix}\n{part}"})


# ---------- 4. embed and store ----------
def store(chunks, source):
    # Imported here (not at the top) so that --preview runs fast without loading the model.
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)
    # One vector per chunk; the header prefix is part of the embedded text.
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True,
                           show_progress_bar=True, batch_size=32)
    # Start from an empty database folder. delete_collection() alone has left old stage-1
    # chunks behind before (the store ended up with 1416 page chunks next to these), and
    # those crowd the top-k and get cited as "PAGE n".
    if os.path.isdir(DB_PATH):
        shutil.rmtree(DB_PATH)
    client = QdrantClient(path=DB_PATH)
    client.create_collection(COLLECTION, vectors_config=VectorParams(
        size=vectors.shape[1], distance=Distance.COSINE))
    # Store every chunk dict as the payload ({**c, ...} copies all its fields and adds "source").
    client.upsert(COLLECTION, points=[
        PointStruct(id=str(uuid.uuid4()), vector=v.tolist(), payload={**c, "source": source})
        for c, v in zip(chunks, vectors)])
    # Sanity check: the collection must hold exactly the chunks we just wrote, nothing older.
    stored = client.count(COLLECTION, exact=True).count
    client.close()
    print(f"Stored {len(chunks)} chunks in {DB_PATH}/{COLLECTION} (collection now holds {stored})")
    if stored != len(chunks):
        raise SystemExit("Collection size doesn't match the chunk count - old chunks are still in the store.")


def main():
    # Step 1: read the command-line options.
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--module", default="CanIf", help="module name put in every chunk header")
    ap.add_argument("--preview", type=int, default=0, help="print N sample chunks and stop")
    args = ap.parse_args()

    # Step 2: PDF -> body lines -> lines tagged with their section -> chunks.
    doc = pymupdf.open(args.pdf)
    chunks = build_chunks(tag_sections(doc, read_lines(doc)), args.module)
    # Step 3: print some counts so you can see if the split looks sane.
    reqs = [c for c in chunks if c["kind"] == "requirement"]
    print(f"{len(chunks)} chunks: {len(reqs)} requirement chunks "
          f"({len({c['req_id'] for c in reqs})} unique IDs), {len(chunks) - len(reqs)} prose chunks")

    # Step 4a: with --preview N, print N chunks spread evenly over the document and stop.
    if args.preview:
        step = max(1, len(chunks) // args.preview)
        for c in chunks[::step][:args.preview]:
            print(f"\n--- {c['kind']} | page {c['page']} | {len(c['text'])} chars ---\n{c['text'][:700]}")
        return
    # Step 4b: otherwise embed the chunks and store them in Qdrant.
    store(chunks, args.pdf)


if __name__ == "__main__":
    main()
