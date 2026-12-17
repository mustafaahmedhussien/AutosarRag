"""
Traceability project, step 1: extract the ground-truth SRS -> SWS links.

An AUTOSAR SWS spec records its traceability in two places:
  1. Chapter 6, "Requirements Tracing": a table with one row per upstream
     requirement (SRS_..., RS_...), its short description, and the SWS
     requirements that satisfy it ("Satisfied by").
  2. Each SWS requirement itself: a line "Upstream requirements: SRS_Can_01008, ..."
     right under the requirement's ID.
The two should agree. This script reads both, cross-checks them, and writes a
labelled test set: for each upstream requirement, the list of SWS requirements
that implement it.

Optionally it also reads the SRS document (e.g. AUTOSAR_CP_SRS_CAN.pdf from
autosar.org) to get each SRS requirement's full text (description, rationale),
which is a richer query than the one-line title in the chapter 6 table.

Usage:
    python extract_traceability.py AUTOSAR_CP_SWS_CANInterface.pdf [--srs AUTOSAR_CP_SRS_CAN.pdf] [--out traceability]
    -> writes traceability/links_<module>.csv, testset_<module>.jsonl and
       not_applicable_<module>.jsonl, and prints a report
"""
import argparse
import csv
import json
import os
import re
from collections import defaultdict

import pymupdf as fitz  # PyMuPDF

# Any AUTOSAR requirement ID, e.g. SWS_CANIF_00005, SRS_Can_01008, RS_Ids_00810, SWS_CANIF_CONSTR_00001.
REQ_ID = r"(?:SWS|SRS|RS|ECUC)_[A-Za-z0-9]+(?:_[A-Za-z]+)?_\d{5}"
BRACKETED_ID = re.compile(r"\[(" + REQ_ID + r")\]")
UPSTREAM_ID = re.compile(r"\b((?:SRS|RS)_[A-Za-z0-9]+_\d{5})\b")


# ---------------------------------------------------------------------------
# Source 1: the chapter 6 table
# ---------------------------------------------------------------------------
def find_tracing_pages(doc):
    """Pages of chapter 6: from the '6 Requirements Tracing' heading to the
    'Table 6.1' caption (the table can span several pages)."""
    pages, inside = [], False
    for i, page in enumerate(doc):
        text = page.get_text()
        if not inside and re.search(r"^\s*6\s+Requirements Tracing\s*$", text, re.M) \
                and "Satisfied by" in text:
            inside = True
        if inside:
            pages.append(i)
            if re.search(r"Table 6\.\d+:\s*Requirements Tracing", text):
                break
    return pages


def parse_tracing_table(doc):
    """Return {upstream_id: {"title": str, "sws": [ids], "page": n}} from the table.

    Uses word coordinates: the header row "Requirement | Description | Satisfied by"
    gives the x position where each column starts. A word in the first column that
    looks like [SRS_...] starts a new row; description words are joined into the
    title; bracketed IDs in the last column are the satisfying SWS requirements."""
    rows, current = {}, None
    for pno in find_tracing_pages(doc):
        words = doc[pno].get_text("words")  # (x0, y0, x1, y1, word, block, line, word_no)
        # Column boundaries from this page's header row.
        desc_x = next((w[0] for w in words if w[4] == "Description"), None)
        sat_x = next((w[0] for w in words if w[4] == "Satisfied"), None)
        header_y = next((w[1] for w in words if w[4] == "Satisfied"), None)
        if desc_x is None or sat_x is None:
            continue
        # Stop at the table caption if it is on this page.
        caption_y = next((w[1] for w in words if w[4] == "Table"
                          and any(v[4].startswith("6.") and abs(v[1] - w[1]) < 2 for v in words)), 1e9)
        body = sorted((w for w in words if header_y + 2 < w[1] < caption_y - 2),
                      key=lambda w: (round(w[1]), w[0]))
        for x0, y0, x1, y1, word, *_ in body:
            if x0 < desc_x - 2:                      # first column: the upstream ID
                m = BRACKETED_ID.fullmatch(word)
                if m:
                    current = rows.setdefault(m.group(1), {"title": [], "sws": [], "page": pno + 1})
            elif current is None:
                continue
            elif x0 < sat_x - 2:                     # second column: description
                current["title"].append(word)
            else:                                    # third column: satisfied by
                for sws in BRACKETED_ID.findall(word):
                    if sws not in current["sws"]:
                        current["sws"].append(sws)
    for r in rows.values():
        r["title"] = " ".join(r["title"])
    return rows


# ---------------------------------------------------------------------------
# Source 2: "Upstream requirements:" lines under each SWS requirement
# ---------------------------------------------------------------------------
def parse_upstream_tags(doc):
    """Return {sws_id: [upstream ids]} from the 'Upstream requirements:' lines.

    In the R24-11 layout each requirement starts with "[SWS_CANIF_xxxxx] title"
    (the title can wrap), optionally a "Status:" line, then
    "Upstream requirements: SRS_..., SRS_..." which can wrap over several lines,
    sometimes with an ID split by a hyphen ("SRS_BSW_-" / "00414")."""
    text = "\n".join(page.get_text() for page in doc)
    text = re.sub(r"_-\s*\n\s*", "_", text)              # rejoin IDs split across lines
    owners = [(m.start(), m.group(1)) for m in
              re.finditer(r"^\s*\[(SWS_[A-Za-z0-9_]+?_\d{5})\]", text, re.M)]
    tags = {}
    for m in re.finditer(r"Upstream requirements:", text):
        # The owning SWS requirement: the last requirement ID starting a line before the tag.
        before = [o for o in owners if o[0] < m.start()]
        if not before:
            continue
        owner = before[-1][1]
        # Upstream IDs: this line, plus continuation lines while they hold only IDs and commas.
        lines = text[m.end():].split("\n")
        ups = UPSTREAM_ID.findall(lines[0])
        for line in lines[1:]:
            if not re.fullmatch(r"[\s,]*(?:(?:SRS|RS)_[A-Za-z0-9]+_\d{5}[\s,]*)+", line):
                break
            ups += UPSTREAM_ID.findall(line)
        tags.setdefault(owner, [])
        for u in ups:
            if u not in tags[owner]:
                tags[owner].append(u)
    return tags


def defined_sws_ids(doc):
    """SWS IDs that are defined in the spec (have their own requirement block),
    i.e. what the retriever can actually return. A definition is a bracketed ID
    at the start of a line outside the chapter 6 table."""
    tracing = set(find_tracing_pages(doc))
    ids = set()
    for i, page in enumerate(doc):
        if i in tracing:
            continue
        for line in page.get_text().splitlines():
            m = re.match(r"\s*\[(SWS_" + REQ_ID[len("(?:SWS|SRS|RS|ECUC)_"):] + r")\]", line)
            if m:
                ids.add(m.group(1))
    return ids


# ---------------------------------------------------------------------------
# Optional: full SRS texts from the SRS document
# ---------------------------------------------------------------------------
SRS_FIELDS = ["Type", "Description", "Rationale", "Use Case", "Dependencies", "Supporting Material"]


def parse_srs_document(path):
    """Return {srs_id: {"title", "description", "rationale", ...}} from an AUTOSAR
    SRS PDF. Each requirement there is "[SRS_Can_xxxxx] title" followed by labelled
    fields (Type, Description, Rationale, Use Case, Dependencies, Supporting Material).
    Not yet tested against a real SRS PDF: check the printed counts."""
    doc = fitz.open(path)
    text = "\n".join(page.get_text() for page in doc)
    # Remove page headers/footers ("12 of 80 Document ID ...", spec title lines).
    text = re.sub(r"^\d+ of \d+.*$|^.*Document ID \d+.*$|^AUTOSAR CP R\d\d-\d\d$", "", text, flags=re.M)
    starts = [m for m in re.finditer(r"^\s*\[((?:SRS|RS)_[A-Za-z0-9]+_\d{5})\]\s*(.*)$", text, re.M)]
    field_re = re.compile(r"^\s*(" + "|".join(SRS_FIELDS) + r")\s*:?\s*", re.M)
    out = {}
    for n, m in enumerate(starts):
        srs_id = m.group(1)
        end = starts[n + 1].start() if n + 1 < len(starts) else len(text)
        block = text[m.end():end]
        fields = list(field_re.finditer(block))
        if not fields or srs_id in out:   # a cross-reference, not a definition
            continue
        rec = {"title": " ".join((m.group(2) + " " + block[:fields[0].start()]).split())}
        for f, nxt in zip(fields, fields[1:] + [None]):
            value = block[f.end(): nxt.start() if nxt else len(block)]
            value = value.split("⌋")[0]          # drop anything after the closing bracket
            rec[f.group(1).lower().replace(" ", "_")] = " ".join(value.split())
        out[srs_id] = rec
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sws_pdf")
    ap.add_argument("--srs", help="SRS PDF for full requirement texts (optional)")
    ap.add_argument("--out", default="traceability")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    doc = fitz.open(args.sws_pdf)
    module = re.search(r"SWS_([A-Za-z]+)", os.path.basename(args.sws_pdf))
    module = module.group(1) if module else "spec"

    table = parse_tracing_table(doc)
    tags = parse_upstream_tags(doc)
    defined = defined_sws_ids(doc)

    # Annex A lists upstream requirements the spec explicitly does NOT implement,
    # under a placeholder ID like SWS_CANIF_NA_00999. They are not links; keep
    # them apart as negatives (queries whose correct answer is "nothing").
    not_applicable = sorted({u for sws, ups in tags.items() if "_NA_" in sws for u in ups})
    tags = {sws: ups for sws, ups in tags.items() if "_NA_" not in sws}

    # Invert the tags: upstream -> SWS.
    tag_links = defaultdict(list)
    for sws, ups in tags.items():
        for u in ups:
            tag_links[u].append(sws)

    # Link-level comparison of the two sources.
    table_pairs = {(u, s) for u, r in table.items() for s in r["sws"]}
    tag_pairs = {(u, s) for u, ss in tag_links.items() for s in ss}
    all_pairs = table_pairs | tag_pairs

    with open(os.path.join(args.out, f"links_{module}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["upstream_id", "sws_id", "in_table", "in_upstream_tag", "sws_defined"])
        for u, s in sorted(all_pairs):
            w.writerow([u, s, int((u, s) in table_pairs), int((u, s) in tag_pairs), int(s in defined)])

    srs_texts = parse_srs_document(args.srs) if args.srs else {}

    # Test set: one record per upstream requirement. Ground truth = the table
    # (the spec's official tracing), plus any extra links from the upstream tags.
    n_written = 0
    with open(os.path.join(args.out, f"testset_{module}.jsonl"), "w", encoding="utf-8") as f:
        for u in sorted(set(table) | set(tag_links)):
            sws = sorted({s for (uu, s) in all_pairs if uu == u})
            rec = {
                "srs_id": u,
                "title": table.get(u, {}).get("title", ""),
                "text": "",
                "relevant": sws,
                "relevant_defined": [s for s in sws if s in defined],
                "source": "table+tag" if u in table and u in tag_links else ("table" if u in table else "tag"),
                "module": module,
            }
            if u in srs_texts:
                st = srs_texts[u]
                rec["title"] = rec["title"] or st.get("title", "")
                rec["text"] = st.get("description", "")
                rec["rationale"] = st.get("rationale", "")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_written += 1

    with open(os.path.join(args.out, f"not_applicable_{module}.jsonl"), "w", encoding="utf-8") as f:
        for u in not_applicable:
            rec = {"srs_id": u, "title": "", "text": "", "relevant": [], "module": module}
            if u in srs_texts:
                rec["title"] = srs_texts[u].get("title", "")
                rec["text"] = srs_texts[u].get("description", "")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Report.
    print(f"Chapter 6 table: {len(table)} upstream requirements, {len(table_pairs)} links")
    print(f"Upstream tags:   {len(tags)} SWS requirements tagged, {len(tag_links)} upstream IDs, {len(tag_pairs)} links")
    print(f"Agreement: {len(table_pairs & tag_pairs)} links in both, "
          f"{len(table_pairs - tag_pairs)} only in table, {len(tag_pairs - table_pairs)} only in tags")
    for u, s in sorted(table_pairs - tag_pairs):
        print(f"  table only: {u} -> {s}")
    for u, s in sorted(tag_pairs - table_pairs):
        print(f"  tag only:   {u} -> {s}")
    undefined = sorted({s for _, s in all_pairs if s not in defined})
    print(f"Not applicable (Annex A): {len(not_applicable)} upstream IDs -> {args.out}/not_applicable_{module}.jsonl")
    print(f"Linked SWS IDs not defined in the spec text: {len(undefined)} {undefined[:10]}")
    if args.srs:
        found = sum(1 for u in set(table) | set(tag_links) if u in srs_texts)
        print(f"SRS document: {len(srs_texts)} requirements parsed, texts found for {found} of {n_written}")
    print(f"Wrote {n_written} records to {args.out}/testset_{module}.jsonl and {len(all_pairs)} links to {args.out}/links_{module}.csv")


if __name__ == "__main__":
    main()
