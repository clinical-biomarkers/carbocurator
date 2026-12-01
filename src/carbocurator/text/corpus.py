"""Sentence indexing of an article and assembly of the <S:n>-tagged text sent to the model."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


def build_index_lookup(corpus_indexed: Dict[str, Any]) -> Dict[int, Tuple[str, Dict[str, Any]]]:
    """Map global sentence index -> (locator_key, locator_dict)."""
    return {
        loc["global_index"]: (key, loc)
        for key, loc in corpus_indexed.items()
        if isinstance(loc.get("global_index"), int)
    }


def index_by_global(corpus_indexed: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    """Map global sentence index -> locator entry."""
    return {
        entry["global_index"]: entry
        for entry in corpus_indexed.values()
        if isinstance(entry.get("global_index"), int)
    }


def find_evidence_entry(
    loc: Dict[str, Any], corpus_indexed: Dict[str, Any], by_global: Dict[int, Dict[str, Any]]
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Corpus entry an evidence locator points at, and how it was found.

    Looked up by `locator_key` first ("key"), then by `global_index` / `sentence_index` ("index",
    entry may be None); (None, None) when the locator has neither.
    """
    locator_key = loc.get("locator_key")
    if locator_key and locator_key in corpus_indexed:
        return corpus_indexed[locator_key], "key"
    global_idx = loc.get("global_index", loc.get("sentence_index"))
    if isinstance(global_idx, int):
        return by_global.get(global_idx), "index"
    return None, None


def index_corpus(doc: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Build a locator index mapping "<S:n>@SECTION" -> {
        section, subheading, paragraph_idx, sentence_idx, char_start, char_end
    }

    Notes to self:
      - `subheading` is the lowest-level title: the value of the sibling "title" that
        sits at the same level as the string paragraph found under "content".
      - Traversal preserves the original top-level key order from the input JSON.
      - Recursively descend through {title, content[list]} nodes until a string paragraph
        is reached; the current node's 'title' becomes the subheading for those strings.
      - `paragraph_idx` is the index of the string inside its immediate parent's 'content' list.
      - Global sentence IDs start at 0 and increment across the whole document.
      - char_* offsets are within a *virtual section-raw* assembled during traversal:
        each (lowest-level) subheading is emitted once as "Heading\\n", each sentence
        adds its length + one trailing space, and each paragraph ends with a newline.
    """

    # sentence splitter (conservative)

    URL_FULL_RE = re.compile(r'^(?:https?|ftp)://\S+$', re.IGNORECASE)

    ABBREV_TOKENS = {
        "e.g.", "i.e.", "vs.", "Fig.", "Figs.", "Dr.", "Mr.", "Ms.", "Mrs.", "Prof.",
        "al.", "et al.", "No.", "Eq.", "Eqs.", "Ref.", "Refs.", "Inc.", "Co.", "Jr.", "Sr.",
        "St.", "Ch.",
        "Jan.", "Feb.", "Mar.", "Apr.", "Jun.", "Jul.", "Aug.", "Sep.", "Sept.",
        "Oct.", "Nov.", "Dec.",
        "(Fig.", "(e.g.", "(i.e."
    }

    def sent_tokenize(text: str) -> List[str]:

        if URL_FULL_RE.fullmatch(text.strip()):
            return [text.strip()]

        sents: List[str] = []
        start = 0
        i = 0
        n = len(text)

        while i < n:
            ch = text[i]
            if ch in ".?!":
                # Look left to check for common abbreviations
                left_start = max(0, i - 12)
                left = text[left_start:i+1]
                last_space = left.rfind(" ")
                token = left[(last_space + 1):] if last_space != -1 else left
                token = token.strip()
                is_abbrev = token in ABBREV_TOKENS

                # Find the next non-space character
                j = i + 1
                while j < n and text[j].isspace():
                    j += 1

                # ---- Guard 1: decimal/version number like 3.14 or v2.0 ----
                prev_is_digit = (i > 0 and text[i-1].isdigit())
                next_is_digit = (j < n and text[j].isdigit())
                is_decimal = prev_is_digit and next_is_digit
                if is_decimal:
                    i += 1
                    continue

                # Determine if what follows *looks* like a sentence start
                next_is_start = (j >= n) or text[j].isupper() or text[j].isdigit() or text[j] in "([\"'"

                if not is_abbrev and next_is_start:
                    s = text[start:i+1].strip()
                    if s:
                        sents.append(s)
                    start = j
                    i = j
                    continue
            i += 1

        tail = text[start:].strip()
        if tail:
            sents.append(tail)
        return sents

    # ---------------- utilities ----------------
    def section_label(name: str) -> str:
        # Use the original top-level key, upper-cased, to serve as SECTION
        return name.strip().upper()

    # ---------------- core traversal ----------------
    locs: Dict[str, Dict[str, Any]] = {}
    s_counter = 0

    # For each SECTION we maintain its own "raw" cursor and the last emitted lowest title.
    def build_section_locators(sec_name: str, sec_value: Any):
        nonlocal s_counter
        sec = section_label(sec_name)

        section_char_pos = 0
        last_emitted_lowest_title: Optional[str] = None

        def maybe_emit_heading(heading: Optional[str]):
            nonlocal section_char_pos, last_emitted_lowest_title
            if heading is None:
                return
            if heading != last_emitted_lowest_title:
                section_char_pos += len(f"{heading}\n")
                last_emitted_lowest_title = heading

        def emit_paragraph(subheading: Optional[str], p_idx: int, para_text: str):
            """Tokenize paragraph into sentences and emit locator records."""
            nonlocal section_char_pos, s_counter
            # Ensure heading for this lowest-level block is present in raw
            maybe_emit_heading(subheading)

            sentences = sent_tokenize(str(para_text))
            for s_idx, s_text in enumerate(sentences):
                key = f"<S:{s_counter}>@{sec}"
                char_start = section_char_pos
                char_end = char_start + len(s_text)

                locs[key] = {
                    "section": sec,
                    "subheading": subheading, # lowest-level title
                    "paragraph_idx": p_idx, # index within the immediate parent's 'content' list
                    "sentence_idx": s_idx,
                    "sentence": s_text,
                    "char_start": char_start,
                    "char_end": char_end,
                    "global_index": s_counter,
                    "locator_key": key,
                }

                # advance for "virtual raw": sentence + trailing space
                section_char_pos = char_end + 1
                s_counter += 1

            # paragraph break newline
            section_char_pos += 1

        def walk(node: Any, current_lowest_title: Optional[str], *, p_index_context: Optional[int] = None):
            """
            Recursively descend through {title, content[list]} nodes until we reach string paragraphs.
            When we see a string in a 'content' list, we emit it with:
              - subheading = current node's 'title' (lowest-level title at that point)
              - paragraph_idx = index of that string within that list
            """
            # Case 1: leaf paragraph at the top level (SECTION value is a string)
            if isinstance(node, str):
                emit_paragraph(current_lowest_title, p_index_context if p_index_context is not None else 0, node)
                return

            # Case 2: dictionary node expected to have "title" and "content"
            if isinstance(node, dict):
                title_here = node.get("title")
                content = node.get("content")

                # If this dict has no 'content', treat any string fields as one paragraph
                if not isinstance(content, list):
                    # If there's a 'title' and any other stringy value, emit that
                    # Otherwise, nothing to do
                    other_strs = []
                    for k, v in node.items():
                        if k != "title" and isinstance(v, str) and v.strip():
                            other_strs.append(v)
                    if other_strs:
                        emit_paragraph(title_here or current_lowest_title, 0, "\n".join(other_strs))
                    return

                # Iterate the content list preserving order
                for idx, item in enumerate(content):
                    if isinstance(item, str):
                        # We have arrived at the lowest level: use *this* node's title
                        emit_paragraph(title_here or current_lowest_title, idx, item)
                    elif isinstance(item, dict):
                        # Recurse deeper; pass down the child's title, if present
                        child_title = item.get("title", title_here or current_lowest_title)
                        walk(item, child_title, p_index_context=idx)
                    else:
                        # Unknown payload type; coerce to string
                        emit_paragraph(title_here or current_lowest_title, idx, str(item))
                return

            # Case 3: list at top level (unusual) — treat each element
            if isinstance(node, list):
                for idx, item in enumerate(node):
                    if isinstance(item, str):
                        emit_paragraph(current_lowest_title, idx, item)
                    else:
                        walk(item, current_lowest_title, p_index_context=idx)
                return

            # Fallback: nothing to emit
            return

        # Start walking the section
        walk(sec_value, current_lowest_title=None)

    # Preserve the original top-level order
    for top_key, top_val in doc.items():
        build_section_locators(top_key, top_val)

    return locs


def count_chars_per_section(locators_map: dict) -> dict:
    data = locators_map
    keys = list(data.keys())
    processing_section = None
    output = {}

    for key in keys:
        section = data[key].get("section")
        char_end = data[key].get("char_end")
        
        # First key
        if processing_section is None:
            processing_section = section
        
        if section == processing_section:
            processing_section = section
            processing_end_char = char_end
        else:
            output[processing_section] = {"section": processing_section, "char": processing_end_char}
            processing_section = section
            processing_end_char = char_end

    # Last key
    output[processing_section] = {"section": processing_section, "char": processing_end_char}

    return output


def assemble_summarized_fulltext_for_ner(title, corpus_indexed, section_titles, summarized_sections) -> str:
    fulltext_for_ner = ""

    if title:
        fulltext_for_ner += f"<TITLE>{title}</TITLE>\n\n"
    
    # Group corpus_indexed by section
    sections_dict: Dict[str, List[Tuple[int, str]]] = {}
    for key, loc in corpus_indexed.items():
        sec = loc.get("section", "UNKNOWN")
        s_idx = loc.get("sentence_idx", 0)
        sent = loc.get("sentence", "")
        if sec not in sections_dict:
            sections_dict[sec] = []
        # Extract sentence number from key: "<S:n>@SECTION"
        match = re.match(r"<S:(\d+)>", key)
        s_num = int(match.group(1)) if match else s_idx
        sections_dict[sec].append((s_num, sent))
    
    # Sort each section's sentences by sentence number
    for sec in sections_dict:
        sections_dict[sec].sort(key=lambda x: x[0])
    
    # Build fulltext: summarized sections vs sentence-tagged sections
    for sec_title in section_titles:
        fulltext_for_ner += f"\n<SECTION:{sec_title}>\n"
        
        if sec_title in summarized_sections:
            # Use summary
            fulltext_for_ner += f"{summarized_sections[sec_title]}\n"
        else:
            # Emit sentences with IDs
            for s_num, sent in sections_dict.get(sec_title, []):
                fulltext_for_ner += f"<S:{s_num}>{sent}</S:{s_num}> "
            fulltext_for_ner += "\n"
        
        fulltext_for_ner += f"</SECTION:{sec_title}>\n"
        
    return fulltext_for_ner
