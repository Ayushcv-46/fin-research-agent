import re

from retrieval.embedder import count_tokens, embed_chunks, split_text_by_tokens

DEFAULT_MAX_TOKENS = 220
DEFAULT_OVERLAP_TOKENS = 32
CHUNK_CONFIG_VERSION = f"tok{DEFAULT_MAX_TOKENS}_ov{DEFAULT_OVERLAP_TOKENS}_v2"

_HEADING_RE = re.compile(
    r"(?im)(?:^|\n)[ \t]*(?:part[ \t]+[ivx]+[ \t]*[-—–.:]?[ \t]*)?(item[ \t]+\d+[a-z]?)(?:[ \t]*[.:—–-][ \t]*([^\n]{0,80}))?"
)
_INLINE_HEADING_RE = re.compile(r"\b(Item\s+\d+[A-Z]?)\.", re.IGNORECASE)


def _normalize_item_label(raw_item: str) -> str:
    match = re.match(r"item\s+(\d+)([a-z]?)", raw_item.strip(), re.IGNORECASE)
    if not match:
        return raw_item.strip()
    return f"Item {match.group(1)}{match.group(2).upper()}."


def split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split SEC filing text into canonical (section_label, content) pairs."""
    if not text or not text.strip():
        return []

    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        matches = list(_INLINE_HEADING_RE.finditer(text))

    if not matches:
        return [("Item General", text.strip())]

    raw_sections: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        label = _normalize_item_label(match.group(1))
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        if content:
            raw_sections.append((label, content))

    if not raw_sections:
        return [("Item General", text.strip())]

    # Filter out Table-of-Contents stubs when a fuller section with the same label exists.
    max_len_by_label: dict[str, int] = {}
    for label, content in raw_sections:
        max_len_by_label[label] = max(max_len_by_label.get(label, 0), len(content))

    sections: list[tuple[str, str]] = []
    for label, content in raw_sections:
        if len(content) < 80 and max_len_by_label.get(label, 0) > 200:
            continue
        sections.append((label, content))

    return sections or raw_sections


def _split_into_units(section_text: str) -> list[str]:
    """Group consecutive table rows together and split prose on line/paragraph boundaries."""
    units: list[str] = []
    table_buf: list[str] = []

    for line in section_text.splitlines():
        stripped = line.strip()
        if not stripped:
            if table_buf:
                units.append("\n".join(table_buf))
                table_buf = []
            continue
        if " | " in stripped:
            table_buf.append(stripped)
        else:
            if table_buf:
                units.append("\n".join(table_buf))
                table_buf = []
            units.append(stripped)

    if table_buf:
        units.append("\n".join(table_buf))
    return units


def _split_oversized_unit(unit: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split a single oversized table or paragraph without breaking table rows mid-line."""
    def _flush_table(rows_buf: list[str]) -> list[str]:
        joined = "\n".join(rows_buf)
        if count_tokens(joined) <= max_tokens:
            return [joined]
        return split_text_by_tokens(joined, max_tokens, overlap_tokens)

    if " | " in unit and "\n" in unit:
        rows = unit.splitlines()
        pieces: list[str] = []
        current: list[str] = []
        for row in rows:
            candidate = "\n".join(current + [row])
            if current and count_tokens(candidate) > max_tokens:
                pieces.extend(_flush_table(current))
                current = [row]
            else:
                current.append(row)
        if current:
            pieces.extend(_flush_table(current))
        return pieces

    return split_text_by_tokens(unit, max_tokens, overlap_tokens)


def chunk_filing(
    text: str,
    chunk_size: int = DEFAULT_MAX_TOKENS,
    overlap: int = DEFAULT_OVERLAP_TOKENS,
) -> list[dict]:
    """Chunk SEC filing text into tokenizer-bounded, section-preserving chunks with embeddings."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not text or not text.strip():
        return []

    max_tokens = min(chunk_size, 240)
    overlap_tokens = max(0, min(overlap, max_tokens // 2))
    config_tag = f"tok{max_tokens}_ov{overlap_tokens}_v2"

    sections = split_into_sections(text)
    all_chunks: list[dict] = []
    chunk_index = 0

    for section_label, section_text in sections:
        units = _split_into_units(section_text)
        expanded_units: list[str] = []
        for unit in units:
            if count_tokens(unit) > max_tokens:
                expanded_units.extend(_split_oversized_unit(unit, max_tokens, overlap_tokens))
            else:
                expanded_units.append(unit)

        current_units: list[str] = []
        current_tok = 0
        for unit in expanded_units:
            u_tok = count_tokens(unit)
            added_tok = u_tok + (1 if current_units else 0)
            if current_units and current_tok + added_tok > max_tokens:
                chunk_text = "\n".join(current_units)
                all_chunks.append({
                    "id": f"chunk_{chunk_index}",
                    "text": chunk_text,
                    "section": section_label,
                    "chunk_index": chunk_index,
                    "token_count": count_tokens(chunk_text),
                    "contains_table": " | " in chunk_text,
                    "chunk_config": config_tag,
                })
                chunk_index += 1

                # Carry trailing units up to overlap_tokens while preserving section boundary.
                overlap_buf: list[str] = []
                overlap_tok = 0
                for prev_unit in reversed(current_units):
                    p_tok = count_tokens(prev_unit)
                    if overlap_tok + p_tok <= overlap_tokens:
                        overlap_buf.insert(0, prev_unit)
                        overlap_tok += p_tok + 1
                    else:
                        break
                current_units = overlap_buf + [unit]
                current_tok = overlap_tok + u_tok
                while len(current_units) > 1 and current_tok > max_tokens:
                    removed = current_units.pop(0)
                    current_tok -= count_tokens(removed) + 1
            else:
                current_units.append(unit)
                current_tok += added_tok

        if current_units:
            chunk_text = "\n".join(current_units)
            all_chunks.append({
                "id": f"chunk_{chunk_index}",
                "text": chunk_text,
                "section": section_label,
                "chunk_index": chunk_index,
                "token_count": count_tokens(chunk_text),
                "contains_table": " | " in chunk_text,
                "chunk_config": config_tag,
            })
            chunk_index += 1

    return embed_chunks(all_chunks)
