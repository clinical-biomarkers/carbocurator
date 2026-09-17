# ontology.py — deterministic ontology resolution.
#
# Replaces the previous LLM tool-calling loop (which failed on long, multi-call sessions)
# with a deterministic resolver: exact/alias lookup first, then semantic (embedding) search
# with a wider top-k. A single bounded LLM adjudication call (in graph N05) decides equivalence
# for semantic-only hits — the model never issues its own tool calls.
#
# Rules honored:
#   - No fuzzy string matching on glycans or cell lines (exact + semantic only); string
#     similarity does not imply biochemical equivalence.
#   - Never force a match: an entity that has no equivalent stays unmapped (id = None).
#   - Type-aware routing: glycan->bGSL, disease->DOID, species->NCBI taxonomy,
#     tissue/fluid/circulating-cell->UBERON/CL, cell line->Cellosaurus,
#     single-gene protein->UniProt, protein complex->Complex Portal.

from __future__ import annotations

import os
import re
import json
import requests
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_chroma import Chroma
from dotenv import load_dotenv

from adapters.chroma import build_ollama_embeddings
from utils import normalize_lookup_key
from aliases import (
    DISEASE_ALIASES as _DISEASE_ALIASES_RAW,
    SPECIES_ALIASES as _SPECIES_ALIASES_RAW,
    SPECIMEN_ALIASES as _SPECIMEN_ALIASES_RAW,
    PROTEIN_ALIASES as _PROTEIN_ALIASES_RAW,
)

load_dotenv()


def _normalize_alias_keys(table: Dict[str, Any]) -> Dict[str, Any]:
    """Re-key an alias table through normalize_lookup_key.

    Both sides of an exact lookup must be folded the same way. The tables are hand-written with
    ordinary spelling ("covid-19", "alpha-1-acid glycoprotein"), while queries arrive folded
    (hyphens to spaces, Greek letters spelled out) — so without this the very entries added to
    make mapping fast would never be hit.
    """
    return {normalize_lookup_key(k): v for k, v in table.items()}


DISEASE_ALIASES = _normalize_alias_keys(_DISEASE_ALIASES_RAW)
SPECIES_ALIASES = _normalize_alias_keys(_SPECIES_ALIASES_RAW)
SPECIMEN_ALIASES = _normalize_alias_keys(_SPECIMEN_ALIASES_RAW)
PROTEIN_ALIASES = _normalize_alias_keys(_PROTEIN_ALIASES_RAW)


def _entrez():
    """Lazily import and configure Bio.Entrez (only the taxonomy path needs it)."""
    from Bio import Entrez
    Entrez.email = os.getenv("NCBI_EMAIL", "glycan.curator@example.com")
    Entrez.api_key = os.getenv("NCBI_API_KEY", None)
    return Entrez

# Wider than the old k=3; short ontology entries mean recall matters more than precision here.
SEMANTIC_TOP_K = 8

# Embedding batch size for building vectorstores (the Ollama runner EOFs on very large batches).
_EMBED_BATCH = 256

# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------

WORKSPACE_DIR = Path(__file__).parents[2] / "data" / "workspace"

_RESOURCES = {
    "bgsl": {
        "path": WORKSPACE_DIR / "bgsl_terms.txt",
        "persist": WORKSPACE_DIR / "bgsl_vectorstore",
        "collection": "bgsl_glycan_terms",
    },
    "doid": {
        "path": WORKSPACE_DIR / "disease_ontology_v2.txt",
        "persist": WORKSPACE_DIR / "doid_vectorstore",
        "collection": "disease_ontology",
    },
    "uberon": {
        "path": WORKSPACE_DIR / "uberon_terms.txt",
        "persist": WORKSPACE_DIR / "uberon_vectorstore",
        "collection": "uberon_ontology",
    },
    # Protein complexes. Replaces the EBI Complex Portal API, which was a blind "first search
    # hit" lookup and was wrong on every single assignment it made in production.
    "go_complex": {
        "path": WORKSPACE_DIR / "go_complex_terms.txt",
        "persist": WORKSPACE_DIR / "go_complex_vectorstore",
        "collection": "go_protein_complexes",
    },
}

_embeddings = None
_vectorstores: Dict[str, Chroma] = {}
_exact_dicts: Dict[str, Dict[str, str]] = {}
# id -> canonical entry line, per resource. Used to validate anything the adjudicator hands back:
# its "accepted_entry" is the MODEL'S ECHO of an entry, so a dropped character yields a
# syntactically valid but nonexistent id (observed: a bGSL UUID missing a whole group) or a name
# that disagrees with the id. Nothing leaves N05 without being looked up here first.
_id_indexes: Dict[str, Dict[str, str]] = {}


def _get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = build_ollama_embeddings()
    return _embeddings


# bGSL entries are ' | '-separated "<field>: <value>" pairs, so a field is read by name
# rather than by position (a term with no synonyms simply omits those fields).
def _bgsl_field(line: str, field: str) -> str:
    """Value of one named field in a bGSL entry line, or '' when the field is absent."""
    for part in (line or "").split(" | "):
        key, sep, value = part.partition(": ")
        if sep and key.strip() == field:
            return value.strip()
    return ""


def _split_name(line: str) -> str:
    """Surface name of an ontology entry: text before the name boundary.

    bGSL lines lead with 'term: <name>'; DOID/UBERON put the name before the id parenthesis.
    For the latter, split at the EARLIEST of ' | ' or ' (' — definitions contain later '('
    that must not be mistaken for the name boundary.
    """
    if (line or "").startswith("term: "):
        return _bgsl_field(line, "term")
    idxs = [i for i in (line.find(" | "), line.find(" (")) if i != -1]
    return (line[:min(idxs)] if idxs else line).strip()


def _build_exact_dict(kind: str, lines: List[str]) -> Dict[str, str]:
    """name/synonym (lowercased) -> full entry line. Handles bGSL, DOID, UBERON+CL.

    bGSL indexes the term and its EXACT synonyms only. Abbreviations and broad/narrow/related
    synonyms are deliberately excluded: they are not equivalent to the term, so promoting them
    to a deterministic id assignment would silently mis-assign an id. They stay in the embedded
    document, so they still help the semantic tier surface the right candidate for adjudication.
    """
    d: Dict[str, str] = {}
    for line in lines:
        if not line.strip():
            continue
        name = normalize_lookup_key(_split_name(line))
        if name:
            d.setdefault(name, line)
        # exact synonyms
        if kind in ("bgsl", "go_complex"):
            syns = _bgsl_field(line, "exact_synonyms")
        elif kind == "doid" and "exact synonyms:" in line:
            syns = line.split("exact synonyms:")[1].split("and related")[0]
        elif kind == "uberon" and "Synonyms:" in line:
            syns = line.split("Synonyms:")[1].split(".")[0]
        else:
            syns = ""
        for syn in syns.split(";"):
            s = normalize_lookup_key(syn)
            if s and s != "none":
                d.setdefault(s, line)
    return d


def _source_fingerprint(path: Path) -> str:
    """SHA-256 of the term file backing a store."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_FINGERPRINT_FILE = ".source_sha256"


def _persisted_store_is_stale(persist: Path, path: Path) -> bool:
    """True if the persisted store was built from a different version of the term file.

    Each store records the SHA-256 of its source next to the Chroma files. When the term file
    is regenerated (e.g. a new bGSL release), the recorded hash no longer matches and the
    store is dropped so the caller reindexes — otherwise the semantic tier would keep handing
    back retired entries and ids that the parsers can no longer resolve.
    """
    stamp = persist / _FINGERPRINT_FILE
    try:
        current = _source_fingerprint(path)
    except OSError:
        return False
    if not stamp.exists():
        # A store built before this check existed. Adopt it rather than paying to reindex:
        # it was built from whatever term file was in place, and the stamp it gains here makes
        # every later change detectable.
        stamp.write_text(current, encoding="utf-8")
        return False
    if stamp.read_text(encoding="utf-8").strip() == current:
        return False
    import shutil
    shutil.rmtree(persist, ignore_errors=True)
    persist.mkdir(parents=True, exist_ok=True)
    return True


def _init(kind: str) -> None:
    if kind in _vectorstores:
        return
    res = _RESOURCES[kind]
    path = res["path"]
    if not path.exists():
        raise FileNotFoundError(f"Ontology data file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    _exact_dicts[kind] = _build_exact_dict(kind, lines)
    parser = _KIND_PARSER.get(kind)
    if parser:
        index: Dict[str, str] = {}
        for ln in lines:
            ident = parser(ln).get("mapped_id")
            if ident:
                index.setdefault(ident, ln)
        _id_indexes[kind] = index

    persist = Path(res["persist"])
    persist.mkdir(parents=True, exist_ok=True)
    if any(persist.iterdir()) and not _persisted_store_is_stale(persist, path):
        _vectorstores[kind] = Chroma(
            persist_directory=str(persist),
            collection_name=res["collection"],
            embedding_function=_get_embeddings(),
        )
    else:
        # Build in batches: the Ollama embedding runner EOFs if handed all ~16k texts at once.
        store = Chroma(
            persist_directory=str(persist),
            collection_name=res["collection"],
            embedding_function=_get_embeddings(),
        )
        docs = [Document(page_content=ln) for ln in lines]
        print(f"[ontology] building {kind} vector store from {path.name} ({len(docs)} entries)...")
        try:
            for i in range(0, len(docs), _EMBED_BATCH):
                store.add_documents(docs[i:i + _EMBED_BATCH])
        except Exception:
            # Remove the partial store so the next run rebuilds cleanly (an empty/partial
            # persist dir would otherwise be loaded as if complete).
            import shutil
            del store
            shutil.rmtree(persist, ignore_errors=True)
            raise
        # Stamp the source hash only after a complete build, so an interrupted build is
        # never mistaken for an up-to-date store.
        (persist / _FINGERPRINT_FILE).write_text(_source_fingerprint(path), encoding="utf-8")
        print(f"[ontology] {kind} vector store ready ({len(docs)} entries).")
        _vectorstores[kind] = store


def _semantic(kind: str, query: str, top_k: int = SEMANTIC_TOP_K) -> List[Dict[str, Any]]:
    _init(kind)
    retriever = _vectorstores[kind].as_retriever(
        search_type="similarity", search_kwargs={"k": top_k}
    )
    docs = retriever.invoke(query)
    return [{"rank": i + 1, "entry": d.page_content} for i, d in enumerate(docs)]


def _local_lookup(kind: str, term: str, aliases: Dict[str, str], top_k: int = SEMANTIC_TOP_K) -> Dict[str, Any]:
    """Exact/alias -> semantic for a file-backed ontology (bGSL/DOID/UBERON)."""
    _init(kind)
    q = (term or "").strip()
    key = normalize_lookup_key(q)
    if key in aliases:
        return {"query": q, "match_type": "alias", "entry": aliases[key], "candidates": []}
    if key in _exact_dicts.get(kind, {}):
        return {"query": q, "match_type": "exact", "entry": _exact_dicts[kind][key], "candidates": []}
    try:
        cands = _semantic(kind, q, top_k)
    except Exception as e:  # embedding/vectorstore failure -> unmapped, not fatal
        return {"query": q, "match_type": "error", "entry": None, "candidates": [], "error": str(e)}
    return {"query": q, "match_type": "semantic" if cands else "none", "entry": None, "candidates": cands}


# ---------------------------------------------------------------------------
# Entry parsers  (entry text -> (preferred_name, id))
# ---------------------------------------------------------------------------

_KIND_PARSER: Dict[str, Any] = {}   # filled in below, once the parsers are defined

_RE_DOID = re.compile(r"\(DOID:([0-9]+)\)")
_RE_OBO = re.compile(r"\((UBERON|CL):([0-9]+)\)")
# Glycan term ids use the bGSL: prefix; the "GSD:" resource name and prefix are retired.
_RE_BGSL = re.compile(r"bgsl_id:\s*(bGSL:[0-9a-zA-Z-]+)")


def parse_bgsl_entry(entry: str) -> Dict[str, Optional[str]]:
    m = _RE_BGSL.search(entry or "")
    return {"mapped_name": _split_name(entry), "mapped_id": m.group(1) if m else None, "ontology": "bGSL"}


_RE_GO = re.compile(r"go_id:\s*(GO:[0-9]+)")


def parse_go_entry(entry: str) -> Dict[str, Optional[str]]:
    m = _RE_GO.search(entry or "")
    return {"mapped_name": _split_name(entry), "mapped_id": m.group(1) if m else None, "ontology": "GO"}


def parse_doid_entry(entry: str) -> Dict[str, Optional[str]]:
    m = _RE_DOID.search(entry or "")
    return {"mapped_name": _split_name(entry), "mapped_id": f"DOID:{m.group(1)}" if m else None, "ontology": "DOID"}


def parse_obo_entry(entry: str) -> Dict[str, Optional[str]]:
    m = _RE_OBO.search(entry or "")
    onto = m.group(1) if m else "UBERON"
    return {
        "mapped_name": _split_name(entry),
        "mapped_id": f"{m.group(1)}:{m.group(2)}" if m else None,
        "ontology": onto,
    }


# ---------------------------------------------------------------------------
# Glycan term hygiene
# ---------------------------------------------------------------------------

# Bare descriptor adjectives that must become "<adj> glycan" (galactosylation-style process
# nouns are already acceptable and are left untouched).
_BARE_GLYCAN_ADJECTIVES = {
    "sialylated", "asialylated", "desialylated", "fucosylated", "afucosylated",
    "galactosylated", "agalactosylated", "mannosylated", "glucosylated",
    "branched", "bisected", "truncated", "sulfated", "phosphorylated",
    "sialyl", "fucosyl", "high-mannose", "high mannose",
}


def normalize_glycan_term(term: Optional[str]) -> Optional[str]:
    """Deterministic guard mirroring the NER rule: a bare descriptor adjective becomes
    '<adjective> glycan' so it is a noun phrase, not a dangling adjective."""
    if not term:
        return term
    t = term.strip()
    if t.lower() in _BARE_GLYCAN_ADJECTIVES:
        return f"{t} glycan"
    return t


_CELL_LINE_HINT = re.compile(r"cell\s*line", re.IGNORECASE)
# e.g. HEK293, MCF-7, A549, SW480, HCT116, PC-3 (letters + digits, uppercase-initial)
_CELL_LINE_TOKEN = re.compile(r"^[A-Z][A-Za-z]{0,6}-?\d{1,4}[A-Za-z0-9-]*$")


def looks_like_cell_line(name: Optional[str]) -> bool:
    if not name:
        return False
    n = name.strip()
    if _CELL_LINE_HINT.search(n):
        return True
    return bool(_CELL_LINE_TOKEN.match(n)) and not n[0].isdigit()


# ---------------------------------------------------------------------------
# API-backed searches (Cellosaurus / UniProt / Complex Portal / NCBI taxonomy)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# API result verification
# ---------------------------------------------------------------------------
# Every API-backed lookup here used to take the FIRST search hit and return it unchecked. On a
# substring search that is catastrophic: UniProt's `protein_name:IgG` returns the IgG *receptor*
# (FCGRT), `protein_name:transferrin` returns the transferrin *receptor* (TFRC), and Cellosaurus
# answers the query "cell line" with a canine transmissible venereal tumour line. Roughly 65% of
# the protein ids in a production run were wrong this way.
#
# The rule now matches the rest of the module: a returned record is accepted only when the query
# IS one of the record's own names — not merely contained in one. Anything weaker is a fuzzy
# match, which this pipeline does not do. Near-misses belong in the curated alias tables, and
# genuine misses stay unmapped.

def _label_set(*groups: Any) -> set:
    """Normalized set of every label a record calls itself."""
    out = set()
    for g in groups:
        for item in (g or []):
            key = normalize_lookup_key(item)
            if key:
                out.add(key)
    return out


def _verified(query: str, labels: set) -> bool:
    return normalize_lookup_key(query) in labels


def _code_key(s: Optional[str]) -> str:
    """Punctuation-free key for alphanumeric identifiers (cell-line codes)."""
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _split_uniprot_names(cell: str) -> List[str]:
    """UniProt TSV protein_name -> ['Recommended name', 'Short name', 'Alt name', ...]."""
    names, depth, buf = [], 0, []
    for ch in cell or "":
        if ch == "(":
            if depth == 0:
                names.append("".join(buf).strip()); buf = []
            else:
                buf.append(ch)
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                names.append("".join(buf).strip()); buf = []
            else:
                buf.append(ch)
        else:
            buf.append(ch)
    if buf:
        names.append("".join(buf).strip())
    return [n for n in names if n]


def _cell_line_query_forms(q: str) -> List[str]:
    """Spellings to try for one cell-line code.

    Cellosaurus indexes each line under one canonical identifier and its `id:` search does not
    match across punctuation: only `id:A-549` retrieves CVCL_0023, never `id:A549` — even though
    "A549" is listed as a synonym on that very record. Papers use both, so try the conventional
    spellings rather than guessing one. Order matters: the query as written comes first.
    """
    forms = [q]
    bare = re.sub(r"[^A-Za-z0-9]", "", q)
    if bare and bare != q:
        forms.append(bare)                                   # "MCF-7"  -> "MCF7"
    m = re.fullmatch(r"([A-Za-z]+)[-\s]?(\d+)", q.strip())
    if m:
        forms.append(f"{m.group(1)}-{m.group(2)}")           # "A549"   -> "A-549"
    seen, out = set(), []
    for f in forms:
        if f and f.lower() not in seen:
            seen.add(f.lower()); out.append(f)
    return out[:3]


def search_cellosaurus(name: str) -> Dict[str, Any]:
    q = (name or "").strip()
    for form in _cell_line_query_forms(q):
        hit = _cellosaurus_once(q, form)
        if hit.get("mapped_id") or hit.get("match_type") == "error":
            return hit
    return {"query": q, "match_type": "none", "mapped_name": None, "mapped_id": None,
            "ontology": "Cellosaurus"}


def _cellosaurus_once(q: str, form: str) -> Dict[str, Any]:
    try:
        url = (
            f"https://api.cellosaurus.org/search/cell-line?q=id%3A{form}"
            # rows=5 was too narrow: a search for "A549" returns derivative lines
            # ("A549 Cas9", "DHODH-/- A549") ahead of the parent, so verification rejected
            # every row and the real cell line was never reached.
            "&start=0&rows=100&format=json&fld=id&fld=sy&fld=ac"
        )
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        cell_lines = r.json().get("Cellosaurus", {}).get("cell-line-list", [])
        for cl in cell_lines:
            acc = next((a.get("value") for a in cl.get("accession-list", []) if a.get("type") == "primary"), None)
            ident = next((n.get("value") for n in cl.get("name-list", []) if n.get("type") == "identifier"), None)
            # Cell-line identifiers hyphenate inconsistently across sources — Cellosaurus calls
            # A549 "A-549" and MCF-7 "MCF-7" while papers write "A549"/"MCF7". Compare on a
            # code key with all punctuation stripped; this is orthography, not similarity, and
            # it is scoped to cell lines rather than applied to the ontologies generally.
            labels = {_code_key(n.get("value")) for n in cl.get("name-list", [])} - {""}
            if acc and _code_key(q) in labels:
                return {"query": q, "match_type": "api", "mapped_name": ident or q,
                        "mapped_id": acc, "ontology": "Cellosaurus"}
        return {"query": q, "match_type": "none", "mapped_name": None, "mapped_id": None, "ontology": "Cellosaurus"}
    except Exception as e:
        return {"query": q, "match_type": "error", "mapped_name": None, "mapped_id": None,
                "ontology": "Cellosaurus", "error": str(e)}


def search_uniprot(name: str, species_name: Optional[str] = None) -> Dict[str, Any]:
    q = (name or "").strip()
    # reviewed:true keeps unreviewed TrEMBL antibody-repertoire entries (A0A4P8J...) from winning
    # a search for "IgG1"; those accounted for ~8% of the wrong ids in the earlier run.
    query = f"protein_name:{q} AND reviewed:true"
    if species_name:
        query += f" AND organism_name:{species_name}"
    try:
        r = requests.get(
            "https://rest.uniprot.org/uniprotkb/search",
            params={"query": query, "fields": "accession,protein_name,gene_names",
                    "format": "tsv", "size": "10"},
            timeout=10,
        )
        r.raise_for_status()
        rows = r.text.splitlines()
        for row in rows[1:]:
            acc, pname, genes = (row.split("\t") + ["", "", ""])[:3]
            labels = _label_set(_split_uniprot_names(pname), genes.split())
            if acc and _verified(q, labels):
                return {"query": q, "match_type": "api",
                        "mapped_name": _split_uniprot_names(pname)[0] if pname else q,
                        "mapped_id": acc, "ontology": "UniProt"}
        return {"query": q, "match_type": "none", "mapped_name": None, "mapped_id": None, "ontology": "UniProt"}
    except Exception as e:
        return {"query": q, "match_type": "error", "mapped_name": None, "mapped_id": None,
                "ontology": "UniProt", "error": str(e)}


def search_complex(name: str, species_name: Optional[str] = None) -> Dict[str, Any]:
    """Retired: the EBI Complex Portal lookup this replaced took `elements[0]` unchecked and was
    wrong on every assignment it made ("free prostate-specific antigen" -> a cohesin complex,
    "saliva proteins" -> the 26S proteasome). Complexes now resolve against the local GO
    cellular_component subset through the same exact -> semantic -> adjudicate path as every
    other file-backed ontology. Kept as a stub so nothing silently re-enables the API."""
    return {"query": (name or "").strip(), "match_type": "none",
            "mapped_name": None, "mapped_id": None, "ontology": "GO"}


def search_taxonomy(name: str) -> Dict[str, Any]:
    q = (name or "").strip()
    key = normalize_lookup_key(q)
    if key in SPECIES_ALIASES:
        row = SPECIES_ALIASES[key].split("\t")
        return {"query": q, "match_type": "alias", "mapped_name": row[1] if len(row) > 1 else q,
                "mapped_id": row[0], "ontology": "NCBITaxon"}
    try:
        Entrez = _entrez()
        h = Entrez.esearch(db="taxonomy", term=q, retmode="xml")
        res = Entrez.read(h); h.close()
        ids = res.get("IdList", [])
        if not ids:
            return {"query": q, "match_type": "none", "mapped_name": None, "mapped_id": None, "ontology": "NCBITaxon"}
        h = Entrez.efetch(db="taxonomy", id=ids[0], retmode="xml")
        rec = Entrez.read(h); h.close()
        if rec:
            labels = _label_set([rec[0].get("ScientificName")],
                                [rec[0].get("CommonName")],
                                rec[0].get("OtherNames", {}).get("Synonym", []),
                                rec[0].get("OtherNames", {}).get("GenbankCommonName", []))
            if _verified(q, labels):
                return {"query": q, "match_type": "api", "mapped_name": rec[0].get("ScientificName"),
                        "mapped_id": str(rec[0].get("TaxId")), "ontology": "NCBITaxon"}
        return {"query": q, "match_type": "none", "mapped_name": None, "mapped_id": None, "ontology": "NCBITaxon"}
    except Exception as e:
        return {"query": q, "match_type": "error", "mapped_name": None, "mapped_id": None,
                "ontology": "NCBITaxon", "error": str(e)}


# ---------------------------------------------------------------------------
# High-level resolvers  (one per entity type)
# ---------------------------------------------------------------------------
# Each returns:
#   status: "matched" (accept id deterministically), "candidates" (needs adjudication),
#           "none" (leave unmapped)
#   plus mapped_name/mapped_id/ontology/candidates as applicable.

def _from_entry(parser, entry: str, match_type: str) -> Dict[str, Any]:
    parsed = parser(entry)
    return {"status": "matched", "match_type": match_type, **parsed}


def resolve_glycan(term: Optional[str]) -> Dict[str, Any]:
    term = normalize_glycan_term(term)
    if not term:
        return {"status": "none", "query": term}
    r = _local_lookup("bgsl", term, aliases={})
    if r["match_type"] in ("alias", "exact"):
        return {"query": term, **_from_entry(parse_bgsl_entry, r["entry"], r["match_type"])}
    if r["candidates"]:
        return {"status": "candidates", "type": "glycan", "query": term, "candidates": r["candidates"]}
    return {"status": "none", "query": term, "ontology": "bGSL"}


def resolve_disease(term: Optional[str]) -> Dict[str, Any]:
    if not term or not term.strip():
        return {"status": "none", "query": term}
    r = _local_lookup("doid", term, aliases=DISEASE_ALIASES)
    if r["match_type"] in ("alias", "exact"):
        return {"query": term, **_from_entry(parse_doid_entry, r["entry"], r["match_type"])}
    if r["candidates"]:
        return {"status": "candidates", "type": "disease", "query": term, "candidates": r["candidates"]}
    return {"status": "none", "query": term, "ontology": "DOID"}


# Generic sample words an author appends to an anatomical term ("prostate tissue",
# "colon biopsies"). UBERON indexes the organ, not the phrase, and the embedding tier ranks
# "Muscle tissue of prostate"/"Connective tissue of prostate" above "Prostate gland" for such a
# query — so the head noun is retried as an EXACT lookup. This is suffix removal, not fuzzy
# matching: the head must itself be a dictionary/alias key or the stripped form is discarded.
_RE_GENERIC_SAMPLE_SUFFIX = re.compile(
    r"\s+(tissues?|samples?|specimens?|biopsy|biopsies)$", re.IGNORECASE
)


def _exact_or_alias(kind: str, term: str, aliases: Dict[str, str]) -> Optional[str]:
    """Alias/exact entry for `term`, without falling through to the embedding tier."""
    key = normalize_lookup_key(term)
    if not key:
        return None
    return aliases.get(key) or _exact_dicts.get(kind, {}).get(key)


def resolve_specimen(term: Optional[str]) -> Dict[str, Any]:
    if not term or not term.strip():
        return {"status": "none", "query": term}
    # Cell line -> Cellosaurus (no fuzzy; API id-search is exact).
    if looks_like_cell_line(term):
        hit = search_cellosaurus(term)
        if hit.get("mapped_id"):
            return {"status": "matched", "query": term, "category": "cell_line", **hit}
        # fall through to UBERON/CL in case it is actually a tissue token
    # Tissue / body fluid / circulating cell -> UBERON/CL.
    r = _local_lookup("uberon", term, aliases=SPECIMEN_ALIASES)
    if r["match_type"] in ("alias", "exact"):
        return {"query": term, "category": "tissue", **_from_entry(parse_obo_entry, r["entry"], r["match_type"])}
    head = _RE_GENERIC_SAMPLE_SUFFIX.sub("", term.strip()).strip()
    if head and head.lower() != term.strip().lower():
        entry = _exact_or_alias("uberon", head, SPECIMEN_ALIASES)
        if entry:
            return {"query": term, "category": "tissue",
                    **_from_entry(parse_obo_entry, entry, "exact_head")}
    if r["candidates"]:
        return {"status": "candidates", "type": "specimen", "query": term,
                "category": "tissue", "candidates": r["candidates"]}
    return {"status": "none", "query": term, "ontology": "UBERON"}


# match_type "default" so the runlog tally does not read an unnamed-organism default as a
# failed lookup — the resolve succeeded, it just did not need the taxonomy service.
_HUMAN = {"status": "matched", "match_type": "default", "mapped_name": "Homo sapiens",
          "mapped_id": "9606", "ontology": "NCBITaxon"}


def resolve_species(term: Optional[str]) -> Dict[str, Any]:
    # No organism named -> default to human (the clinical biomarker default).
    if not term or not term.strip():
        return {"query": term, **_HUMAN}
    hit = search_taxonomy(term)
    if hit.get("mapped_id"):
        return {"status": "matched", "query": term, **hit}
    return {"status": "none", "query": term, "ontology": "NCBITaxon"}


def resolve_protein(name: Optional[str], species_name: Optional[str] = None) -> Dict[str, Any]:
    """Curated alias -> verified UniProt -> GO complex (exact, then semantic candidates).

    Mirrors the glycan/disease/specimen path: deterministic tiers first, then semantic retrieval
    whose candidates go to the single bounded adjudication call in N05. A match is never forced —
    an unrecognised or non-protein phrase ("saliva proteins", "generic plasma protein") stays
    unmapped rather than collecting whatever an API happened to rank first.
    """
    if not name or not name.strip():
        return {"status": "none", "query": name}
    term = name.strip()

    alias = PROTEIN_ALIASES.get(normalize_lookup_key(term))
    if alias:
        mapped_name, mapped_id, onto_name = alias
        return {"status": "matched", "match_type": "alias", "query": term,
                "mapped_name": mapped_name, "mapped_id": mapped_id, "ontology": onto_name}

    hit = search_uniprot(term, species_name)
    if hit.get("mapped_id"):
        return {"status": "matched", "query": term, **hit}

    # Multi-chain assemblies (immunoglobulins, fibrinogen, lipoprotein particles) are not single
    # gene products, so UniProt legitimately has nothing; GO's cellular_component complex branch
    # is the right target for them.
    r = _local_lookup("go_complex", term, aliases={})
    if r["match_type"] in ("alias", "exact"):
        return {"query": term, **_from_entry(parse_go_entry, r["entry"], r["match_type"])}
    if r["candidates"]:
        return {"status": "candidates", "type": "protein", "query": term,
                "candidates": r["candidates"]}
    return {"status": "none", "query": term, "ontology": "UniProt"}


# Which resource file backs each entity type, so an adjudicated id can be validated against it.
_KIND_RESOURCE = {"glycan": "bgsl", "disease": "doid", "specimen": "uberon", "protein": "go_complex"}


def canonicalize(entity_type: str, mapped_id: Optional[str], mapped_name: Optional[str]) -> Dict[str, Optional[str]]:
    """Replace an adjudicated id/name pair with the canonical record from the source file.

    The adjudicator returns the entry text it was shown, re-emitted by the model. Re-emission is
    lossy: observed in production were a bGSL UUID with a whole group dropped (an id that exists
    nowhere), a name/id pair naming two different terms, and an entry whose reformatting defeated
    name-splitting so the "name" came back as the entire line. Looking the id up in the file makes
    all three impossible — and an id that is not in the file is refused outright rather than
    exported, because a fabricated identifier is worse than no identifier.
    """
    kind = _KIND_RESOURCE.get(entity_type)
    parser = _ENTRY_PARSER.get(entity_type)
    if not kind or not parser:
        return {"mapped_name": mapped_name, "mapped_id": mapped_id}
    try:
        _init(kind)
    except Exception:
        return {"mapped_name": mapped_name, "mapped_id": mapped_id}

    entry = _id_indexes.get(kind, {}).get(mapped_id or "")
    if entry is None and mapped_name:
        # id corrupted but the name may still be exact — recover through the name index
        entry = _exact_dicts.get(kind, {}).get(normalize_lookup_key(mapped_name))
    if entry is None:
        return {"mapped_name": None, "mapped_id": None}
    return parser(entry)


# Map an accepted adjudication entry (verbatim ontology text) back to id/name by type.
_ENTRY_PARSER = {"glycan": parse_bgsl_entry, "disease": parse_doid_entry,
                 "specimen": parse_obo_entry, "protein": parse_go_entry}
_KIND_PARSER.update({"bgsl": parse_bgsl_entry, "doid": parse_doid_entry,
                     "uberon": parse_obo_entry, "go_complex": parse_go_entry})


def parse_accepted_entry(entity_type: str, entry: str) -> Dict[str, Optional[str]]:
    parser = _ENTRY_PARSER.get(entity_type)
    if not parser:
        return {"mapped_name": _split_name(entry), "mapped_id": None, "ontology": None}
    parsed = parser(entry)
    canon = canonicalize(entity_type, parsed.get("mapped_id"), parsed.get("mapped_name"))
    return {**parsed, **canon}
