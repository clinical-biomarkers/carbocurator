"""The single state object that flows through the graph (one article per run).

AgentState lists every key, its reducer, the node(s) that WRITE it and who READS it. Reducers decide
how a node's partial update merges into the state: `operator.or_` shallow-merges dicts (a node
returning {"flags": {...}} overwrites only the keys it sends), `operator.add` appends lists,
`add_messages` appends messages.
"""

import operator
from typing import Any, Dict, List, Literal, Optional, Sequence, TypedDict, Annotated

from langchain_core.messages import AnyMessage, SystemMessage
from langgraph.graph import add_messages


# Enums
Decision = Literal["RELEVANT", "IRRELEVANT"]
StudyType = Literal["case-control", "cohort", "cross-sectional", "intervention", "review", "meta-analysis", "editorial", "other"]
Direction = Literal["increased", "decreased", "absent", "novel_presence", "associated"]
TextMode = Literal["abstract", "fulltext", "chunked"]

# Records
class IDs(TypedDict, total=False):
    processing_id: str
    pmid: Optional[str]
    pmcid: Optional[str]

class Doc(TypedDict, total=False):
    title: str
    abstract: str
    metadata: Dict[str, Any]

class Flags(TypedDict, total=False):
    has_pmcid: bool
    can_use_fulltext: bool
    needs_fulltext: bool
    discard: bool
    text_mode: TextMode  # "abstract" | "fulltext" | "chunked"
    fulltext_license: Optional[str]

class Provenance(TypedDict, total=False):
    ingest_hash: str
    article_index: Optional[int]

class ScreeningFlags(TypedDict, total=False):
    needs_fulltext: bool

class Screening(TypedDict, total=False):
    decision: Decision
    reason: str
    study_type: StudyType
    flags: ScreeningFlags
    confidence: float  # deterministic feature score in [0,1]

class SentenceIndexed(TypedDict, total=False):
    section_id: str         # SECTION label of the sentence (e.g. "RESULTS")
    sentence_index: int     # global <S:n> index across entire document
    char_start: int
    char_end: int
    global_index: int       # alias for sentence_index (kept for backwards compatibility)
    locator_key: str        # canonical locator key "<S:n>@SECTION"

# One sentence of the indexed article (value of corpus_indexed[<S:n>@SECTION])
class Locator(TypedDict, total=False):
    section: str                 # SECTION label (e.g., "RESULTS")
    subheading: Optional[str]    # lowest-level title if present
    paragraph_idx: int
    sentence_idx: int
    char_start: int
    char_end: int
    sentence: str                # the actual sentence text
    global_index: int
    locator_key: str

class Entity(TypedDict, total=False):
    glycan_structure_term: str                  # the matched glycan structure text
    non_structural_descriptor: Optional[str]    # e.g., 'large', 'WA-binding', 'Fc-specific'
    alignment: Literal["whole_structure", "substructure", "core"]
    aglycon: Literal["R", "Ser/Thr", "Asn", "Cer", "free_glycan", "other"]
    chemical_structure: Optional[str]           # IUPAC-like sequence if explicitly provided
    evidence_sentence: Optional[str]            # the actual sentence text where this glycan was first mentioned


class GlycanEntityMetadata(TypedDict, total=False):
    glycan_structure_term: Optional[str]
    non_structural_descriptor: Optional[str]
    alignment: Optional[Literal["whole_structure", "substructure", "core"]]
    aglycon: Optional[Literal["R", "Ser/Thr", "Asn", "Cer", "free_glycan", "other"]]

class Metric(TypedDict, total=False):
    name: str               # e.g., "AUC", "OR", "HR", "p"
    value: Optional[float]
    raw: Optional[str]      # preserve original token if parsing is partial

class RelationCandidate(TypedDict, total=False):
    glycan: str                              # surface or provisional norm_id
    biomarker_role: List[str]                # non-exclusive BEST roles, e.g. ["diagnostic","monitoring"]
    role_annotations: Dict[str, Any]         # role-specific fields (keys per roles.ROLE_SPECS)
    is_multicomponent: bool                  # part of a multi-biomarker panel/score
    change: Direction                        # "increased"/"decreased"/...
    disease: str                             # surface or provisional norm_id
    specimen: Optional[str]
    specimen_annotation: Optional[str]       # disease/state qualifier stripped off the specimen
    sample_preparation: Optional[str]        # free text: collection -> measurement processing
    species: Optional[str]
    protein_name: Optional[str]              # HGNC notation preferred, else common name
    evidence_sentence_indexes: List[int]     # sentence numbers from corpus_indexed keys
    evidence_locators: List[SentenceIndexed] # populated post-processing
    metrics: List[Metric]
    measurement_method: List[str]            # instrument/assay used, not the statistical model

class Candidates(TypedDict, total=False):
    entities: List[Entity]
    relations: List[RelationCandidate]

class SpecimenMapping(TypedDict, total=False):
    category: Optional[Literal["tissue", "cell_line", "fluid", "other"]]
    original: Optional[str]
    annotation: Optional[str]    # disease/state qualifier split off the specimen ("tumor")
    mapped_name: Optional[str]
    mapped_id: Optional[str]
    ontology: Optional[str]
    source: Optional[Literal["extracted", "evidence_backfill", "validator_fix"]]


class MappedRelation(TypedDict, total=False):
    glycan_name: Optional[str]                   # original surface form
    glycan_mapped_name: Optional[str]            # preferred name from ontology
    glycan_id: Optional[str]                     # bGSL term id or placeholder
    glycan_entity_metadata: Optional[GlycanEntityMetadata]  # carry entity metadata (descriptor/alignment/aglycon)
    disease_name: Optional[str]                  # original disease text
    disease_mapped_name: Optional[str]           # preferred disease label
    disease_id: Optional[str]                    # DOID
    specimen: Optional[SpecimenMapping]          # consolidated specimen mapping info
    sample_preparation: Optional[str]            # free text: collection -> measurement processing
    species_name: Optional[str]                  # original species text
    species_mapped_name: Optional[str]           # canonical taxonomy label
    species_id: Optional[str]                    # NCBI TaxID if available
    protein_name: Optional[str]                  # original protein text
    protein_mapped_name: Optional[str]           # canonical protein label
    protein_id: Optional[str]                    # UniProt accession, or GO id for a complex
    protein_ontology: Optional[str]              # "UniProt" (single gene) or "GO" (complex)
    biomarker_role: List[str]                    # non-exclusive BEST roles
    role_annotations: Dict[str, Any]             # role-specific fields (keys per roles.ROLE_SPECS)
    is_multicomponent: bool                      # part of a multi-biomarker panel/score
    direction: Direction
    evidence_locators: List[SentenceIndexed]
    metrics: List[Metric]
    measurement_method: List[str]                # instrument/assay used, not the statistical model
    notes: Optional[str]                         # mapping conflict notes

class LLMLog(TypedDict, total=False):
    node: str
    tool_calls: Optional[List[Dict[str, Any]]]
    metadata: Optional[Dict[str, Any]]

# State collections
class Tags(TypedDict, total=False):
    lexicon_hits: Optional[Dict[str, int]]  # feature counts, optional


# AgentState — key | reducer | written by | read by
class AgentState(TypedDict, total=False):
    ids: Annotated[IDs, operator.or_]
    """processing_id/pmid/pmcid | initial state | N02 (pmcid), N07 (exported)"""
    doc: Annotated[Doc, operator.or_]
    """title/abstract/metadata | initial state | N01, N03*, N04*, N06 (title+abstract context), N07"""
    flags: Annotated[Flags, operator.or_]
    """initial state (defaults), N01 (needs_fulltext), N02 (has_pmcid, can_use_fulltext, text_mode,
    fulltext_license) | router after N02, N07 (exported verbatim, key order included)"""
    provenance: Annotated[Provenance, operator.or_]
    """ingest_hash/article_index | initial state | N07"""
    tags: Annotated[Tags, operator.or_]
    """lexicon_hits (feature_scorer output) | N01 | nobody (kept for debugging; not exported)"""
    screening: Annotated[Screening, operator.or_]
    """decision/reason/study_type/flags.needs_fulltext/confidence | N01 | router after N01, N07"""
    corpus_indexed: Annotated[Dict[str, Locator], operator.or_]
    """sentence index, key "<S:n>@SECTION" | N02 (full text), N03a (abstract) | N03, N04*, N06, N07"""
    summarized_sections: Annotated[Dict[str, Any], operator.or_]
    """section title -> summary text | N03 | N04"""
    candidates: Annotated[Candidates, operator.or_]
    """entities (N03/N03a), relations (N04/N04a) | router after N04*, N05, N07"""
    mapped: Annotated[Dict[str, List[MappedRelation]], operator.or_]
    """{"relations": [...]} with ontology ids | N05 | N06, N07 (count)"""
    validated: Annotated[Dict[str, List[MappedRelation]], operator.or_]
    """{"relations": [...]} after the validator, before dedup | N06 | N07 (count)"""
    cleaned: Annotated[Dict[str, List[MappedRelation]], operator.or_]
    """{"relations": [...]} after dedup | N06 | N07 (exported relations)"""
    violations: Annotated[List[Dict[str, Any]], operator.add]
    """REJECTED_BY_VALIDATOR / MISSING_EVIDENCE records | N06 | N07 (violations file)"""
    outputs: Annotated[Dict[str, Any], operator.or_]
    """batch file paths of this article | N07 | nobody (returned for callers)"""
    messages: Annotated[Sequence[AnyMessage], add_messages]
    """warnings/errors; the first one is the seed SystemMessage | most nodes | N07 (errors file, seed dropped)"""
    reasonings: Annotated[Sequence[AnyMessage], add_messages]
    """model reasoning traces, "Node_<id>. ..." | every LLM-calling node | N07 (reasonings file)"""
    llm_logs: Annotated[List[LLMLog], operator.add]
    """node/tool_calls/metadata/truncated per LLM call | every LLM-calling node | N07 (tool_calls, metadata files)"""
    ontology_match_stats: Annotated[Dict[str, Dict[str, int]], operator.or_]
    """lookup tier per entity type, e.g. {"glycan": {"exact": 4}} | N05 | N07 (runlog)"""


# Helpers: minimal factory defaults
# Use when instantiating a fresh state object
def empty_state() -> AgentState:
    """Construct a minimally valid, merge-safe empty AgentState."""
    return AgentState(
        ids=IDs(processing_id="", pmid=None, pmcid=None),
        doc=Doc(title="", abstract="", metadata={}),
        flags=Flags(
            has_pmcid=False,
            can_use_fulltext=False,
            needs_fulltext=False,
            discard=False,
            text_mode="abstract",
            fulltext_license=None,
        ),
        provenance=Provenance(ingest_hash="", article_index=None),
        tags=Tags(lexicon_hits={}),
        screening=Screening(
            decision="IRRELEVANT",
            reason="",
            study_type="other",
            flags=ScreeningFlags(needs_fulltext=False),
            confidence=0.0,
        ),
        corpus_indexed={},                         # id -> Locator
        summarized_sections={},
        candidates=Candidates(entities=[], relations=[]),
        mapped={"relations": []},
        validated={"relations": []},
        cleaned={"relations": []},
        violations=[],
        outputs={},
        messages=[SystemMessage(content="You are a biomedical text mining agent.")],
        reasonings=[],
        llm_logs=[],
    )


# State builder (for use in preprocessing step)
def build_agent_state_from_input(
    processing_id: str,
    pmid: Optional[str],
    pmcid: Optional[str],
    title: str,
    abstract: str,
    keywords: Optional[List[str]] = None,
    chemical_names: Optional[List[str]] = None,
    chemical_rn: Optional[List[str]] = None,
    chemical_uid: Optional[List[str]] = None,
    mesh_names: Optional[List[str]] = None,
    mesh_uid: Optional[List[str]] = None,
    journal_abbr: Optional[str] = None,
    article_date: Optional[List[Dict[str, Any]]] = None,
    ingest_hash: str = "",
    article_index: Optional[int] = None,
) -> AgentState:
    """Preprocessing helper to seed the state."""
    
    s = empty_state()
    s["ids"]["processing_id"] = processing_id
    s["ids"]["pmid"] = pmid
    s["ids"]["pmcid"] = pmcid

    s["doc"]["title"] = title
    s["doc"]["abstract"] = abstract
    
    s["doc"]["metadata"]["keywords"] = keywords
    s["doc"]["metadata"]["chemical_names"] = chemical_names
    s["doc"]["metadata"]["chemical_rn"] = chemical_rn
    s["doc"]["metadata"]["chemical_uid"] = chemical_uid
    s["doc"]["metadata"]["mesh_names"] = mesh_names
    s["doc"]["metadata"]["mesh_uid"] = mesh_uid
    s["doc"]["metadata"]["journal_abbr"] = journal_abbr
    s["doc"]["metadata"]["article_date"] = article_date

    s["provenance"]["ingest_hash"] = ingest_hash
    s["provenance"]["article_index"] = article_index
    s["flags"]["has_pmcid"] = bool(pmcid)
    return s


def build_agent_state_from_input_obj(obj: dict, ingest_hash: str, article_index: Optional[int] = None,) -> AgentState:
    """
    Construct initial AgentState from a minimal input object.

    Parameters
    ----------
    obj : dict
        Must contain: processing_id, pmid, pmcid, title, abstract, metadata.
    ingest_hash : str

    Returns
    -------
    AgentState
        A minimally seeded AgentState. (Delegates to state.build_agent_state_from_input)
    """
    return build_agent_state_from_input(
        processing_id=obj.get("processing_id", ""),
        pmid=obj.get("pmid"),
        pmcid=obj.get("pmcid"),
        title=obj.get("title", ""),
        abstract=obj.get("abstract", ""),
        keywords=obj.get("keywords"),
        chemical_names=obj.get("chemical_names"),
        chemical_rn=obj.get("chemical_rn"),
        chemical_uid=obj.get("chemical_uid"),
        mesh_names=obj.get("mesh_names"),
        mesh_uid=obj.get("mesh_uid"),
        journal_abbr=obj.get("journal_abbr"),
        article_date=obj.get("article_date"),
        ingest_hash=ingest_hash,
        article_index=article_index,
    )
