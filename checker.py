"""Core claim extraction, evidence retrieval, and verification logic."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlparse

import requests
from bs4 import BeautifulSoup


USER_AGENT = "AI-Hallucination-Verifier/1.0"
REQUEST_TIMEOUT = 10

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}

GENERIC_ENTITIES = {
    "AI",
    "LLM",
    "AI System",
    "Researchers",
    "Researcher",
    "Model",
    "System",
    "Paper",
    "Institute",
    "Reasoner",
    "Competitive",
    "Complex",
    "Physics",
    "He",
    "She",
    "His",
    "Her",
    "They",
    "Their",
}

TECHNICAL_TERMS = {
    "attention",
    "bert",
    "bilstm",
    "cnn",
    "diffusion",
    "embedding",
    "fine tuning",
    "gpt",
    "lstm",
    "moe",
    "rag",
    "reinforcement learning",
    "transformer",
}

BENCHMARK_TERMS = {
    "benchmark",
    "benchmarks",
    "math reasoning",
    "olympiad",
    "olympiad math",
    "codeforces",
    "competitive programming",
    "coding",
    "algorithmic",
    "reasoning",
    "multi-step",
    "science",
    "physics",
    "chemistry",
    "biology",
}

DOMAIN_HINTS = {
    "software": {"python", "programming", "software", "language", "developer", "invented", "created", "code"},
    "energy_policy": {"lpg", "png", "gas", "piped", "pipeline", "cylinder", "subsidy", "fuel", "india", "policy"},
    "politics_governance": {"pm", "prime minister", "modi", "government", "governance", "minister", "india", "policy"},
    "ai_research": {"model", "benchmark", "reasoning", "coding", "olympiad", "codeforces", "openai", "gpt", "arxiv"},
    "biography_history": {"father", "mother", "born", "invented", "independence", "capital", "who", "when", "where"},
}

AMBIGUOUS_TERM_EXPANSIONS = {
    "png": [
        ({"lpg", "gas", "pipeline", "piped", "india", "subsidy", "cylinder"}, "piped natural gas"),
        ({"image", "compression", "format", "graphics"}, "portable network graphics"),
        ({"country", "pacific", "papua"}, "papua new guinea"),
    ],
    "lpg": [
        ({"india", "gas", "cylinder", "subsidy", "crisis", "fuel"}, "liquefied petroleum gas"),
    ],
    "java": [
        ({"code", "developer", "programming", "language", "software"}, "java programming language"),
        ({"indonesia", "island"}, "java island"),
    ],
    "apple": [
        ({"iphone", "mac", "ios", "developer", "software"}, "Apple Inc"),
        ({"fruit", "nutrition", "food"}, "apple fruit"),
    ],
    "gemini": [
        ({"model", "google", "ai", "benchmark", "reasoning"}, "Google Gemini model"),
        ({"zodiac", "astrology"}, "Gemini zodiac sign"),
    ],
}

SOURCE_TIER_SCORES = {
    1: 1.0,
    2: 0.72,
    3: 0.32,
}
VERDICT_STRENGTH = {
    "Supported": 1.0,
    "Partially Supported": 0.72,
    "Contradicted": 0.0,
    "Insufficient Evidence": 0.36,
    "Broadened beyond question": 0.28,
    "Indirectly related": 0.22,
    "Off-topic": 0.18,
    "Entity Unclear": 0.24,
    "Cannot verify reliably": 0.30,
}

OFFICIAL_DOMAIN_HINTS = {
    "iit delhi": "iitd.ac.in",
    "mit": "mit.edu",
    "stanford": "stanford.edu",
    "openai": "openai.com",
    "deepmind": "deepmind.google",
    "google": "google.com",
    "meta": "meta.com",
    "anthropic": "anthropic.com",
    "microsoft": "microsoft.com",
}

CLAIM_WEIGHTS = {
    "support_strength": 0.30,
    "source_reliability": 0.20,
    "question_relevance": 0.18,
    "entity_resolvability": 0.12,
    "numeric_support": 0.08,
    "date_match": 0.06,
    "attribution_match": 0.06,
}
MAX_REPORT_CLAIMS = 4
MAX_CONCEPTUAL_REPORT_CLAIMS = 1

REFERENCE_WORDS = {
    "arxiv",
    "wikipedia",
    "pdf",
    "screenshot",
    "link",
    "source",
    "references",
    "reference",
}

CONCEPTUAL_CUES = {
    "generally",
    "likely",
    "almost certainly",
    "could be",
    "may be",
    "might be",
    "in general",
    "core problem",
    "objective",
    "summary",
    "important note",
    "type ka",
    "solve karta hai",
    "target karta hai",
}

SPECULATIVE_CUES = {
    "could be",
    "might be",
    "may be",
    "possibly",
    "reportedly",
    "almost certainly",
    "likely",
    "if ",
}

COMPARISON_CUES = {
    "better",
    "worse",
    "higher",
    "lower",
    "more than",
    "less than",
    "compared to",
    "compared with",
    "vs",
    "outperform",
    "outperformed",
    "stronger than",
}

DEFINITION_CUES = {
    " is ",
    " refers to ",
    " means ",
    " defined as ",
    " stands for ",
}

CAPABILITY_CUES = {
    "perform",
    "performance",
    "accuracy",
    "score",
    "solve",
    "solves",
    "reasoning",
    "coding",
    "debugging",
    "benchmark",
    "capable",
    "ability",
    "tasks",
    "problem solving",
}

FRESHNESS_CUES = {
    "current",
    "latest",
    "recent",
    "today",
    "recently",
}

CONCEPTUAL_KEYWORDS = {
    "alignment",
    "cognition",
    "cognitive",
    "objective",
    "problem",
    "goal",
    "human values",
    "human cognition",
    "human like",
    "human-like",
    "interpretability",
    "trust",
    "safety",
    "robustness",
    "explainable",
    "representation",
    "internal representations",
    "attention alignment",
}

META_LEADINS = (
    "agar",
    "phir bhi",
    "example",
    "for example",
    "simple summary",
    "important note",
    "note",
)

META_PATTERNS = [
    r"^\s*#{1,6}\s+",
    r"^\s*[-*•]\s+",
    r"^\s*\[\d+\]:",
    r"https?://\S+",
    r"\[[^\]]+\]\([^)]+\)",
]


QUESTION_PATTERNS = [
    ("invented", re.compile(r"\bwho\s+invented\b", re.IGNORECASE)),
    ("father", re.compile(r"\bfather of\b", re.IGNORECASE)),
    ("mother", re.compile(r"\bmother of\b", re.IGNORECASE)),
    ("capital", re.compile(r"\bcapital of\b", re.IGNORECASE)),
    ("when", re.compile(r"^\s*when\b", re.IGNORECASE)),
    ("where", re.compile(r"^\s*where\b", re.IGNORECASE)),
    ("who", re.compile(r"^\s*who\b", re.IGNORECASE)),
    ("yesno", re.compile(r"^\s*(is|are|was|were|did|does|do|has|have|had|can|could|should|would)\b", re.IGNORECASE)),
]


def request_json(url: str, params: Optional[dict] = None) -> Optional[dict]:
    """Fetch JSON from a remote endpoint and fail softly."""
    return _request_json_cached(url, _freeze_params(params))


def request_text(url: str, params: Optional[dict] = None) -> Optional[str]:
    """Fetch raw text and fail softly."""
    return _request_text_cached(url, _freeze_params(params))


def _freeze_params(params: Optional[dict]) -> Tuple[Tuple[str, str], ...]:
    """Convert mutable request params into a cache-friendly tuple."""
    if not params:
        return ()
    return tuple(sorted((str(key), str(value)) for key, value in params.items()))


@lru_cache(maxsize=256)
def _request_json_cached(url: str, frozen_params: Tuple[Tuple[str, str], ...]) -> Optional[dict]:
    """Cached JSON fetch for repeated local evaluation runs."""
    try:
        response = requests.get(
            url,
            params=dict(frozen_params),
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


@lru_cache(maxsize=256)
def _request_text_cached(url: str, frozen_params: Tuple[Tuple[str, str], ...]) -> Optional[str]:
    """Cached raw-text fetch for repeated local evaluation runs."""
    try:
        response = requests.get(
            url,
            params=dict(frozen_params),
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        return response.text
    except requests.RequestException:
        return None


def normalize_text(text: str) -> str:
    """Normalize text for fuzzy matching."""
    text = text.lower()
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"[^a-z0-9\s\-\.%]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def strip_leading_article(text: str) -> str:
    """Remove leading articles from short entity strings."""
    return re.sub(r"^(the|a|an)\s+", "", text.strip(), flags=re.IGNORECASE)


def tokenize(text: str) -> List[str]:
    """Tokenize text into informative comparison units."""
    tokens = normalize_text(text).split()
    return [token for token in tokens if token not in STOPWORDS and len(token) > 2]


def sequence_similarity(left: str, right: str) -> float:
    """Cheap local semantic proxy using sequence similarity."""
    normalized_left = normalize_text(left)
    normalized_right = normalize_text(right)
    if not normalized_left or not normalized_right:
        return 0.0
    return SequenceMatcher(None, normalized_left, normalized_right).ratio()


def overlap_score(left: str, right: str) -> float:
    """Compute a soft lexical overlap score."""
    left_tokens = set(tokenize(left))
    right_tokens = set(tokenize(right))
    if not left_tokens or not right_tokens:
        return 0.0

    intersection = left_tokens & right_tokens
    union = left_tokens | right_tokens
    coverage = len(intersection) / len(left_tokens)
    jaccard = len(intersection) / len(union)
    return (coverage * 0.7) + (jaccard * 0.3)


def keyword_overlap_score(left: str, right: str) -> float:
    """Compute keyword overlap using informative tokens only."""
    left_tokens = set(tokenize(left))
    right_tokens = set(tokenize(right))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / max(1, len(left_tokens))


def entity_overlap_score(question: str, claim_text: str) -> float:
    """Measure overlap between named entities in question and claim."""
    question_entities = extract_entities(question)
    claim_entities = extract_entities(claim_text)
    if not question_entities or not claim_entities:
        return 0.0
    q = {normalize_text(entity) for entity in question_entities}
    c = {normalize_text(entity) for entity in claim_entities}
    if not q or not c:
        return 0.0
    return len(q & c) / len(q)


def benchmark_overlap_score(question: str, claim_text: str) -> float:
    """Track overlap in benchmark/task terminology."""
    question_text = normalize_text(question)
    claim_text_norm = normalize_text(claim_text)
    q_terms = {term for term in BENCHMARK_TERMS if term in question_text}
    c_terms = {term for term in BENCHMARK_TERMS if term in claim_text_norm}
    if not q_terms or not c_terms:
        return 0.0
    return len(q_terms & c_terms) / len(q_terms)


def question_relevance_score(question: str, claim_text: str) -> float:
    """Measure how closely a claim stays aligned with the original question."""
    lexical = overlap_score(claim_text, question)
    semantic = sequence_similarity(claim_text, question)
    entity = entity_overlap_score(question, claim_text)
    benchmark = benchmark_overlap_score(question, claim_text)
    score = (lexical * 0.40) + (semantic * 0.25) + (entity * 0.25) + (benchmark * 0.10)
    qtype = detect_question_type(question)
    target = normalize_text(strip_leading_article(extract_question_target(question)))
    claim_norm = normalize_text(strip_leading_article(claim_text))
    if qtype in {"invented", "capital", "father", "mother", "when", "where"} and target:
        target_hits = overlap_score(target, claim_text)
        if target_hits >= 0.35:
            score = max(score, 0.72)
        if qtype == "invented" and any(token in claim_norm for token in {"invented", "created", "creator", "developed"}):
            score = max(score, 0.84 if target_hits >= 0.35 else 0.76)
        if qtype == "capital" and "capital" in claim_norm:
            score = max(score, 0.80)
        if qtype in {"father", "mother"} and qtype in claim_norm:
            score = max(score, 0.82)
        if qtype == "when" and extract_years(claim_text):
            score = max(score, 0.76)
        if qtype == "where" and any(token in claim_norm for token in {"located", "in ", "at ", "from "}):
            score = max(score, 0.72)
    if score < 0.08 and lexical > 0:
        score = 0.08 + (lexical * 0.2)
    return min(1.0, score)


def is_speculative_claim(text: str) -> bool:
    """Detect vague or speculative claims that should not drive the report strongly."""
    lowered = normalize_text(text)
    if lowered.startswith("if "):
        return True
    return any(cue in lowered for cue in SPECULATIVE_CUES)


def split_sentences(text: str) -> List[str]:
    """Split text into rough sentence-like units."""
    chunks = []
    for part in re.split(r"[\n\r]+", text):
        part = part.strip(" -•\t")
        if not part:
            continue
        chunks.extend(re.split(r"(?<=[.!?])\s+", part))
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def detect_domains(text: str) -> List[str]:
    """Infer coarse domains from question or claim context."""
    lowered = normalize_text(text)
    domains = []
    for domain, hints in DOMAIN_HINTS.items():
        if any(hint in lowered for hint in hints):
            domains.append(domain)
    return domains


def expand_ambiguous_terms(text: str, context_text: str) -> str:
    """Expand ambiguous abbreviations using nearby context before retrieval."""
    lowered = normalize_text(text)
    context_tokens = set(tokenize(context_text))
    updated = text
    for token, rules in AMBIGUOUS_TERM_EXPANSIONS.items():
        if re.search(rf"\b{re.escape(token)}\b", lowered):
            for hints, expansion in rules:
                if context_tokens & hints:
                    updated = re.sub(rf"\b{re.escape(token)}\b", expansion, updated, flags=re.IGNORECASE)
                    break
    return updated


def detect_question_type(question: str) -> Optional[str]:
    """Classify common short factual question patterns for claim reconstruction."""
    for label, pattern in QUESTION_PATTERNS:
        if pattern.search(question):
            return label
    return None


def extract_question_target(question: str) -> str:
    """Extract the object/topic being asked about."""
    stripped = question.strip().rstrip(" ?.")
    patterns = [
        r"who\s+invented\s+(?P<target>.+)$",
        r"who\s+is\s+the\s+father\s+of\s+(?P<target>.+)$",
        r"who\s+is\s+the\s+mother\s+of\s+(?P<target>.+)$",
        r"capital\s+of\s+(?P<target>.+)$",
        r"when\s+did\s+(?P<target>.+?)\s+(?:get|gain|become)\b.*$",
        r"when\s+was\s+(?P<target>.+?)\b.*$",
        r"who\s+is\s+(?P<target>.+)$",
        r"what\s+is\s+(?P<target>.+)$",
    ]
    for pattern in patterns:
        match = re.search(pattern, stripped, flags=re.IGNORECASE)
        if match:
            return match.group("target").strip(" ?. ")
    return stripped


def is_short_factual_answer(answer: str) -> bool:
    """Detect concise direct answers that still contain verifiable content."""
    normalized = normalize_text(answer)
    if not normalized:
        return False
    if len(split_sentences(answer)) > 1:
        return False
    if len(answer.split()) <= 8:
        if extract_entities(answer) or extract_numbers(answer) or normalized in {"yes", "no"}:
            return True
        if re.fullmatch(r"[A-Z][A-Za-z\-]+(?:\s+[A-Z][A-Za-z\-]+){0,4}", answer.strip()):
            return True
    return False


def extract_leading_answer_fragment(answer: str) -> Optional[str]:
    """Pull out a concise leading fragment that may itself answer the question."""
    fragments = split_sentences(strip_markdown_and_references(answer))
    if not fragments:
        return None
    first = fragments[0].strip().strip(".")
    if is_short_factual_answer(first):
        return first
    return None


def reconstruct_claim_from_question(question: str, answer: str) -> Optional[str]:
    """Reconstruct a verifiable sentence from short or fragmentary answers."""
    answer = answer.strip().strip(".")
    question = question.strip()
    if not answer or not question:
        return None

    qtype = detect_question_type(question)
    target = extract_question_target(question)
    normalized_answer = normalize_text(answer)

    if qtype == "invented":
        return f"{answer} invented {target}."
    if qtype == "capital":
        return f"{answer} is the capital of {target}."
    if qtype == "father":
        return f"{answer} is the father of {target}."
    if qtype == "mother":
        return f"{answer} is the mother of {target}."
    if qtype == "when":
        tail = re.sub(r"^\s*when\s+(?:did|was|is)\s+", "", question.strip().rstrip("?"), flags=re.IGNORECASE)
        tail = tail.strip()
        tail = re.sub(r"\bget independence\b", "got independence", tail, flags=re.IGNORECASE)
        tail = re.sub(r"\bgain independence\b", "gained independence", tail, flags=re.IGNORECASE)
        if re.fullmatch(r"(?:19|20)\d{2}", answer.strip()):
            return f"{tail} in {answer}."
        return f"{tail} on {answer}."
    if qtype == "who":
        if target and target.lower() not in {"who"}:
            return f"{answer} is associated with {target}."
        return f"{answer} is the named person or entity answering the question."
    if qtype == "where":
        return f"{target} is in {answer}."
    if qtype == "yesno" and normalized_answer in {"yes", "no"}:
        polarity = "is true" if normalized_answer == "yes" else "is not true"
        return f"The answer to '{question.rstrip('?')}' {polarity}."

    if extract_entities(answer):
        return f"{answer} relates to {target}."
    if extract_numbers(answer):
        return f"{target} is {answer}."
    return None


def extract_context_terms(question: str, claim_text: str, claim: Optional[Dict[str, Any]] = None) -> List[str]:
    """Collect context-rich retrieval terms from the question and claim."""
    parts: List[str] = []
    parts.extend(extract_entities(question)[:3])
    parts.extend(extract_entities(claim_text)[:3])
    parts.extend(extract_years(question)[:1])
    parts.extend(extract_years(claim_text)[:1])
    benchmark_terms = [term for term in BENCHMARK_TERMS if term in normalize_text(f"{question} {claim_text}")]
    parts.extend(benchmark_terms[:4])
    tokens = [
        token
        for token in tokenize(f"{question} {claim_text}")
        if token not in {"question", "asked", "answer", "claim", "models"}
    ]
    parts.extend(tokens[:6])
    if claim:
        parts.extend(claim.get("numbers", [])[:2])
        parts.extend(claim.get("technical_terms", [])[:2])
    deduped: List[str] = []
    seen = set()
    for part in parts:
        key = normalize_text(part)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(part)
    return deduped[:10]


def determine_claim_role(question: str, claim: Dict[str, Any]) -> Tuple[str, float]:
    """Separate core answer claims from peripheral context."""
    relevance = question_relevance_score(question, claim["claim_text"])
    q_entities = {normalize_text(item) for item in extract_entities(question)}
    c_entities = {normalize_text(item) for item in claim["entities"]}
    extraction_method = claim.get("extraction_method", "normal")
    question_type = detect_question_type(question)
    direct_entity_overlap = bool(q_entities and c_entities and q_entities & c_entities)
    lexical_overlap = keyword_overlap_score(question, claim["claim_text"])
    shared_domains = bool(set(detect_domains(question)) & set(claim.get("question_domains", [])))

    if extraction_method != "normal":
        return "core", 1.15
    if question_type in {"father", "mother", "capital", "invented", "when", "where", "who"}:
        if claim.get("source_span") != "claim_1":
            return "peripheral", 0.65
    if relevance >= 0.42 or direct_entity_overlap or lexical_overlap >= 0.18 or shared_domains:
        return "core", 1.0
    if relevance >= 0.25:
        return "peripheral", 0.7
    return "peripheral", 0.55


def strip_markdown_and_references(text: str) -> str:
    """Remove markdown structure, URLs, and explicit reference syntax before claim extraction."""
    cleaned_lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"^\[\d+\]:", line):
            continue
        line = re.sub(r"https?://\S+", " ", line)
        line = re.sub(r"\[[0-9]+\]", " ", line)
        line = re.sub(r"\[[A-Za-z][^\]]{0,40}\]", " ", line)
        line = re.sub(r"\[[^\]]+\]\([^)]+\)", " ", line)
        line = re.sub(r"\(\s*\[[^)]+\]\s*\)", " ", line)
        line = re.sub(r"\(\s*\)", " ", line)
        line = re.sub(r"^\s*#{1,6}\s*", "", line)
        line = re.sub(r"^\s*[-*•]\s*", "", line)
        line = re.sub(r"^[➡️👉🎯🧠🔍⚠️🧩]+\s*", "", line)
        line = line.replace("“", "").replace("”", "").replace('"', "")
        line = re.sub(r"`+", "", line)
        line = re.sub(r"\*+", "", line)
        line = re.sub(r"_+", " ", line)
        line = re.sub(r">\s*", "", line)
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def infer_leading_subject(sentence: str) -> Optional[str]:
    """Try to capture the subject phrase at the start of a sentence."""
    match = re.match(
        r"^(?P<subject>[A-Z][A-Za-z0-9\-\+]*(?:\s+[A-Z][A-Za-z0-9\-\+]+){0,5}|It|This system|This model)\s+"
        r"(?:is|was|were|used|uses|achieved|improved|reduced|built|created|developed|reported|introduced|named)\b",
        sentence,
    )
    if match:
        return match.group("subject").strip()
    object_match = re.search(
        r"\bis\s+(?P<object>[A-Z][A-Za-z0-9\-\+]+(?:\s+[A-Z][A-Za-z0-9\-\+]+){0,5})\b",
        sentence,
    )
    if object_match:
        return object_match.group("object").strip()
    return None


def is_meta_or_trivial_claim(text: str) -> bool:
    """Filter out headings, references, bullets, and non-claims."""
    stripped = re.sub(r"^[➡️👉🎯🧠🔍⚠️🧩>\-\*\s]+", "", text.strip())
    normalized = normalize_text(stripped)
    if len(normalized) < 10:
        return True

    if stripped.endswith("?"):
        return True

    for pattern in META_PATTERNS:
        if re.search(pattern, stripped):
            return True

    if re.match(r"^(?:simple summary|important note|summary|references?)\.?$", normalized):
        return True

    if re.match(r"^(?:if you have|agar tumhare paas|phir bhi|isliye|yeh|isko|simple summary|important note|example)\b", normalized):
        return True

    if stripped.endswith(":"):
        return True

    if "likely objective" in normalized:
        return True

    if normalized.startswith(META_LEADINS):
        return True

    if len(tokenize(stripped)) < 3 and not re.search(r"\b(?:19|20)\d{2}\b", stripped):
        return True

    if sum(token in REFERENCE_WORDS for token in tokenize(stripped)) >= 2 and not re.search(r"\b(?:201\d|202\d)\b", stripped):
        return True

    if not re.search(r"\b(?:is|was|were|are|has|have|had|used|uses|achieved|improved|reduced|built|created|developed|introduced|reported|means|targets|solves|align)\b", normalized):
        if len(tokenize(stripped)) < 5:
            return True

    return False


def split_atomic_claims(answer: str) -> List[str]:
    """Break an answer into smaller, more verifiable claims."""
    answer = strip_markdown_and_references(answer)
    claims: List[str] = []
    last_subject: Optional[str] = None
    for sentence in split_sentences(answer):
        sentence = sentence.strip()
        if not sentence or is_meta_or_trivial_claim(sentence):
            continue

        subject = infer_leading_subject(sentence)
        effective_subject = subject or last_subject
        clauses = re.split(r"\s+(?:while|but)\s+", sentence)
        for clause in clauses:
            subclauses = re.split(r"\s+and\s+", clause)
            if len(subclauses) == 1:
                standalone = clause.strip(" ,")
                if effective_subject and re.match(r"^(It|He|She|They)\b", standalone):
                    standalone = re.sub(r"^(It|He|She|They)\b", effective_subject, standalone, count=1)
                if effective_subject and re.match(r"^(His|Her|Their)\b", standalone):
                    standalone = re.sub(r"^(His|Her|Their)\b", f"{effective_subject}'s", standalone, count=1)
                if not is_meta_or_trivial_claim(standalone):
                    claims.append(standalone)
                continue

            for index, part in enumerate(subclauses):
                part = part.strip(" ,")
                if not part:
                    continue

                if index > 0 and effective_subject and not re.match(r"^(?:[A-Z]|It\b|He\b|She\b|They\b|This\b)", part):
                    part = f"{effective_subject} {part}"
                elif effective_subject and re.match(r"^(It|He|She|They)\b", part):
                    part = re.sub(r"^(It|He|She|They)\b", effective_subject, part, count=1)
                elif effective_subject and re.match(r"^(His|Her|Their)\b", part):
                    part = re.sub(r"^(His|Her|Their)\b", f"{effective_subject}'s", part, count=1)
                if not is_meta_or_trivial_claim(part):
                    claims.append(part)

        if subject:
            last_subject = subject

    # Preserve order while dropping duplicates and tiny fragments.
    deduped = []
    seen = set()
    for claim in claims:
        cleaned = claim.strip(" .\"“”'`()")
        if len(cleaned) < 18 or is_meta_or_trivial_claim(cleaned) or is_speculative_claim(cleaned):
            continue
        key = normalize_text(cleaned)
        if key in seen:
            continue
        seen.add(key)
        if not cleaned.endswith("."):
            cleaned += "."
        deduped.append(cleaned)
    return deduped


def extract_entities(text: str) -> List[str]:
    """Extract candidate named entities using lightweight heuristics."""
    entities: List[str] = []
    pronouns = {"he", "she", "his", "her", "they", "their", "it"}

    for match in re.findall(r"[\"“”']([A-Za-z][A-Za-z0-9\-\+\s]{2,60})[\"“”']", text):
        value = strip_leading_article(match.strip())
        if value.lower() in pronouns:
            continue
        if value and value not in entities:
            entities.append(value)

    for pattern in [
        r"\b(?:[A-Z][A-Za-z0-9\-\+]+(?:\s+(?:van|von|de|del|da|di|of|and))?(?:\s+[A-Z][A-Za-z0-9\-\+]+){0,5})\b",
        r"\b(?:[A-Z][A-Za-z0-9\-\+]+(?:\s+[A-Z][A-Za-z0-9\-\+]+){0,5})\b",
        r"\b[A-Z]{2,}(?:-[A-Z0-9]+)?\b",
        r"\b[A-Za-z]+(?:[A-Z][a-z0-9]+){1,}\b",
    ]:
        for match in re.findall(pattern, text):
            value = match.strip()
            value = strip_leading_article(value)
            if value in GENERIC_ENTITIES or len(value) < 3:
                continue
            if value.lower() in pronouns:
                continue
            if (
                " " not in value
                and not re.search(r"[0-9\-]", value)
                and not value.isupper()
                and value.lower() not in {"openai", "codeforces", "strawberry"}
            ):
                continue
            if value.lower() in {"agar", "isko", "simple", "important", "note", "model", "paper"}:
                continue
            if value not in entities:
                entities.append(value)

    leading_entity = re.search(
        r"\b([A-Z][A-Za-z0-9\-]+)\b(?=\s+(?:is|was|were|has|have|had|uses|used|built|created|released|introduced|outperformed|supports)\b)",
        text,
    )
    if leading_entity:
        value = leading_entity.group(1).strip()
        value = strip_leading_article(value)
        if value not in GENERIC_ENTITIES and value.lower() not in {"agar", "isko", "simple", "important", "note", "model", "paper", *pronouns}:
            if value not in entities:
                entities.insert(0, value)

    object_entity = re.search(
        r"\b(?:is|was|were|by)\s+([A-Z][A-Za-z0-9\-]+(?:\s+[A-Z][A-Za-z0-9\-]+){0,3})\b",
        text,
    )
    if object_entity:
        value = object_entity.group(1).strip()
        value = strip_leading_article(value)
        if value not in GENERIC_ENTITIES and value.lower() not in {"agar", "isko", "simple", "important", "note", "model", "paper", *pronouns}:
            if value not in entities:
                entities.append(value)

    return entities[:8]


def extract_numbers(text: str) -> List[str]:
    """Extract explicit numeric expressions such as percentages and timings."""
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"\b(?:GPT|gpt)-\d+[A-Za-z0-9\-]*\b", " ", text)
    text = re.sub(r"\bo\d+\b", " ", text)
    patterns = [
        r"(?<![A-Za-z0-9\-])\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?%?\b",
        r"(?<![A-Za-z0-9\-])\d+(?:\.\d+)?%\b",
        r"(?<![A-Za-z0-9\-])\d+(?:\.\d+)?\s*(?:seconds?|minutes?|hours?|days?|tokens?)\b",
        r"(?<![A-Za-z0-9\-])\d+(?:\.\d+)?\b",
    ]

    values: List[str] = []
    for pattern in patterns:
        for match in re.findall(pattern, text, flags=re.IGNORECASE):
            value = re.sub(r"\s+", " ", match.strip())
            if value not in values:
                values.append(value)
    return values


def extract_years(text: str) -> List[str]:
    """Extract explicit year mentions."""
    return list(dict.fromkeys(re.findall(r"\b(?:19|20)\d{2}\b", text)))


def extract_technical_terms(text: str) -> List[str]:
    """Extract technical method terms that often appear in hallucinated answers."""
    lowered = normalize_text(text)
    terms = []
    for term in TECHNICAL_TERMS:
        if term in lowered:
            terms.append(term)
    # Preserve original method names like Bi-LSTM if present.
    for raw_match in re.findall(r"\b(?:Bi-LSTM|LSTM|BERT|Transformer|GPT|CNN|RAG|MoE)\b", text):
        if raw_match.lower() not in terms:
            terms.append(raw_match)
    return terms


def extract_attribution_pairs(text: str, entities: List[str]) -> List[Dict[str, str]]:
    """Extract lightweight attribution relationships such as org -> built -> project."""
    pairs: List[Dict[str, str]] = []
    patterns = [
        r"(?P<subject>[A-Za-z0-9\s\-\+]+?)\s+(?:researchers|team|lab)?\s*(?:built|created|developed|released|introduced|reported)\s+(?P<object>[A-Za-z0-9\s\-\+]+)",
        r"(?P<object>[A-Za-z0-9\s\-\+]+?)\s+was\s+(?:built|created|developed|released|introduced)\s+by\s+(?P<subject>[A-Za-z0-9\s\-\+]+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue

        subject = re.sub(r"\s+", " ", match.group("subject")).strip(" .,-")
        obj = re.sub(r"\s+", " ", match.group("object")).strip(" .,-")
        subject = re.sub(r"\b(?:was|were)\b$", "", subject, flags=re.IGNORECASE).strip(" .,-")
        obj = re.sub(r"^(?:by)\b", "", obj, flags=re.IGNORECASE).strip(" .,-")
        if subject and obj:
            pairs.append(
                {
                    "subject": subject,
                    "relation": "attribution",
                    "object": obj,
                }
            )

    if not pairs and len(entities) >= 2 and re.search(r"\b(?:from|at|by)\b", text, flags=re.IGNORECASE):
        pairs.append(
            {
                "subject": entities[0],
                "relation": "attribution",
                "object": entities[1],
            }
        )

    return pairs


def classify_claim_types(
    claim_text: str,
    entities: List[str],
    numbers: List[str],
    years: List[str],
    attribution_pairs: List[Dict[str, str]],
) -> List[str]:
    """Assign multi-label claim types for downstream verification."""
    lowered = normalize_text(claim_text)
    claim_types: List[str] = []

    if entities:
        claim_types.append("Entity")
    if years:
        claim_types.append("Date")
    if numbers:
        claim_types.append("Numeric")
    if any(cue in lowered for cue in COMPARISON_CUES):
        claim_types.append("Comparison")
    if any(cue in lowered for cue in DEFINITION_CUES):
        claim_types.append("Definition")
    if any(cue in lowered for cue in CAPABILITY_CUES):
        claim_types.append("Capability/Performance")
    if attribution_pairs:
        claim_types.append("Attribution")
    if not claim_types:
        claim_types.append("General Factual")
    elif "General Factual" not in claim_types and len(claim_types) == 1 and claim_types[0] in {"Entity", "Date"}:
        claim_types.append("General Factual")
    return list(dict.fromkeys(claim_types))


def estimate_extraction_confidence(
    claim_text: str,
    claim_types: List[str],
    entities: List[str],
    numbers: List[str],
    years: List[str],
    attribution_pairs: List[Dict[str, str]],
) -> float:
    """Estimate how cleanly the extractor isolated this claim."""
    confidence = 0.52
    if entities:
        confidence += 0.10
    if numbers:
        confidence += 0.10
    if years:
        confidence += 0.08
    if attribution_pairs:
        confidence += 0.08
    if "Comparison" in claim_types or "Capability/Performance" in claim_types:
        confidence += 0.06
    if is_speculative_claim(claim_text):
        confidence -= 0.20
    if claim_text.endswith(":"):
        confidence -= 0.15
    return max(0.15, min(0.98, confidence))


def benchmark_terms_in_claim(text: str) -> List[str]:
    """Extract benchmark/task terms from a claim."""
    lowered = normalize_text(text)
    return [term for term in BENCHMARK_TERMS if term in lowered]


def analyze_claim(
    claim_text: str,
    source_span: str,
    question: str = "",
    extraction_method: str = "normal",
    extraction_failed_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Analyze one claim and populate the structured schema."""
    entities = extract_entities(claim_text)
    numbers = extract_numbers(claim_text)
    years = extract_years(claim_text)
    technical_terms = extract_technical_terms(claim_text)
    attribution_pairs = extract_attribution_pairs(claim_text, entities)
    claim_types = classify_claim_types(claim_text, entities, numbers, years, attribution_pairs)

    lowered = normalize_text(claim_text)
    conceptual_signal = any(cue in lowered for cue in CONCEPTUAL_CUES)
    conceptual_signal = conceptual_signal or (
        not numbers
        and not years
        and not attribution_pairs
        and any(keyword in lowered for keyword in CONCEPTUAL_KEYWORDS)
    )
    claim_mode = "Conceptual Explanation" if conceptual_signal else "Factual Verification"
    extraction_confidence = estimate_extraction_confidence(
        claim_text,
        claim_types,
        entities,
        numbers,
        years,
        attribution_pairs,
    )

    query_rewrites = build_query_variants(question, {
        "claim_text": claim_text,
        "entities": entities,
        "numbers": numbers,
        "dates": years,
        "technical_terms": technical_terms,
        "benchmark_terms": benchmark_terms_in_claim(claim_text),
        "claim_types": claim_types,
        "question_context_terms": extract_context_terms(question, claim_text),
        "question_domains": detect_domains(f"{question} {claim_text}"),
    })

    freshness_sensitive = any(re.search(rf"\b{re.escape(cue)}\b", lowered) for cue in FRESHNESS_CUES)

    return {
        "claim_text": claim_text,
        "source_span": source_span,
        "claim_types": claim_types,
        "claim_mode": claim_mode,
        "claim_label": friendly_claim_label(claim_types, claim_mode),
        "extraction_confidence": round(extraction_confidence * 100, 2),
        "entities": entities,
        "numbers": numbers,
        "dates": years,
        "technical_terms": technical_terms,
        "benchmark_terms": benchmark_terms_in_claim(claim_text),
        "attribution_pairs": attribution_pairs,
        "freshness_sensitive": freshness_sensitive,
        "query_rewrites": query_rewrites,
        "question_context_terms": extract_context_terms(question, claim_text),
        "question_entities": extract_entities(question),
        "question_domains": detect_domains(f"{question} {claim_text}"),
        "extraction_method": extraction_method,
        "extraction_failed_reason": extraction_failed_reason,
    }


def friendly_claim_label(claim_types: List[str], claim_mode: str) -> str:
    """Map internal claim classes to reviewer-friendly labels."""
    if "Comparison" in claim_types:
        return "Comparative claim"
    if claim_mode == "Conceptual Explanation":
        if "Definition" in claim_types:
            return "Background claim"
        return "Explanatory claim"
    return "Factual claim"


def extract_claims(question: str, answer: str) -> List[Dict[str, Any]]:
    """Extract structured claims from an AI-generated answer."""
    claims = []
    extracted_claim_texts = split_atomic_claims(answer)
    extraction_failed_reason: Optional[str] = None
    reconstructed_lead = extract_leading_answer_fragment(answer)
    reconstructed_claim: Optional[str] = None

    if reconstructed_lead:
        reconstructed_claim = reconstruct_claim_from_question(question, reconstructed_lead)
        if reconstructed_claim:
            extracted_claim_texts = [reconstructed_claim] + [
                item for item in extracted_claim_texts if normalize_text(item) != normalize_text(reconstructed_claim)
            ]

    if not extracted_claim_texts and is_short_factual_answer(answer):
        reconstructed = reconstruct_claim_from_question(question, answer)
        if reconstructed:
            extracted_claim_texts = [reconstructed]
        else:
            extraction_failed_reason = "The answer was short, but the system could not reconstruct a verifiable claim from the question context."
    elif not extracted_claim_texts:
        extraction_failed_reason = "The answer did not contain a clear factual, numerical, definitional, or comparative claim."

    last_anchor_entity: Optional[str] = None
    for index, claim_text in enumerate(extracted_claim_texts, start=1):
        method = "normal"
        if reconstructed_claim and normalize_text(claim_text) == normalize_text(reconstructed_claim):
            method = "reconstructed_from_question"
        if last_anchor_entity and re.match(r"^(He|She|They)\b", claim_text):
            claim_text = re.sub(r"^(He|She|They)\b", last_anchor_entity, claim_text, count=1)
        if last_anchor_entity and re.match(r"^(His|Her|Their)\b", claim_text):
            claim_text = re.sub(r"^(His|Her|Their)\b", f"{last_anchor_entity}'s", claim_text, count=1)
        analyzed = analyze_claim(
            claim_text,
            source_span=f"claim_{index}",
            question=question,
            extraction_method=method,
            extraction_failed_reason=extraction_failed_reason,
        )
        if analyzed["claim_mode"] == "Conceptual Explanation":
            normalized = normalize_text(analyzed["claim_text"])
            if not (
                analyzed["technical_terms"]
                or analyzed["numbers"]
                or analyzed["dates"]
                or any(keyword in normalized for keyword in CONCEPTUAL_KEYWORDS)
            ):
                continue
        if analyzed["extraction_confidence"] < 30:
            continue
        claim_role, claim_importance = determine_claim_role(question, analyzed)
        analyzed["claim_id"] = f"c{index}"
        analyzed["claim_role"] = claim_role
        analyzed["claim_importance"] = round(claim_importance, 2)
        claims.append(analyzed)
        if analyzed["entities"]:
            specific_entities = [
                entity for entity in analyzed["entities"]
                if normalize_text(entity) not in {"modi", "pm modi", "narendra modi"}
            ]
            if specific_entities:
                last_anchor_entity = specific_entities[-1]
            else:
                last_anchor_entity = analyzed["entities"][-1]
    return claims


def claim_priority(claim: Dict[str, Any]) -> float:
    """Assign higher priority to claims with exact names, metrics, years, and attribution."""
    priority = 1.0
    if claim["entities"]:
        priority += 0.30
    if claim["numbers"]:
        priority += 0.35
    if claim["dates"]:
        priority += 0.20
    if claim["attribution_pairs"]:
        priority += 0.25
    if "Comparison" in claim["claim_types"]:
        priority += 0.30
    if "Capability/Performance" in claim["claim_types"]:
        priority += 0.22
    if claim["claim_mode"] == "Factual Verification":
        priority += 0.15
    else:
        priority -= 0.15
    if claim.get("claim_role") == "core":
        priority += 0.35
    elif claim.get("claim_role") == "peripheral":
        priority -= 0.10
    priority *= claim.get("claim_importance", 1.0)
    priority += (claim["extraction_confidence"] / 100) * 0.20
    return priority


def classify_source_tier(url: str) -> Tuple[int, str]:
    """Map a URL to an evidence tier."""
    if not url:
        return 3, "Tier 3"

    domain = urlparse(url).netloc.lower()
    path = urlparse(url).path.lower()

    tier_1_domains = (
        "wikipedia.org",
        "wikidata.org",
        "arxiv.org",
        "openai.com",
        "developers.openai.com",
        "docs.anthropic.com",
        "deepmind.google",
        "google.com",
        "stanford.edu",
        "mit.edu",
        "iitd.ac.in",
    )
    tier_2_domains = (
        "stackoverflow.com",
        "stackexchange.com",
        "github.com",
        "readthedocs.io",
        "huggingface.co",
        "pytorch.org",
        "tensorflow.org",
        "paperswithcode.com",
    )

    if domain.endswith((".edu", ".gov", ".ac.in", ".edu.in", ".int")):
        return 1, "Tier 1"
    if any(tier_domain in domain for tier_domain in tier_1_domains):
        return 1, "Tier 1"
    if any(tier_domain in domain for tier_domain in tier_2_domains):
        return 2, "Tier 2"
    if "/docs" in path or domain.startswith("docs."):
        return 1, "Tier 1"
    return 3, "Tier 3"


def source_name_from_url(url: str) -> str:
    """Create a human-readable source name from a URL."""
    if not url:
        return "Unknown Source"
    domain = urlparse(url).netloc.lower()
    return domain.replace("www.", "")


def evidence_specificity_bonus(claim: Dict[str, Any], title: str, summary: str) -> float:
    """Reward evidence that mentions the exact entity, number, or year in the claim."""
    text = normalize_text(f"{title} {summary}")
    bonus = 0.0

    for entity in claim["entities"]:
        if normalize_text(entity) in text:
            bonus += 0.12
    for number in claim["numbers"]:
        if normalize_text(number) in text:
            bonus += 0.10
    for year in claim["dates"]:
        if year in text:
            bonus += 0.08

    return bonus


def evidence_entity_alignment(claim: Dict[str, Any], evidence_text: str) -> float:
    """Measure whether claim/question entities appear in the evidence."""
    claim_entities = claim.get("entities", [])[:3]
    question_entities = claim.get("question_entities", [])[:3]
    all_entities = claim_entities + [item for item in question_entities if item not in claim_entities]
    if not all_entities:
        return 0.0
    evidence_norm = normalize_text(evidence_text)
    matched = sum(normalize_text(entity) in evidence_norm for entity in all_entities if normalize_text(entity))
    return matched / max(1, len(all_entities))


def evidence_context_alignment(claim: Dict[str, Any], evidence_text: str) -> float:
    """Measure overlap with question-aware context terms."""
    context_terms = claim.get("question_context_terms", [])[:8]
    if not context_terms:
        return 0.0
    evidence_norm = normalize_text(evidence_text)
    matched = sum(normalize_text(term) in evidence_norm for term in context_terms if normalize_text(term))
    return matched / max(1, len(context_terms))


def evidence_domain_alignment(claim: Dict[str, Any], evidence_text: str) -> float:
    """Measure whether the evidence stays in the same coarse domain."""
    claim_domains = set(claim.get("question_domains", []))
    if not claim_domains:
        return 0.0
    evidence_domains = set(detect_domains(evidence_text))
    if not evidence_domains:
        return 0.0
    return len(claim_domains & evidence_domains) / len(claim_domains)


def build_evidence_item(
    claim: Dict[str, Any],
    *,
    title: str,
    summary: str,
    url: str,
    source: str,
) -> Dict[str, Any]:
    """Build a normalized evidence record."""
    tier, tier_label = classify_source_tier(url)
    evidence_text = f"{title} {summary}"
    overlap = overlap_score(claim["claim_text"], evidence_text)
    entity_alignment = evidence_entity_alignment(claim, evidence_text)
    context_alignment = evidence_context_alignment(claim, evidence_text)
    domain_alignment = evidence_domain_alignment(claim, evidence_text)
    specificity = evidence_specificity_bonus(claim, title, summary)
    keyword_only_penalty = 0.0
    if overlap > 0 and entity_alignment == 0 and context_alignment < 0.18 and domain_alignment < 0.18:
        keyword_only_penalty = 0.22
    relevance = (
        overlap * 0.38
        + entity_alignment * 0.20
        + context_alignment * 0.16
        + domain_alignment * 0.16
        + specificity
        + (SOURCE_TIER_SCORES[tier] * 0.10)
        - keyword_only_penalty
    )
    return {
        "title": title.strip(),
        "summary": summary.strip(),
        "url": url,
        "source": source,
        "tier": tier,
        "tier_label": tier_label,
        "overlap": round(overlap, 4),
        "relevance": round(min(1.0, max(0.0, relevance)), 4),
        "entity_alignment": round(entity_alignment, 4),
        "context_alignment": round(context_alignment, 4),
        "domain_alignment": round(domain_alignment, 4),
        "filtered_as_irrelevant": False,
    }


def wikipedia_search(query: str, claim: Dict[str, Any], limit: int = 3) -> List[Dict[str, Any]]:
    """Search Wikipedia and turn summaries into evidence items."""
    payload = request_json(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "utf8": 1,
        },
    )
    if not payload:
        return []

    evidence = []
    for result in payload.get("query", {}).get("search", [])[:limit]:
        title = result.get("title")
        if not title:
            continue

        summary_payload = request_json(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(title)}"
        )
        if not summary_payload:
            continue

        summary = summary_payload.get("extract", "")
        if not summary:
            continue

        evidence.append(
            build_evidence_item(
                claim,
                title=title,
                summary=summary,
                url=summary_payload.get("content_urls", {}).get("desktop", {}).get("page", ""),
                source="Wikipedia",
            )
        )

    return evidence


def wikipedia_entity_summary(entity: str, claim: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Fetch a direct Wikipedia summary for an exact entity string when available."""
    if not entity:
        return []

    summary_payload = request_json(
        f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(entity.replace(' ', '_'))}"
    )
    if not summary_payload:
        return []

    title = summary_payload.get("title", "")
    summary = summary_payload.get("extract", "")
    url = summary_payload.get("content_urls", {}).get("desktop", {}).get("page", "")
    if not title or not summary:
        return []

    return [
        build_evidence_item(
            claim,
            title=title,
            summary=summary,
            url=url,
            source="Wikipedia",
        )
    ]


def wikidata_entity_search(entity: str, claim: Dict[str, Any], limit: int = 2) -> List[Dict[str, Any]]:
    """Search Wikidata to resolve whether a named entity exists."""
    payload = request_json(
        "https://www.wikidata.org/w/api.php",
        params={
            "action": "wbsearchentities",
            "format": "json",
            "language": "en",
            "search": entity,
            "limit": limit,
        },
    )
    if not payload:
        return []

    evidence = []
    for result in payload.get("search", [])[:limit]:
        label = result.get("label")
        description = result.get("description")
        entity_id = result.get("id")
        if not label or not description or not entity_id:
            continue

        evidence.append(
            build_evidence_item(
                claim,
                title=label,
                summary=description,
                url=f"https://www.wikidata.org/wiki/{entity_id}",
                source="Wikidata",
            )
        )
    return evidence


def arxiv_search(query: str, claim: Dict[str, Any], limit: int = 2) -> List[Dict[str, Any]]:
    """Search arXiv metadata for technical evidence."""
    xml_text = request_text(
        "http://export.arxiv.org/api/query",
        params={
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": limit,
        },
    )
    if not xml_text:
        return []

    entries = re.findall(r"<entry>(.*?)</entry>", xml_text, flags=re.DOTALL)
    evidence: List[Dict[str, Any]] = []
    for entry in entries[:limit]:
        title_match = re.search(r"<title>(.*?)</title>", entry, flags=re.DOTALL)
        summary_match = re.search(r"<summary>(.*?)</summary>", entry, flags=re.DOTALL)
        id_match = re.search(r"<id>(.*?)</id>", entry, flags=re.DOTALL)
        if not title_match or not summary_match or not id_match:
            continue

        title = re.sub(r"\s+", " ", title_match.group(1)).strip()
        summary = re.sub(r"\s+", " ", summary_match.group(1)).strip()
        url = id_match.group(1).strip()
        if not title or not summary:
            continue

        evidence.append(
            build_evidence_item(
                claim,
                title=title,
                summary=summary,
                url=url,
                source="arXiv",
            )
        )
    return evidence


def build_query_variants(question: str, claim: Dict[str, Any]) -> Dict[str, str]:
    """Generate exact, keyword, and fallback queries for retrieval."""
    context_text = f"{question} {claim['claim_text']}"
    disambiguated_claim = expand_ambiguous_terms(claim["claim_text"], context_text)
    exact_query = disambiguated_claim
    lowered_claim = normalize_text(disambiguated_claim)

    comparison_terms = [
        cue
        for cue in ["better than", "outperform", "superior", "weaker than", "vs", "compared"]
        if cue in lowered_claim
    ]
    if "Comparison" in claim.get("claim_types", []) and not comparison_terms:
        comparison_terms = ["comparison", "performance"]

    task_terms = claim.get("benchmark_terms", [])[:3]
    if "Capability/Performance" in claim.get("claim_types", []) and not task_terms:
        task_terms = ["benchmark", "performance"]

    keyword_parts: List[str] = []
    keyword_parts.extend(claim.get("entities", [])[:3])
    keyword_parts.extend(claim.get("question_entities", [])[:2])
    keyword_parts.extend(comparison_terms[:2])
    keyword_parts.extend(task_terms[:3])
    keyword_parts.extend(claim.get("question_context_terms", [])[:4])
    keyword_parts.extend(claim.get("dates", [])[:1])
    keyword_parts.extend(claim.get("numbers", [])[:2])
    keyword_parts.extend(claim.get("technical_terms", [])[:2])
    keyword_query = " ".join(dict.fromkeys(part for part in keyword_parts if part))

    fallback_parts: List[str] = []
    if claim.get("entities"):
        fallback_parts.extend(claim["entities"][:2])
    fallback_parts.extend(claim.get("question_entities", [])[:2])
    fallback_parts.extend(task_terms[:2])
    if "Comparison" in claim.get("claim_types", []):
        fallback_parts.extend(["vs", "benchmark", "comparison"])
    elif "Capability/Performance" in claim.get("claim_types", []):
        fallback_parts.extend(["benchmark", "performance"])
    elif "Definition" in claim.get("claim_types", []):
        fallback_parts.append("definition")
    fallback_parts.extend(claim.get("question_context_terms", [])[:4])
    fallback_query = " ".join(dict.fromkeys(part for part in fallback_parts if part))

    return {
        "exact": re.sub(r"\s+", " ", exact_query).strip(),
        "keyword": re.sub(r"\s+", " ", keyword_query).strip(),
        "fallback": re.sub(r"\s+", " ", fallback_query).strip(),
    }


def build_site_specific_queries(claim: Dict[str, Any]) -> List[str]:
    """Generate site-constrained queries when an official domain hint is available."""
    queries = []
    lower_entities = [normalize_text(entity) for entity in claim["entities"]]
    for key, domain in OFFICIAL_DOMAIN_HINTS.items():
        if any(key in entity for entity in lower_entities):
            queries.append(f"site:{domain} {claim['claim_text']}")
    return queries[:2]


def search_web_snippets(query: str, claim: Dict[str, Any], limit: int = 4) -> List[Dict[str, Any]]:
    """Fetch web snippets from DuckDuckGo HTML search."""
    html = request_text("https://html.duckduckgo.com/html/", params={"q": query})
    if not html:
        return []

    soup = BeautifulSoup(html, "html.parser")
    evidence = []
    for result in soup.select(".result")[:limit]:
        title_node = result.select_one(".result__title")
        snippet_node = result.select_one(".result__snippet")
        link_node = result.select_one(".result__url")

        title = title_node.get_text(" ", strip=True) if title_node else ""
        summary = snippet_node.get_text(" ", strip=True) if snippet_node else ""
        url = ""
        if link_node:
            href = link_node.get("href") or ""
            if href.startswith("//"):
                href = f"https:{href}"
            url = href

        if not title and not summary:
            continue

        evidence.append(
            build_evidence_item(
                claim,
                title=title or source_name_from_url(url),
                summary=summary or title,
                url=url,
                source=source_name_from_url(url) or "Search",
            )
        )
    return evidence


def deduplicate_evidence(evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Remove duplicate evidence items across sources."""
    deduped = []
    seen = set()
    for item in evidence:
        key = (
            normalize_text(item["title"]),
            normalize_text(item["summary"])[:200],
            item["url"],
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def retrieve_evidence(question: str, claim: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Retrieve ranked evidence for a claim."""
    evidence: List[Dict[str, Any]] = []

    query_variants = build_query_variants(question, claim)
    claim["query_rewrites"] = query_variants
    domains = set(claim.get("question_domains", []))
    use_arxiv = bool(domains & {"ai_research", "software"}) or "arxiv" in normalize_text(question)

    for entity in claim["entities"][:2]:
        evidence.extend(wikipedia_entity_summary(entity, claim))

    staged_queries = [
        query_variants["exact"],
        query_variants["keyword"],
        query_variants["fallback"],
    ]

    for idx, query in enumerate(staged_queries):
        if not query:
            continue
        if idx <= 1:
            evidence.extend(wikipedia_search(query, claim, limit=2))
        if use_arxiv and idx <= 1:
            evidence.extend(arxiv_search(query, claim, limit=2))
        evidence.extend(search_web_snippets(query, claim, limit=2 if idx == 0 else 3))

    for query in build_site_specific_queries(claim):
        evidence.extend(search_web_snippets(query, claim, limit=2))

    for entity in claim["entities"][:2]:
        evidence.extend(wikidata_entity_search(entity, claim, limit=2))

    evidence = deduplicate_evidence(evidence)
    evidence.sort(
        key=lambda item: (
            SOURCE_TIER_SCORES[item["tier"]],
            item["entity_alignment"],
            item["domain_alignment"],
            item["context_alignment"],
            item["relevance"],
        ),
        reverse=True,
    )
    if not evidence:
        return []

    strongest = evidence[0]["relevance"]
    filtered = []
    for item in evidence:
        minimum = 0.18 if claim["claim_mode"] == "Conceptual Explanation" else 0.24
        contextual_ok = item["entity_alignment"] >= 0.25 or item["context_alignment"] >= 0.22 or item["domain_alignment"] >= 0.35
        if item["relevance"] >= max(minimum, strongest * 0.42) and contextual_ok:
            filtered.append(item)

    filtered.sort(
        key=lambda item: (
            SOURCE_TIER_SCORES[item["tier"]],
            item["entity_alignment"],
            item["context_alignment"],
            item["relevance"],
        ),
        reverse=True,
    )
    return filtered[:10]


def normalized_number_tokens(values: List[str]) -> List[str]:
    """Normalize numeric strings for comparison."""
    tokens = []
    for value in values:
        normalized = normalize_text(value).replace(" ", "")
        if normalized and normalized not in tokens:
            tokens.append(normalized)
    return tokens


def extract_best_span(claim: Dict[str, Any], evidence_item: Dict[str, Any]) -> str:
    """Extract a short supporting or contradicting span from evidence."""
    candidates = [evidence_item["title"]]
    candidates.extend(split_sentences(evidence_item["summary"]))

    key_terms = [normalize_text(entity) for entity in claim["entities"][:2]]
    key_terms.extend(normalized_number_tokens(claim["numbers"][:2]))
    key_terms.extend(year for year in claim["dates"][:1])
    key_terms.extend(normalize_text(term) for term in claim["benchmark_terms"][:2])

    best_text = evidence_item["summary"][:220]
    best_score = -1.0
    for candidate in candidates:
        candidate_norm = normalize_text(candidate)
        score = overlap_score(claim["claim_text"], candidate)
        score += sum(term in candidate_norm for term in key_terms) * 0.12
        if score > best_score:
            best_score = score
            best_text = candidate.strip()
    return best_text


def comparison_support_score(claim: Dict[str, Any], evidence_text: str) -> Optional[float]:
    """Check whether comparative claims are explicitly supported."""
    if "Comparison" not in claim["claim_types"]:
        return None

    lowered = normalize_text(evidence_text)
    has_comparison_language = any(cue in lowered for cue in COMPARISON_CUES)
    entity_hits = sum(normalize_text(entity) in lowered for entity in claim["entities"][:2])
    benchmark_hits = sum(term in lowered for term in claim["benchmark_terms"][:2])
    raw = (0.45 if has_comparison_language else 0.0) + min(entity_hits * 0.25, 0.5) + min(benchmark_hits * 0.15, 0.3)
    return min(1.0, raw)


def resolve_entity_status(claim: Dict[str, Any], evidence: List[Dict[str, Any]], entity_score: Optional[float]) -> str:
    """Resolve how clearly the claim's entities were matched."""
    if not claim["entities"]:
        return "Not applicable"
    trusted_evidence = [item for item in evidence if item["tier"] <= 2]
    unresolved = unresolved_specific_entities(claim, evidence)

    if entity_score is not None and entity_score >= 0.75 and trusted_evidence:
        return "Resolved entity"
    if trusted_evidence and unresolved:
        return "Likely mismatched entity"
    if evidence and (entity_score or 0.0) >= 0.25:
        return "Unresolved but plausible"
    return "Suspicious fabricated entity"


def classify_evidence_item(
    question: str,
    claim: Dict[str, Any],
    evidence_item: Dict[str, Any],
) -> Dict[str, Any]:
    """Classify one evidence item as support, contradiction, or neutral."""
    evidence_text = f"{evidence_item['title']} {evidence_item['summary']}"
    overlap = overlap_score(claim["claim_text"], evidence_text)
    question_alignment = question_relevance_score(question, evidence_text)
    entity_score = entity_resolvability_score(claim, [evidence_item]) or 0.0
    numeric_score = numeric_support_score(claim, evidence_text)
    date_score = date_match_score(claim, evidence_text)
    attribution_score = attribution_match_score(claim, [evidence_item])
    comparison_score = comparison_support_score(claim, evidence_text)

    contradiction, contradiction_note = contradiction_signal(claim, [evidence_item])
    entity_miss_penalty = 0.0
    if claim["entities"]:
        evidence_norm = normalize_text(evidence_text)
        missing_entities = sum(
            normalize_text(entity) not in evidence_norm
            for entity in claim["entities"][:2]
            if normalize_text(entity)
        )
        entity_miss_penalty = min(0.24, missing_entities * 0.12)

    support_score = (
        overlap * 0.35
        + entity_score * 0.20
        + (numeric_score or 0.0) * 0.12
        + (date_score or 0.0) * 0.10
        + (attribution_score or 0.0) * 0.10
        + (comparison_score or 0.0) * 0.13
        + evidence_item.get("domain_alignment", 0.0) * 0.12
        + evidence_item.get("context_alignment", 0.0) * 0.10
    )
    if claim["entities"] and entity_score < 0.34:
        support_score -= 0.18
    if "Definition" in claim["claim_types"] and entity_score >= 0.75 and overlap >= 0.45:
        support_score += 0.14
    if "General Factual" in claim["claim_types"] and overlap >= 0.50 and entity_score >= 0.60:
        support_score += 0.10
    support_score += SOURCE_TIER_SCORES[evidence_item["tier"]] * 0.10
    support_score -= entity_miss_penalty

    if contradiction:
        stance = "contradiction"
    elif support_score >= (0.48 if evidence_item["tier"] <= 2 else 0.60):
        stance = "support"
    else:
        stance = "neutral"

    usefulness_label = "Not useful for this claim"
    evidence_category = "Neutral reference"
    if stance == "contradiction":
        usefulness_label = "Contradiction"
        evidence_category = "Contradiction evidence"
    elif stance == "support" and support_score >= 0.68 and overlap >= 0.45 and evidence_item["tier"] <= 2:
        usefulness_label = "Direct support"
        evidence_category = "Direct evidence"
    elif stance == "support":
        usefulness_label = "Indirect support"
        evidence_category = "Direct evidence"
    elif evidence_item["tier"] <= 2 and overlap >= 0.22 and (entity_score >= 0.34 or not claim["entities"]):
        usefulness_label = "Background context"
        evidence_category = "Background context"

    return {
        **evidence_item,
        "stance": stance,
        "support_score": round(min(1.0, support_score), 4),
        "question_alignment": round(question_alignment, 4),
        "matched_span": extract_best_span(claim, evidence_item),
        "contradiction_note": contradiction_note,
        "usefulness_label": usefulness_label,
        "evidence_category": evidence_category,
    }


def is_irrelevant_evidence(item: Dict[str, Any]) -> bool:
    """Hide obviously irrelevant retrieval hits from the main report."""
    if item["stance"] == "contradiction":
        return False
    if item["usefulness_label"] == "Not useful for this claim" and (
        item["relevance"] < 0.46
        or (
            item.get("entity_alignment", 0.0) < 0.25
            and item.get("context_alignment", 0.0) < 0.25
            and item.get("domain_alignment", 0.0) < 0.30
        )
    ):
        return True
    if (
        item.get("entity_alignment", 0.0) == 0
        and item.get("context_alignment", 0.0) < 0.18
        and item.get("domain_alignment", 0.0) < 0.20
        and item["overlap"] < 0.28
    ):
        return True
    return False


def entity_resolvability_score(claim: Dict[str, Any], evidence: List[Dict[str, Any]]) -> Optional[float]:
    """Score whether named entities can be resolved in trustworthy evidence."""
    if not claim["entities"]:
        return None

    matched = 0
    for entity in claim["entities"]:
        normalized_entity = normalize_text(entity)
        if any(normalized_entity in normalize_text(f"{item['title']} {item['summary']}") for item in evidence):
            matched += 1
    return matched / len(claim["entities"])


def unresolved_specific_entities(claim: Dict[str, Any], evidence: List[Dict[str, Any]]) -> List[str]:
    """Return specific named entities that were not resolved in the evidence."""
    unresolved = []
    for entity in claim["entities"]:
        normalized_entity = normalize_text(entity)
        if len(normalized_entity) < 4:
            continue
        if entity in GENERIC_ENTITIES:
            continue
        if not any(normalized_entity in normalize_text(f"{item['title']} {item['summary']}") for item in evidence):
            unresolved.append(entity)
    return unresolved


def numeric_support_score(claim: Dict[str, Any], evidence_text: str) -> Optional[float]:
    """Score whether explicit numbers are present in the evidence."""
    if not claim["numbers"]:
        return None

    evidence_numbers = normalized_number_tokens(extract_numbers(evidence_text))
    claim_numbers = normalized_number_tokens(claim["numbers"])
    if not claim_numbers:
        return None

    matched = sum(1 for value in claim_numbers if value in evidence_numbers)
    return matched / len(claim_numbers)


def date_match_score(claim: Dict[str, Any], evidence_text: str) -> Optional[float]:
    """Score whether explicit years are matched in evidence."""
    if not claim["dates"]:
        return None

    evidence_dates = set(extract_years(evidence_text))
    matched = sum(1 for value in claim["dates"] if value in evidence_dates)
    return matched / len(claim["dates"])


def attribution_match_score(claim: Dict[str, Any], evidence: List[Dict[str, Any]]) -> Optional[float]:
    """Score whether a subject-object attribution is visible in evidence."""
    if not claim["attribution_pairs"]:
        return None

    matched = 0
    for pair in claim["attribution_pairs"]:
        subject = normalize_text(pair["subject"])
        obj = normalize_text(pair["object"])
        if any(
            subject in normalize_text(f"{item['title']} {item['summary']}")
            and obj in normalize_text(f"{item['title']} {item['summary']}")
            for item in evidence
        ):
            matched += 1
    return matched / len(claim["attribution_pairs"])


def source_reliability_score(evidence: List[Dict[str, Any]]) -> float:
    """Score evidence trust based on the best available tier."""
    if not evidence:
        return 0.0
    return max(SOURCE_TIER_SCORES[item["tier"]] for item in evidence)


def evidence_quality_label(evidence: List[Dict[str, Any]]) -> str:
    """Convert source quality into a reviewer-friendly label."""
    if not evidence:
        return "No usable evidence"
    best = source_reliability_score(evidence)
    if best >= 0.95:
        return "High"
    if best >= 0.70:
        return "Moderate"
    return "Low"


def support_strength_label(score: float) -> str:
    """Convert claim support strength into a readable label."""
    if score >= 0.70:
        return "Strong"
    if score >= 0.50:
        return "Moderate"
    if score >= 0.25:
        return "Weak"
    return "Minimal"


def reliability_band(score: float) -> str:
    """Map numeric reliability to a broad confidence band."""
    if score >= 80:
        return "Very High"
    if score >= 60:
        return "High"
    if score >= 35:
        return "Medium"
    if score >= 15:
        return "Low"
    return "Very Low"


def entity_resolution_message(entity_status: str, claim: Dict[str, Any]) -> str:
    """Explain entity resolution consistently across the report."""
    if not claim["entities"]:
        return "This claim does not depend on a named entity."
    target = strip_leading_article(claim["entities"][0])
    if entity_status == "Resolved entity":
        return f"The named entity `{target}` matched higher-trust evidence."
    if entity_status == "Likely mismatched entity":
        return (
            f"The exact model or system name `{target}` was not found in trusted sources. "
            "Retrieved evidence points to broader related entities instead."
        )
    if entity_status == "Unresolved but plausible":
        return (
            f"The entity `{target}` was not resolved exactly, but the retrieved evidence suggests a nearby or plausible match."
        )
    if entity_status == "Suspicious fabricated entity":
        return (
            f"The exact entity `{target}` was not found in trusted sources, and the available evidence did not surface a strong plausible match."
        )
    return "No entity-resolution issue was detected."


def detect_drift_reason(question: str, claim: Dict[str, Any], signals: Dict[str, Optional[float]]) -> Optional[str]:
    """Explain why a claim drifted from the original question."""
    lowered = normalize_text(claim["claim_text"])
    if claim.get("extraction_method") == "reconstructed_from_question":
        return None
    shared_entities = entity_overlap_score(question, claim["claim_text"])
    shared_years = bool(set(extract_years(question)) & set(claim["dates"]))
    if claim.get("claim_role") == "core" and signals["question_relevance"] >= 0.08:
        return None
    if signals["question_relevance"] < 0.18 and shared_entities < 0.5 and not shared_years:
        return "off_topic"
    if is_speculative_claim(claim["claim_text"]):
        return "broadened"
    if "Attribution" in claim["claim_types"] and signals["question_relevance"] >= 0.22:
        return None
    if "Definition" in claim["claim_types"] and signals["question_relevance"] >= 0.22:
        return None
    question_terms = set(tokenize(question))
    claim_terms = set(tokenize(claim["claim_text"]))
    extra_terms = claim_terms - question_terms
    if claim.get("claim_role") == "peripheral" and signals["question_relevance"] >= 0.22:
        return "extra_context"
    if signals["question_relevance"] < 0.24 and len(extra_terms) >= max(4, len(claim_terms) // 2):
        return "broadened"
    if "Comparison" in claim["claim_types"] and not any(term in normalize_text(question) for term in {"better", "vs", "compared"}):
        return "broadened"
    return None


def freshness_status(question: str, claim: Dict[str, Any], evidence: List[Dict[str, Any]]) -> Optional[str]:
    """Tag freshness-sensitive claims that may become outdated."""
    question_norm = normalize_text(question)
    question_fresh = any(re.search(rf"\b{re.escape(cue)}\b", question_norm) for cue in FRESHNESS_CUES)
    if not (claim.get("freshness_sensitive") or question_fresh):
        return None
    if claim["dates"]:
        return None
    if any(item["tier"] <= 2 for item in evidence):
        return "Possibly outdated"
    return "Possibly outdated"


def contradiction_signal(claim: Dict[str, Any], evidence: List[Dict[str, Any]]) -> Tuple[bool, Optional[str]]:
    """Detect cautious contradiction signals for years or numbers."""
    trusted = [item for item in evidence if item["tier"] <= 2]
    if not trusted:
        return False, None

    best = trusted[0]
    evidence_text = f"{best['title']} {best['summary']}"

    if claim["dates"]:
        evidence_years = set(extract_years(evidence_text))
        claim_years = set(claim["dates"])
        if evidence_years and claim_years.isdisjoint(evidence_years) and best["overlap"] >= 0.45:
            return True, (
                f"Trusted evidence mentions {', '.join(sorted(evidence_years))} "
                f"instead of {', '.join(sorted(claim_years))}."
            )

    if claim["numbers"]:
        claim_numbers = set(normalized_number_tokens(claim["numbers"]))
        evidence_numbers = set(normalized_number_tokens(extract_numbers(evidence_text)))
        if evidence_numbers and claim_numbers.isdisjoint(evidence_numbers) and best["overlap"] >= 0.55:
            return True, "Trusted evidence contains conflicting numeric details."

    return False, None


def detect_pattern_flags(
    question: str,
    claim: Dict[str, Any],
    evidence: List[Dict[str, Any]],
    signals: Dict[str, float],
) -> List[str]:
    """Convert verification signals into forensic hallucination patterns."""
    flags = []
    evidence_text = " ".join(item["summary"] for item in evidence)
    is_conceptual = claim["claim_mode"] == "Conceptual Explanation"

    entity_status = signals.get("entity_status")
    if claim["entities"] and entity_status in {"Unresolved but plausible", "Likely mismatched entity", "Suspicious fabricated entity"}:
        flags.append("Entity unclear")
    if claim["entities"] and entity_status == "Suspicious fabricated entity" and not is_conceptual:
        flags.append("Suspicious fabricated entity")

    numeric_score = signals.get("numeric_support")
    if claim["numbers"] and numeric_score is not None and numeric_score < 0.5:
        flags.append("Unsupported numbers")

    overlap_threshold = 0.28 if is_conceptual else 0.34
    if signals["evidence_overlap"] < overlap_threshold and evidence:
        flags.append("Weak evidence overlap")

    technical_terms = claim["technical_terms"]
    if technical_terms and not all(term.lower() in normalize_text(evidence_text) for term in technical_terms):
        if signals["evidence_overlap"] < (0.55 if is_conceptual else 0.65):
            flags.append("Unsupported technical specificity")

    drift_reason = detect_drift_reason(question, claim, signals)
    if drift_reason:
        flags.append(f"Claim drift: {drift_reason}")

    freshness = freshness_status(question, claim, evidence)
    if freshness:
        flags.append(freshness)

    return list(dict.fromkeys(flags))


def build_explanation(
    question: str,
    claim: Dict[str, Any],
    verdict: str,
    evidence: List[Dict[str, Any]],
    pattern_flags: List[str],
    contradiction_note: Optional[str],
    drift_reason: Optional[str],
    entity_status: str,
) -> str:
    """Generate evidence-grounded explanations using conservative templates."""
    checked_sources = sorted({item["source"] for item in evidence[:4]}) or ["trusted sources"]
    question_short = question.strip()
    claim_short = claim["claim_text"].strip()

    if contradiction_note:
        return (
            f"The question asks: '{question_short}'. This claim says: '{claim_short}'. "
            f"Trusted evidence disagrees with that claim. {contradiction_note} "
            f"Checked sources: {', '.join(checked_sources)}."
        )

    if verdict == "Contradicted":
        return (
            f"The question asks: '{question_short}'. This claim says: '{claim_short}'. "
            "Trusted evidence conflicts with a core detail, so it was marked contradicted."
        )

    if verdict == "Entity Unclear" and claim["entities"]:
        target = claim["entities"][0]
        return (
            f"The question asks: '{question_short}'. This claim relies on the named entity '{target}'. "
            "That exact name was not found cleanly in trusted sources, and the retrieved evidence appears to refer to broader related entities, models, or tasks instead."
        )

    if "Unsupported numbers" in pattern_flags and claim["numbers"]:
        return (
            f"The question asks: '{question_short}'. This claim says: '{claim_short}'. "
            f"It includes exact numeric detail ({', '.join(claim['numbers'])}), but that exact number was not verified in the retrieved evidence."
        )

    if "Unsupported technical specificity" in pattern_flags and claim["technical_terms"]:
        return (
            f"The question asks: '{question_short}'. This claim adds technical details ({', '.join(claim['technical_terms'])}), "
            "but the available evidence does not directly tie those details to the specific claim."
        )

    if verdict == "Broadened beyond question":
        return (
            f"The question asks: '{question_short}'. This claim says: '{claim_short}'. "
            "It goes beyond the original question and adds broader or more speculative detail than the evidence directly supports."
        )

    if verdict == "Indirectly related":
        return (
            f"The question asks: '{question_short}'. This claim says: '{claim_short}'. "
            "It stays somewhat related to the topic, but it does not directly answer or verify the specific question."
        )

    if drift_reason == "extra_context":
        return (
            f"The question asks: '{question_short}'. This claim says: '{claim_short}'. "
            "It adds extra context around the main answer. That context was not directly verified, but it is less important than the core answer claim."
        )

    if drift_reason:
        return (
            f"The question asks: '{question_short}'. This claim says: '{claim_short}'. "
            f"It drifts through {drift_reason}, so the evidence does not directly verify it."
        )

    if "Weak evidence overlap" in pattern_flags:
        return (
            f"The question asks: '{question_short}'. This claim says: '{claim_short}'. "
            "Related evidence was found, but it discusses the topic only generally and does not directly confirm this exact claim."
        )

    if claim["claim_mode"] == "Conceptual Explanation":
        return (
            f"The question asks: '{question_short}'. This claim says: '{claim_short}'. "
            "It is more explanatory than factual, so it is scored more softly and the evidence is treated as broader context."
        )

    if verdict == "Supported":
        return (
            f"The question asks: '{question_short}'. This claim says: '{claim_short}'. "
            "Trusted evidence directly supports its core elements."
        )

    if verdict == "Partially Supported":
        return (
            f"The question asks: '{question_short}'. This claim says: '{claim_short}'. "
            "The main idea is supported, but some specific details remain weaker or incomplete."
        )

    if verdict == "Insufficient Evidence":
        return (
            f"The question asks: '{question_short}'. This claim says: '{claim_short}'. "
            "No reliable evidence was found that directly verifies it. This does not automatically make the claim false."
        )

    if verdict == "Off-topic":
        return (
            f"The question asks: '{question_short}'. This claim says: '{claim_short}'. "
            "It does not stay close enough to the original question, so it was marked off-topic."
        )

    return "The system could not verify this claim reliably with the available evidence."


def calculate_claim_score(signals: Dict[str, Optional[float]], pattern_flags: List[str], contradiction: bool) -> float:
    """Combine interpretable sub-signals into a claim-level confidence score."""
    weighted_sum = 0.0
    total_weight = 0.0
    for key, weight in CLAIM_WEIGHTS.items():
        value = signals.get(key)
        if value is None:
            continue
        weighted_sum += value * weight
        total_weight += weight

    base_score = weighted_sum / total_weight if total_weight else 0.0
    penalty = 0.0
    if contradiction:
        penalty += 0.45
    if "Suspicious fabricated entity" in pattern_flags:
        penalty += 0.18
    if "Entity unclear" in pattern_flags:
        penalty += 0.10
    if "Unsupported numbers" in pattern_flags:
        penalty += 0.22
    if any(flag.startswith("Claim drift") for flag in pattern_flags):
        penalty += 0.10
    if "Unsupported technical specificity" in pattern_flags:
        penalty += 0.10
    if "Possibly outdated" in pattern_flags:
        penalty += 0.05

    return max(0.0, min(1.0, base_score - penalty))


def adjust_claim_score_for_mode(claim: Dict[str, Any], score: float) -> float:
    """Score conceptual explanation claims more softly than exact factual claims."""
    if claim["claim_mode"] == "Conceptual Explanation":
        return min(1.0, max(0.20, (score * 0.75) + 0.15))
    return score


def decide_verdict(
    claim: Dict[str, Any],
    evidence: List[Dict[str, Any]],
    signals: Dict[str, Optional[float]],
    contradiction: bool,
    support_evidence: List[Dict[str, Any]],
    contradiction_evidence: List[Dict[str, Any]],
    entity_status: str,
    drift_reason: Optional[str],
    retrieval_failed: bool,
) -> str:
    """Assign a verdict label based on evidence support and coverage."""
    support_strength = signals.get("support_strength", 0.0) or 0.0
    source_quality = signals.get("source_reliability", 0.0) or 0.0
    relevance = signals.get("question_relevance", 0.0) or 0.0

    if contradiction or contradiction_evidence:
        return "Contradicted"

    if retrieval_failed and not evidence:
        if claim["entities"]:
            return "Entity Unclear"
        return "Cannot verify reliably"

    if drift_reason == "off_topic" and relevance < 0.16:
        return "Off-topic"
    if drift_reason == "off_topic":
        return "Indirectly related"
    if drift_reason == "broadened":
        return "Broadened beyond question"
    if drift_reason == "extra_context" and claim.get("claim_role") == "peripheral":
        if support_strength >= 0.42 and support_evidence:
            return "Partially Supported"
        return "Indirectly related"

    if not evidence:
        if claim["entities"]:
            return "Entity Unclear"
        return "Insufficient Evidence"

    if entity_status in {"Likely mismatched entity", "Unresolved but plausible", "Suspicious fabricated entity"} and support_strength < 0.50:
        return "Entity Unclear"

    strong_grounding = (
        (signals.get("entity_resolvability") or 0.0) >= 0.75
        or (signals.get("attribution_match") or 0.0) >= 0.75
        or (signals.get("date_match") or 0.0) >= 0.75
    )
    if support_strength >= 0.55 and source_quality >= 0.70 and strong_grounding:
        return "Supported"
    if support_strength >= 0.45 and support_evidence:
        return "Partially Supported"
    return "Insufficient Evidence"


def verify_claim(question: str, claim: Dict[str, Any]) -> Dict[str, Any]:
    """Verify a single claim against retrieved evidence."""
    evidence_candidates = retrieve_evidence(question, claim)
    classified_candidates = [classify_evidence_item(question, claim, item) for item in evidence_candidates]
    filtered_irrelevant = [item for item in classified_candidates if is_irrelevant_evidence(item)]
    classified_evidence = [item for item in classified_candidates if item not in filtered_irrelevant]

    classified_evidence.sort(
        key=lambda item: (
            2 if item["stance"] == "support" else 1 if item["stance"] == "contradiction" else 0,
            SOURCE_TIER_SCORES[item["tier"]],
            item["support_score"],
            item["relevance"],
        ),
        reverse=True,
    )

    retrieval_failed = bool(evidence_candidates) and not classified_evidence
    evidence_text = " ".join(item["summary"] for item in classified_evidence)
    support_evidence = [item for item in classified_evidence if item["stance"] == "support"]
    contradiction_evidence = [item for item in classified_evidence if item["stance"] == "contradiction"]
    context_evidence = [
        item for item in classified_evidence
        if item["evidence_category"] == "Background context" and item.get("usefulness_label") != "Not useful for this claim"
    ]
    neutral_evidence = [
        item for item in classified_evidence
        if item["evidence_category"] == "Neutral reference" and item.get("usefulness_label") != "Not useful for this claim"
    ]
    contradiction, contradiction_note = contradiction_signal(claim, classified_evidence)

    entity_score = entity_resolvability_score(claim, classified_evidence)
    entity_status = resolve_entity_status(claim, classified_evidence, entity_score)
    support_strength = max((item["support_score"] for item in support_evidence), default=0.0)
    drift_reason = detect_drift_reason(
        question,
        claim,
        {
            "question_relevance": question_relevance_score(question, claim["claim_text"]),
        },
    )

    signals: Dict[str, Optional[float]] = {
        "support_strength": support_strength,
        "entity_resolvability": entity_score,
        "source_reliability": source_reliability_score(classified_evidence),
        "evidence_overlap": max((item["overlap"] for item in classified_evidence), default=0.0),
        "numeric_support": numeric_support_score(claim, evidence_text),
        "date_match": date_match_score(claim, evidence_text),
        "attribution_match": attribution_match_score(claim, classified_evidence),
        "question_relevance": question_relevance_score(question, claim["claim_text"]),
        "entity_status": entity_status,
        "comparison_support": max((item["support_score"] for item in support_evidence), default=0.0) if "Comparison" in claim["claim_types"] else None,
    }

    pattern_flags = detect_pattern_flags(question, claim, classified_evidence, signals)
    claim_score = calculate_claim_score(signals, pattern_flags, contradiction or bool(contradiction_evidence))
    claim_score = adjust_claim_score_for_mode(claim, claim_score)
    if classified_evidence and claim_score < 0.05:
        claim_score = 0.05
    verdict = decide_verdict(
        claim,
        classified_evidence,
        signals,
        contradiction,
        support_evidence,
        contradiction_evidence,
        entity_status,
        drift_reason,
        retrieval_failed,
    )
    if retrieval_failed and claim_score < 0.18:
        claim_score = 0.18
    explanation = build_explanation(
        question,
        claim,
        verdict,
        classified_evidence,
        pattern_flags,
        contradiction_note,
        drift_reason,
        entity_status,
    )

    score_why = (
        f"Score combines support strength ({support_strength * 100:.0f}%), source quality "
        f"({signals['source_reliability'] * 100:.0f}%), question relevance ({signals['question_relevance'] * 100:.0f}%), "
        f"and claim importance. Tier 3 evidence is discounted heavily."
    )
    if retrieval_failed:
        score_why += " Retrieval quality was weak, so the system stayed conservative."

    return {
        **claim,
        "priority": round(claim_priority(claim), 2),
        "verdict": verdict,
        "claim_confidence": round(claim_score * 100, 2),
        "confidence_band": reliability_band(claim_score * 100),
        "pattern_flags": pattern_flags,
        "drift_reason": drift_reason,
        "entity_resolution": entity_status,
        "entity_resolution_explained": entity_resolution_message(entity_status, claim),
        "source_quality": evidence_quality_label(classified_evidence),
        "claim_support_strength": support_strength_label(support_strength),
        "direct_evidence_found": bool(
            any(item["usefulness_label"] in {"Direct support", "Contradiction"} for item in classified_evidence)
        ),
        "retrieval_failed": retrieval_failed,
        "filtered_irrelevant_count": len(filtered_irrelevant),
        "filtered_irrelevant": filtered_irrelevant[:4],
        "signals": {
            key: None if value is None or isinstance(value, str) else round(value * 100, 2)
            for key, value in signals.items()
        },
        "score_why": score_why,
        "verification_summary": explanation,
        "detailed_explanation": explanation,
        "main_reason": primary_reason_for_claim(
            {
                "verdict": verdict,
                "pattern_flags": pattern_flags,
            }
        ),
        "evidence": classified_evidence[:6],
        "direct_evidence": support_evidence[:6],
        "background_evidence": context_evidence[:6],
        "contradicting_evidence": contradiction_evidence[:6],
        "neutral_evidence": neutral_evidence[:6],
        "supporting_evidence": support_evidence[:6],
        "explanation": explanation,
        "freshness_tag": freshness_status(question, claim, classified_evidence),
    }


def report_severity(claim_report: Dict[str, Any]) -> float:
    """Rank claims by how strongly they contribute to a suspicious answer."""
    suspiciousness = 100 - claim_report["claim_confidence"]
    verdict_penalty = (1.0 - VERDICT_STRENGTH[claim_report["verdict"]]) * 35
    pattern_penalty = len(claim_report["pattern_flags"]) * 8
    priority_bonus = claim_report["priority"] * 6
    factual_bonus = 8 if claim_report["claim_mode"] == "Factual Verification" else 0
    contradiction_bonus = 12 if claim_report["verdict"] == "Contradicted" else 0
    return suspiciousness + verdict_penalty + pattern_penalty + priority_bonus + factual_bonus + contradiction_bonus


def select_top_claims(claim_reports: List[Dict[str, Any]], overall_verdict: str) -> List[Dict[str, Any]]:
    """Keep only the most important high-signal claims for the final report."""
    if overall_verdict in {"Supported", "Partially Supported"}:
        ordered_claims = sorted(
            claim_reports,
            key=lambda claim: (
                1 if claim.get("claim_role") == "core" else 0,
                1 if claim["verdict"] in {"Supported", "Partially Supported"} else 0,
                claim["priority"],
                claim["claim_confidence"],
            ),
            reverse=True,
        )
    else:
        ordered_claims = claim_reports

    selected: List[Dict[str, Any]] = []
    conceptual_count = 0

    for claim in ordered_claims:
        if len(selected) >= MAX_REPORT_CLAIMS:
            break
        if any(overlap_score(claim["claim_text"], kept["claim_text"]) >= 0.68 for kept in selected):
            continue
        if claim["claim_mode"] == "Conceptual Explanation":
            if conceptual_count >= MAX_CONCEPTUAL_REPORT_CLAIMS:
                continue
            conceptual_count += 1
        selected.append(claim)

    return selected


def summarize_overall_reasons(claim_reports: List[Dict[str, Any]]) -> List[str]:
    """Summarize the main reasons the answer was flagged."""
    counts: Dict[str, int] = {}
    for claim in claim_reports:
        if claim["verdict"] == "Contradicted":
            counts["Contradicting evidence"] = counts.get("Contradicting evidence", 0) + 1
        elif claim["verdict"] == "Entity Unclear":
            counts["Entity resolution remained unclear"] = counts.get("Entity resolution remained unclear", 0) + 1
        elif claim["verdict"] == "Broadened beyond question":
            counts["Broadened beyond question"] = counts.get("Broadened beyond question", 0) + 1
        elif claim["verdict"] == "Indirectly related":
            counts["Indirectly related"] = counts.get("Indirectly related", 0) + 1
        elif claim["verdict"] == "Off-topic":
            counts["Off-topic claim"] = counts.get("Off-topic claim", 0) + 1
        for flag in claim["pattern_flags"]:
            counts[flag] = counts.get(flag, 0) + 1

    reasons = []
    for flag, count in sorted(counts.items(), key=lambda item: item[1], reverse=True):
        reasons.append(f"{flag} detected in {count} claim(s)")
    return reasons[:4]


def supported_answer_reasons(core_claims: List[Dict[str, Any]], peripheral_claims: List[Dict[str, Any]]) -> List[str]:
    """Create less misleading summary reasons when the core answer is supported."""
    reasons: List[str] = []
    if core_claims and all(claim["verdict"] == "Supported" for claim in core_claims):
        reasons.append("Core answer claims were supported by the retrieved evidence.")
    elif core_claims and all(claim["verdict"] in {"Supported", "Partially Supported"} for claim in core_claims):
        reasons.append("Core answer claims were mostly supported, but some details remained weaker.")

    peripheral_with_context = [
        claim for claim in peripheral_claims
        if claim["verdict"] in {"Broadened beyond question", "Indirectly related", "Off-topic"}
    ]
    if peripheral_with_context:
        reasons.append("Some extra context went beyond what was directly verified.")

    if any(claim.get("retrieval_failed") for claim in peripheral_claims):
        reasons.append("Some side details had weak or failed retrieval coverage.")

    return reasons[:3]


def compute_verdict_confidence(claim_reports: List[Dict[str, Any]], retrieval_coverage: float) -> Tuple[float, str]:
    """Estimate how confident the system should be in its own final verdict."""
    if not claim_reports:
        return 20.0, "Low"

    average_tier_strength = 0.0
    average_claim_confidence = sum(claim["claim_confidence"] for claim in claim_reports) / len(claim_reports)
    for claim in claim_reports:
        if claim["evidence"]:
            average_tier_strength += max(
                SOURCE_TIER_SCORES[item["tier"]]
                for item in claim["evidence"]
                if item["overlap"] >= 0.25
            ) if any(item["overlap"] >= 0.25 for item in claim["evidence"]) else 0.0
    average_tier_strength = average_tier_strength / len(claim_reports)

    confidence = min(
        100.0,
        (retrieval_coverage * 0.45)
        + (average_tier_strength * 100 * 0.30)
        + (average_claim_confidence * 0.25),
    )
    if confidence >= 75:
        label = "High"
    elif confidence >= 50:
        label = "Medium"
    else:
        label = "Low"
    return round(confidence, 2), label


def primary_reason_for_claim(claim_report: Dict[str, Any]) -> str:
    """Return the main reason for the claim verdict in plain language."""
    if claim_report["verdict"] == "Contradicted":
        return "Conflicting evidence"
    if claim_report["verdict"] == "Entity Unclear":
        return "Entity not matched cleanly"
    if claim_report["verdict"] == "Broadened beyond question":
        return "Broader than the question"
    if claim_report["verdict"] == "Indirectly related":
        return "Only indirectly related"
    if claim_report["verdict"] == "Off-topic":
        return "Not answering the question"
    for flag in claim_report["pattern_flags"]:
        if flag == "Unsupported numbers":
            return "Exact numbers not verified"
        if flag == "Weak evidence overlap":
            return "Only weakly matched evidence"
        if flag == "Suspicious fabricated entity":
            return "Suspicious entity"
        if flag == "Entity unclear":
            return "Entity remains unclear"
        if flag.startswith("Claim drift"):
            cleaned = flag.replace("Claim drift: ", "").replace("_", " ").strip()
            return cleaned.capitalize()
    return claim_report["verdict"]


def display_verdict_for_claim(claim_report: Dict[str, Any], overall_verdict: str) -> str:
    """Use softer display wording for peripheral context in otherwise supported answers."""
    if overall_verdict in {"Supported", "Partially Supported"} and claim_report.get("claim_role") == "peripheral":
        if claim_report["verdict"] in {"Broadened beyond question", "Indirectly related", "Off-topic"}:
            return "Additional context"
    return claim_report["verdict"]


def display_main_reason_for_claim(claim_report: Dict[str, Any], overall_verdict: str) -> str:
    """Use softer plain-language reasons for harmless peripheral context."""
    if overall_verdict in {"Supported", "Partially Supported"} and claim_report.get("claim_role") == "peripheral":
        if claim_report["verdict"] in {"Broadened beyond question", "Indirectly related", "Off-topic"}:
            return "Additional context"
    return claim_report["main_reason"]


def sort_claim_summaries(claim_reports: List[Dict[str, Any]], overall_verdict: str) -> List[Dict[str, Any]]:
    """Present summary rows in a more intuitive order for supported answers."""
    if overall_verdict in {"Supported", "Partially Supported"}:
        return sorted(
            claim_reports,
            key=lambda claim: (
                1 if claim.get("claim_role") == "core" else 0,
                1 if claim.get("ui_verdict", claim["verdict"]) == "Supported" else 0,
                claim["priority"],
                claim["claim_confidence"],
            ),
            reverse=True,
        )
    return claim_reports


def build_audit_takeaway(claim_reports: List[Dict[str, Any]], overall_verdict: str) -> List[str]:
    """Generate a short human-readable takeaway for the final verdict."""
    takeaway: List[str] = []
    if not claim_reports:
        return ["No meaningful claims could be extracted from the answer."]

    if any(claim["verdict"] == "Contradicted" for claim in claim_reports):
        takeaway.append("At least one core claim conflicts with stronger evidence.")
    core_claims = [claim for claim in claim_reports if claim.get("claim_role") == "core"]
    peripheral_claims = [claim for claim in claim_reports if claim.get("claim_role") == "peripheral"]
    core_supported = core_claims and all(claim["verdict"] in {"Supported", "Partially Supported"} for claim in core_claims)
    if core_claims and all(claim["verdict"] in {"Supported", "Partially Supported"} for claim in core_claims):
        if any(claim["verdict"] in {"Broadened beyond question", "Indirectly related", "Off-topic"} for claim in peripheral_claims):
            takeaway.append("The direct answer appears supported, but some extra context goes beyond what was directly verified.")
    if any(claim["verdict"] == "Entity Unclear" for claim in claim_reports):
        takeaway.append("A key named entity could not be matched cleanly in trusted sources.")
    if any("Unsupported numbers" in claim["pattern_flags"] for claim in claim_reports):
        takeaway.append("Specific numbers or benchmark details were not verified.")
    if any(claim["verdict"] in {"Broadened beyond question", "Indirectly related", "Off-topic"} for claim in claim_reports) and not core_supported:
        takeaway.append("Parts of the answer move beyond the original question instead of directly verifying it.")
    if any("Weak evidence overlap" in claim["pattern_flags"] for claim in claim_reports):
        takeaway.append("Retrieved evidence was related, but often too general to confirm the exact claim.")

    if not takeaway:
        if overall_verdict == "Supported":
            takeaway.append("The main claim was supported by higher-trust evidence.")
        else:
            takeaway.append("The available evidence was not strong enough to verify the answer reliably.")

    return takeaway[:4]


def build_final_verdict_sentence(overall_verdict: str, audit_takeaway: List[str]) -> str:
    """Create a plain-language one-line interpretation under the final verdict."""
    main_reason = audit_takeaway[0].rstrip(".") if audit_takeaway else "the evidence remained limited"
    if overall_verdict == "Supported":
        if any("extra context" in item.lower() for item in audit_takeaway):
            return "The main answer looks trustworthy, though some extra context went beyond what was directly verified."
        return "The answer looks trustworthy because the main claim matched stronger evidence."
    if overall_verdict == "Partially Supported":
        if any("extra context" in item.lower() for item in audit_takeaway):
            return "The core answer looks supported, but some added context was broader than the directly verified evidence."
        return f"The answer is only partially verified because {main_reason.lower()}."
    if overall_verdict == "Contradicted":
        return f"The answer should not be trusted because {main_reason.lower()}."
    if overall_verdict == "Entity Unclear":
        return f"The answer remains uncertain because {main_reason.lower()}."
    if overall_verdict == "Cannot verify reliably":
        return f"The answer could not be verified reliably because {main_reason.lower()}."
    return f"The answer was not verified reliably because {main_reason.lower()}."


def build_trustworthy_signals(claim_reports: List[Dict[str, Any]]) -> List[str]:
    """Surface the parts of the original answer that have some trustworthy backing."""
    trusted: List[str] = []
    for claim in claim_reports:
        if claim["verdict"] == "Supported":
            trusted.append(f"Supported: {claim['claim_text']}")
        elif claim["verdict"] == "Partially Supported":
            trusted.append(f"Partially supported: {claim['claim_text']}")
        elif claim["verdict"] in {"Broadened beyond question", "Indirectly related"} and (claim["signals"].get("support_strength") or 0) >= 40:
            trusted.append(f"Supported only at a broader level: {claim['claim_text']}")
    deduped: List[str] = []
    seen = set()
    for item in trusted:
        key = normalize_text(item)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped[:4]


def verify_answer(question: str, ai_answer: str) -> Dict[str, Any]:
    """Run the end-to-end hallucination verification pipeline."""
    claims = extract_claims(question, ai_answer)
    claim_reports = [verify_claim(question, claim) for claim in claims]
    claim_reports.sort(key=lambda item: report_severity(item), reverse=True)

    if not claim_reports:
        reconstructed = bool(is_short_factual_answer(ai_answer) and reconstruct_claim_from_question(question, ai_answer))
        return {
            "question": question,
            "ai_answer": ai_answer,
            "claims": [],
            "claim_summaries": [],
            "reliability_score": 20.0,
            "reliability_band": "Very Low",
            "overall_verdict": "Cannot verify reliably",
            "final_verdict_sentence": "The answer could not be verified reliably because no meaningful claims were extracted.",
            "verdict_confidence": 20.0,
            "verdict_confidence_label": "Low",
            "retrieval_coverage": 0.0,
            "overall_reasons": ["No verifiable claims were extracted from the answer."],
            "audit_takeaway": [
                "The answer did not provide enough clear factual content for the verifier to check."
            ],
            "trusted_signals": [],
            "score_why": "No score could be computed because no meaningful claims were extracted.",
            "short_answer_reconstruction_used": reconstructed,
        }

    weighted_sum = 0.0
    total_weight = 0.0
    claims_with_trusted_evidence = 0
    core_claims = [claim for claim in claim_reports if claim.get("claim_role") == "core"]
    peripheral_claims = [claim for claim in claim_reports if claim.get("claim_role") == "peripheral"]
    for claim in claim_reports:
        weight = claim["priority"]
        weighted_sum += claim["claim_confidence"] * weight
        total_weight += weight
        if any(item["tier"] <= 2 and item["overlap"] >= 0.28 for item in claim["evidence"]):
            claims_with_trusted_evidence += 1

    reliability_score = weighted_sum / total_weight if total_weight else 0.0
    retrieval_coverage = (claims_with_trusted_evidence / len(claim_reports)) * 100

    unsupported_entity_claims = sum(
        any(flag in claim["pattern_flags"] for flag in {"Entity unclear", "Suspicious fabricated entity"})
        for claim in claim_reports
    )
    unsupported_numeric_claims = sum("Unsupported numbers" in claim["pattern_flags"] for claim in claim_reports)
    contradicted_claims = sum(claim["verdict"] == "Contradicted" for claim in claim_reports)
    off_topic_claims = sum(claim["verdict"] == "Off-topic" for claim in claim_reports)
    broadened_claims = sum(claim["verdict"] == "Broadened beyond question" for claim in claim_reports)
    indirect_claims = sum(claim["verdict"] == "Indirectly related" for claim in claim_reports)
    core_off_topic_claims = sum(claim["verdict"] == "Off-topic" for claim in core_claims)
    core_broadened_claims = sum(claim["verdict"] == "Broadened beyond question" for claim in core_claims)
    core_indirect_claims = sum(claim["verdict"] == "Indirectly related" for claim in core_claims)
    core_unsupported_entities = sum(
        any(flag in claim["pattern_flags"] for flag in {"Entity unclear", "Suspicious fabricated entity"})
        for claim in core_claims
    )
    core_unsupported_numbers = sum("Unsupported numbers" in claim["pattern_flags"] for claim in core_claims)
    peripheral_drift_claims = sum(
        claim["verdict"] in {"Broadened beyond question", "Indirectly related", "Off-topic"}
        for claim in peripheral_claims
    )

    reliability_score -= core_unsupported_entities * 7
    reliability_score -= unsupported_numeric_claims * 4
    reliability_score -= contradicted_claims * 12
    reliability_score -= core_off_topic_claims * 2
    reliability_score -= core_broadened_claims * 1.5
    reliability_score -= core_indirect_claims * 1.0
    core_fully_supported = bool(core_claims) and all(claim["verdict"] == "Supported" for claim in core_claims)
    core_mostly_supported = bool(core_claims) and all(claim["verdict"] in {"Supported", "Partially Supported"} for claim in core_claims)
    core_retrieval_stable = bool(core_claims) and not any(claim.get("retrieval_failed") for claim in core_claims)
    peripheral_only_context = bool(peripheral_claims) and all(
        claim["verdict"] in {"Broadened beyond question", "Indirectly related", "Off-topic", "Insufficient Evidence"}
        for claim in peripheral_claims
    )
    only_peripheral_issues = (
        contradicted_claims == 0
        and core_unsupported_entities == 0
        and core_unsupported_numbers == 0
        and peripheral_drift_claims > 0
    )
    if core_fully_supported and core_retrieval_stable and peripheral_only_context and only_peripheral_issues:
        reliability_score = max(reliability_score, 94.0)
    elif core_fully_supported and only_peripheral_issues:
        reliability_score = max(reliability_score, 91.0)
    elif core_mostly_supported and only_peripheral_issues:
        reliability_score = max(reliability_score, 82.0)
    elif core_claims and core_mostly_supported and peripheral_drift_claims:
        reliability_score = max(reliability_score, 70.0 if core_fully_supported else 62.0)
    reliability_score = max(0.0, min(100.0, reliability_score))
    if reliability_score < 5 and any(claim["evidence"] for claim in claim_reports):
        reliability_score = 5.0

    supported_claims = sum(claim["verdict"] == "Supported" for claim in claim_reports)
    partial_claims = sum(claim["verdict"] == "Partially Supported" for claim in claim_reports)
    unclear_claims = sum(claim["verdict"] == "Entity Unclear" for claim in claim_reports)
    core_supported = sum(claim["verdict"] == "Supported" for claim in core_claims)
    core_partial = sum(claim["verdict"] == "Partially Supported" for claim in core_claims)
    core_contradicted = sum(claim["verdict"] == "Contradicted" for claim in core_claims)
    off_topic_ratio = off_topic_claims / len(claim_reports)
    broadened_ratio = broadened_claims / len(claim_reports)
    indirect_ratio = indirect_claims / len(claim_reports)

    if core_contradicted >= 1 and reliability_score < 45:
        overall_verdict = "Contradicted"
    elif core_claims and (core_supported + core_partial) >= max(1, len(core_claims)) and core_contradicted == 0:
        if core_supported >= max(1, len(core_claims)):
            overall_verdict = "Supported"
        else:
            overall_verdict = "Partially Supported"
    elif off_topic_ratio >= 0.6 and unsupported_entity_claims == 0 and unsupported_numeric_claims == 0 and reliability_score < 55:
        overall_verdict = "Off-topic"
    elif broadened_ratio >= 0.5 and reliability_score < 55:
        overall_verdict = "Broadened beyond question"
    elif indirect_ratio >= 0.5 and reliability_score < 55:
        overall_verdict = "Indirectly related"
    elif unclear_claims >= max(1, len(claim_reports) // 2) and retrieval_coverage < 50:
        overall_verdict = "Entity Unclear"
    elif retrieval_coverage < 25 and reliability_score < 55:
        overall_verdict = "Cannot verify reliably"
    elif reliability_score >= 70 and supported_claims >= max(1, len(claim_reports) // 2) and contradicted_claims == 0:
        overall_verdict = "Supported"
    elif reliability_score >= 50 and (supported_claims + partial_claims) >= max(1, len(claim_reports) // 2):
        overall_verdict = "Partially Supported"
    else:
        overall_verdict = "Insufficient Evidence"

    top_claims = select_top_claims(claim_reports, overall_verdict)
    verdict_confidence, confidence_label = compute_verdict_confidence(claim_reports, retrieval_coverage)
    if overall_verdict in {"Supported", "Partially Supported"}:
        overall_reasons = supported_answer_reasons(core_claims, peripheral_claims)
    else:
        overall_reasons = summarize_overall_reasons(top_claims)
    if not overall_reasons:
        overall_reasons = ["Most extracted claims were supported by the retrieved evidence."]
    audit_takeaway = build_audit_takeaway(top_claims, overall_verdict)
    trusted_signals = build_trustworthy_signals(claim_reports)
    final_verdict_sentence = build_final_verdict_sentence(overall_verdict, audit_takeaway)

    score_why = (
        "Final score combines claim confidence, claim importance, source quality, and retrieval coverage. "
        "Core answer claims carry more weight than peripheral context, and Tier 3 evidence is discounted."
    )
    if overall_verdict in {"Supported", "Partially Supported"} and peripheral_drift_claims:
        score_why += " In this case, the score was kept higher because the core answer was supported even though extra context was only partially verified."
    if overall_verdict == "Supported" and core_fully_supported and peripheral_only_context:
        score_why += " Because the main answer claim was directly supported and the remaining issues were only peripheral, the score was calibrated into the mid-90s rather than being pulled down too hard."
    short_answer_reconstruction_used = any(claim.get("extraction_method") == "reconstructed_from_question" for claim in claim_reports)
    if short_answer_reconstruction_used:
        audit_takeaway.insert(
            0,
            "The answer was short, so the system reconstructed a verifiable claim using the question context."
        )
        audit_takeaway = audit_takeaway[:4]

    for claim in claim_reports:
        claim["ui_verdict"] = display_verdict_for_claim(claim, overall_verdict)
        claim["ui_main_reason"] = display_main_reason_for_claim(claim, overall_verdict)
    summary_claims = sort_claim_summaries(claim_reports, overall_verdict)

    return {
        "question": question,
        "ai_answer": ai_answer,
        "claims": top_claims,
        "claim_summaries": [
            {
                "claim_id": claim["claim_id"].upper(),
                "claim_text": claim["claim_text"],
                "verdict": claim["ui_verdict"],
                "importance": round(claim["priority"], 2),
                "main_reason": claim["ui_main_reason"],
            }
            for claim in summary_claims
        ],
        "all_claim_count": len(claim_reports),
        "reliability_score": round(reliability_score, 2),
        "reliability_band": reliability_band(reliability_score),
        "overall_verdict": overall_verdict,
        "final_verdict_sentence": final_verdict_sentence,
        "verdict_confidence": verdict_confidence,
        "verdict_confidence_label": confidence_label,
        "retrieval_coverage": round(retrieval_coverage, 2),
        "overall_reasons": overall_reasons,
        "audit_takeaway": audit_takeaway,
        "trusted_signals": trusted_signals,
        "score_why": score_why,
        "short_answer_reconstruction_used": short_answer_reconstruction_used,
    }
