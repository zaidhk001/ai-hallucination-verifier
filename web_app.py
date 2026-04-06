"""Streamlit UI for the AI Hallucination Verifier."""

from __future__ import annotations

from html import escape
import re

import streamlit as st

from checker import verify_answer


st.set_page_config(
    page_title="AI Hallucination Verifier",
    page_icon="AI",
    layout="wide",
)


def verdict_theme(verdict: str) -> dict[str, str]:
    """Map verdict labels to UI colors."""
    if verdict in {"Supported", "Reliable"}:
        return {
            "accent": "#15803d",
            "soft": "#dcfce7",
            "border": "#86efac",
            "badge": "good",
            "copy": "This answer is supported by stronger evidence and the core claims held up under verification.",
        }
    if verdict == "Partially Supported":
        return {
            "accent": "#b45309",
            "soft": "#fef3c7",
            "border": "#fcd34d",
            "badge": "warn",
            "copy": "This answer has some evidence behind it, but important details remain incomplete or weakly supported.",
        }
    if verdict in {"Insufficient Evidence", "Cannot verify reliably", "Entity Unclear"}:
        return {
            "accent": "#c2410c",
            "soft": "#ffedd5",
            "border": "#fdba74",
            "badge": "warn",
            "copy": "This answer could not be verified reliably with the available evidence, so the system stayed conservative.",
        }
    if verdict == "Broadened beyond question":
        return {
            "accent": "#9a3412",
            "soft": "#ffedd5",
            "border": "#fdba74",
            "badge": "warn",
            "copy": "The answer widens beyond the question and adds broader detail than the evidence directly supports.",
        }
    if verdict == "Indirectly related":
        return {
            "accent": "#9a3412",
            "soft": "#ffedd5",
            "border": "#fdba74",
            "badge": "warn",
            "copy": "The answer stays somewhat related, but it does not directly verify the requested claim.",
        }
    if verdict == "Contradicted":
        return {
            "accent": "#991b1b",
            "soft": "#fee2e2",
            "border": "#fca5a5",
            "badge": "risk",
            "copy": "This answer conflicts with stronger evidence and contains directly contradicted claims.",
        }
    if verdict == "Off-topic":
        return {
            "accent": "#9a3412",
            "soft": "#ffedd5",
            "border": "#fdba74",
            "badge": "warn",
            "copy": "This answer drifts away from the original question and does not stay focused on the requested claim.",
        }
    return {
        "accent": "#b91c1c",
        "soft": "#fee2e2",
        "border": "#fca5a5",
        "badge": "risk",
        "copy": "This answer contains high-risk issues such as contradiction, unsupported details, or unclear entity resolution.",
    }


def verdict_tone(verdict: str) -> str:
    """Map verdicts to a UI tone."""
    if verdict in {"Supported", "Reliable"}:
        return "good"
    if verdict == "Additional context":
        return "neutral"
    if verdict == "Contradicted":
        return "risk"
    return "warn"


def badge(label: str, tone: str = "neutral") -> str:
    """Return a small HTML badge."""
    return f"<span class='badge {tone}'>{escape(label)}</span>"


def card(label: str, value: str, tone: str = "neutral", small: str = "") -> str:
    """Return a compact metric card."""
    small_html = f"<div class='metric-subtle'>{escape(small)}</div>" if small else ""
    return (
        f"<div class='metric-card {tone}'>"
        f"<div class='metric-label'>{escape(label)}</div>"
        f"<div class='metric-value'>{escape(value)}</div>"
        f"{small_html}"
        "</div>"
    )


def preview_text(title: str, text: str, limit: int = 220) -> str:
    """Return a cleaner evidence preview without broken or stitched snippet text."""
    text = " ".join(text.split())
    title = " ".join(title.split())

    if not text:
        return "No preview text was available for this source."

    boilerplate_patterns = [
        r"\bYour email has been sent\b",
        r"\bRead more\b",
        r"\bContinue reading\b",
        r"\bSign in\b",
        r"\bSubscribe\b",
        r"\bAdvertisement\b",
    ]
    for pattern in boilerplate_patterns:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)

    text = re.sub(r"\brather than\b.*$", " ", text, flags=re.IGNORECASE)
    text = text.replace("…", " ").replace("...", " ")
    text = re.sub(r"\s+", " ", text).strip(" -|,;:.")

    if title and text.lower().startswith(title.lower()):
        text = text[len(title):].strip(" -|,;:.")

    chunks = [
        chunk.strip(" -|,;:.")
        for chunk in re.split(r"(?<=[.!?])\s+|\s+\|\s+|(?<=:)\s+", text)
        if chunk.strip(" -|,;:.")
    ]

    for chunk in chunks:
        if 35 <= len(chunk) <= limit:
            return chunk if chunk.endswith((".", "!", "?")) else chunk + "."

    words = text.split()
    if not words:
        return "No preview text was available for this source."

    preview_words = []
    current_length = 0
    for word in words:
        next_length = current_length + len(word) + (1 if preview_words else 0)
        if next_length > min(limit, 160):
            break
        preview_words.append(word)
        current_length = next_length

    preview = " ".join(preview_words).strip(" -|,;:.")
    if not preview:
        preview = text[: min(limit, 160)].strip(" -|,;:.")

    preview = preview.rstrip(" -|,;:.")
    dangling_words = {
        "than",
        "and",
        "or",
        "with",
        "for",
        "to",
        "of",
        "in",
        "on",
        "as",
        "at",
        "by",
        "from",
    }
    preview_words = preview.split()
    while preview_words and preview_words[-1].lower() in dangling_words:
        preview_words.pop()
    preview = " ".join(preview_words).strip(" -|,;:.")

    if not preview:
        return "No preview text was available for this source."

    return preview + "." if not preview.endswith((".", "!", "?")) else preview


def short_claim(text: str, limit: int = 78) -> str:
    """Trim claim text for compact tables."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    trimmed = text[: limit - 1].rstrip(" ,;:.")
    return trimmed + "…"


def metric_tone_from_quality(label: str) -> str:
    """Map qualitative labels to card tones."""
    mapping = {
        "Very High": "good",
        "High": "good",
        "Strong": "good",
        "Moderate": "warn",
        "Medium": "warn",
        "Low": "warn",
        "Weak": "warn",
        "Minimal": "risk",
        "Very Low": "risk",
        "No usable evidence": "risk",
    }
    return mapping.get(label, "neutral")


st.markdown(
    """
    <style>
    .block-container {
        max-width: 1120px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .hero {
        padding: 1.6rem 1.7rem;
        border-radius: 24px;
        background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 55%, #38bdf8 100%);
        color: white;
        margin-bottom: 1.35rem;
        box-shadow: 0 18px 36px rgba(15, 23, 42, 0.18);
    }
    .hero h1 {
        margin: 0 0 0.55rem 0;
        font-size: 2.3rem;
        line-height: 1.05;
    }
    .hero p {
        margin: 0;
        max-width: 54rem;
        color: rgba(255, 255, 255, 0.92);
        line-height: 1.6;
        font-size: 1.02rem;
    }
    .section-kicker {
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }
    .summary-box {
        border-radius: 22px;
        padding: 1.2rem 1.25rem;
        border: 1px solid;
        margin: 1.1rem 0 0.9rem 0;
        background: rgba(255,255,255,0.03);
    }
    .verdict-chip {
        display: inline-block;
        padding: 0.34rem 0.8rem;
        border-radius: 999px;
        font-size: 0.88rem;
        font-weight: 700;
        border: 1px solid;
        margin-bottom: 0.75rem;
    }
    .summary-title {
        margin: 0;
        font-size: 2rem;
        line-height: 1.1;
        font-weight: 800;
    }
    .summary-copy {
        margin: 0.85rem 0 0.9rem 0;
        line-height: 1.62;
        font-size: 1rem;
        color: #cbd5e1;
    }
    .badge-row {
        margin-top: 0.25rem;
        line-height: 2.2;
    }
    .badge {
        display: inline-block;
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 0 0.45rem 0.45rem 0;
        border: 1px solid transparent;
    }
    .badge.neutral {
        background: #eff6ff;
        color: #334155;
        border-color: #cbd5e1;
    }
    .badge.good {
        background: #dcfce7;
        color: #166534;
        border-color: #86efac;
    }
    .badge.warn {
        background: #fef3c7;
        color: #a16207;
        border-color: #fcd34d;
    }
    .badge.risk {
        background: #fee2e2;
        color: #b91c1c;
        border-color: #fca5a5;
    }
    .metric-card {
        border-radius: 18px;
        padding: 1rem 1.05rem;
        border: 1px solid #dbe4f0;
        background: rgba(255,255,255,0.96);
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
        min-height: 112px;
    }
    .metric-card.good {
        border-color: #86efac;
    }
    .metric-card.warn {
        border-color: #fcd34d;
    }
    .metric-card.risk {
        border-color: #fca5a5;
    }
    .metric-label {
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-size: 0.8rem;
        font-weight: 700;
        margin-bottom: 0.42rem;
    }
    .metric-value {
        color: #0f172a;
        font-size: 1.8rem;
        line-height: 1.1;
        font-weight: 800;
    }
    .metric-subtle {
        color: #475569;
        font-size: 0.92rem;
        margin-top: 0.4rem;
        line-height: 1.45;
    }
    .claim-box {
        border: 1px solid #dbe4f0;
        border-radius: 18px;
        padding: 1rem 1.05rem;
        background: rgba(255,255,255,0.96);
        margin-bottom: 0.95rem;
    }
    .claim-text {
        margin: 0;
        color: #0f172a;
        font-size: 1.02rem;
        line-height: 1.65;
    }
    .explanation {
        color: #475569;
        line-height: 1.65;
        font-size: 0.98rem;
        margin: 0.6rem 0 1rem 0;
    }
    .evidence-card {
        border: 1px solid #dbe4f0;
        border-radius: 16px;
        padding: 0.9rem 0.95rem;
        background: rgba(248,250,252,0.96);
        margin-bottom: 0.8rem;
    }
    .evidence-title {
        color: #0f172a;
        font-size: 1rem;
        font-weight: 700;
        line-height: 1.45;
        margin: 0.45rem 0 0.3rem 0;
    }
    .evidence-snippet {
        color: #475569;
        line-height: 1.55;
        font-size: 0.95rem;
        margin: 0 0 0.45rem 0;
    }
    .compact-note {
        color: #64748b;
        font-size: 0.88rem;
    }
    .helper-text {
        color: #94a3b8;
        font-size: 0.95rem;
        line-height: 1.6;
    }
    .takeaway-list {
        margin: 0.85rem 0 0 0;
        padding-left: 1.1rem;
        color: #cbd5e1;
    }
    .takeaway-list li {
        margin-bottom: 0.45rem;
        line-height: 1.55;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>AI Hallucination Verifier</h1>
        <p>
            Audit an AI-generated technical answer claim by claim. The verifier checks trusted
            evidence, highlights hallucination patterns, and turns the result into a cleaner
            forensic report for demos, projects, and resume-ready showcases.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

question = st.text_input(
    "Original question",
    value="",
    placeholder="Enter the original question asked to the AI",
)
answer = st.text_area(
    "AI-generated answer to audit",
    value="",
    height=220,
    placeholder="Paste the AI-generated answer you want to verify",
)
run_check = st.button("Run Forensic Verification", use_container_width=True, type="primary")

if run_check:
    with st.spinner("Extracting claims, retrieving evidence, and building the forensic report..."):
        report = verify_answer(question.strip(), answer.strip())

    theme = verdict_theme(report["overall_verdict"])
    top_reasons = report.get("overall_reasons", [])[:3]

    st.markdown(
        f"""
        <div class="summary-box" style="border-color:{theme['border']}; background:linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.02));">
            <div class="section-kicker">Analysis Summary</div>
            <span class="verdict-chip" style="color:{theme['accent']}; background:{theme['soft']}; border-color:{theme['border']};">
                {escape(report['overall_verdict'])}
            </span>
            <div class="summary-title" style="color:{theme['accent']};">Final Verdict</div>
            <p class="summary-copy">{escape(report.get('final_verdict_sentence', theme['copy']))}</p>
            <div class="badge-row">
                {''.join(badge(reason, theme['badge']) for reason in top_reasons)}
            </div>
            <div class="section-kicker" style="margin-top:0.8rem;">Audit Takeaway</div>
            <ul class="takeaway-list">
                {''.join(f"<li>{escape(item)}</li>" for item in report.get('audit_takeaway', []))}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_cols = st.columns(4)
    with metric_cols[0]:
        st.markdown(
            card("Reliability Score", f"{report['reliability_score']:.1f}%", theme["badge"], report.get("reliability_band", "")),
            unsafe_allow_html=True,
        )
    with metric_cols[1]:
        st.markdown(
            card(
                "Verdict Confidence",
                f"{report['verdict_confidence']:.2f}%",
                "neutral",
                report["verdict_confidence_label"],
            ),
            unsafe_allow_html=True,
        )
    with metric_cols[2]:
        st.markdown(
            card("Retrieval Coverage", f"{report['retrieval_coverage']:.2f}%", "neutral"),
            unsafe_allow_html=True,
        )
    with metric_cols[3]:
        st.markdown(
            card("Claim Count", str(report.get("all_claim_count", len(report["claims"]))), "neutral"),
            unsafe_allow_html=True,
        )

    st.markdown(
        f"<p class='helper-text'><strong>Why this score?</strong> {escape(report.get('score_why', 'The final score reflects evidence quality, claim importance, and verification confidence.'))}</p>",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-kicker'>Top Verdict Drivers</div>", unsafe_allow_html=True)
    if top_reasons:
        st.markdown(
            "<div class='badge-row'>"
            + "".join(badge(reason, theme["badge"]) for reason in top_reasons)
            + "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='badge-row'>" + badge("No major hallucination risks were detected.", "good") + "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1.2rem;'></div>", unsafe_allow_html=True)
    st.subheader("What Can Be Trusted")
    trusted_signals = report.get("trusted_signals", [])
    if trusted_signals:
        st.markdown(
            "<ul class='takeaway-list'>"
            + "".join(f"<li>{escape(item)}</li>" for item in trusted_signals)
            + "</ul>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<p class='helper-text'>No part of the answer reached a supported or partially supported status strongly enough to be highlighted here.</p>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)
    st.subheader("All Claims Summary")
    summary_rows = [
        {
            "Claim ID": item["claim_id"],
            "Claim": short_claim(item["claim_text"]),
            "Verdict": item["verdict"],
            "Importance": f"{item['importance']:.2f}",
            "Main Reason": item["main_reason"],
        }
        for item in report.get("claim_summaries", [])
    ]
    if summary_rows:
        st.dataframe(summary_rows, use_container_width=True, hide_index=True)

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)
    st.subheader("Claim-Level Forensic Report")
    st.markdown(
        f"<p class='helper-text'>Showing the top {len(report['claims'])} highest-impact claims out of {report.get('all_claim_count', len(report['claims']))} extracted claims.</p>",
        unsafe_allow_html=True,
    )

    if not report["claims"]:
        st.warning("No verifiable claims were extracted from the answer.")
    else:
        for claim in report["claims"]:
            display_verdict = claim.get("ui_verdict", claim["verdict"])
            claim_tone = verdict_tone(display_verdict)
            header = f"{claim['claim_id'].upper()} • {display_verdict} • {claim['confidence_band']}"
            with st.expander(header, expanded=False):
                st.markdown(
                    f"<div class='claim-box'><p class='claim-text'>{escape(claim['claim_text'])}</p></div>",
                    unsafe_allow_html=True,
                )
                if claim.get("extraction_method") == "reconstructed_from_question":
                    st.markdown(
                        "<p class='helper-text'>The answer was short, so the system reconstructed a verifiable claim using the question context.</p>",
                        unsafe_allow_html=True,
                    )
                if claim.get("retrieval_failed"):
                    st.markdown(
                        "<p class='helper-text'><strong>Retrieval note:</strong> Retrieval failed to find relevant evidence for this claim, so the system stayed conservative.</p>",
                        unsafe_allow_html=True,
                    )

                overview_cols = st.columns(5)
                with overview_cols[0]:
                    st.markdown(
                        card("Verdict Confidence", f"{claim['claim_confidence']:.1f}%", claim_tone, claim["confidence_band"]),
                        unsafe_allow_html=True,
                    )
                with overview_cols[1]:
                    st.markdown(
                        card("Question Relevance", f"{claim['signals']['question_relevance'] or 0:.1f}%", "neutral"),
                        unsafe_allow_html=True,
                    )
                with overview_cols[2]:
                    st.markdown(
                        card("Source Quality", claim["source_quality"], metric_tone_from_quality(claim["source_quality"])),
                        unsafe_allow_html=True,
                    )
                with overview_cols[3]:
                    st.markdown(
                        card("Claim Support", claim["claim_support_strength"], metric_tone_from_quality(claim["claim_support_strength"])),
                        unsafe_allow_html=True,
                    )
                with overview_cols[4]:
                    st.markdown(
                        card("Entity Resolution", claim["entity_resolution"], "neutral", claim["claim_label"]),
                        unsafe_allow_html=True,
                    )

                meta_badges = [badge(item, "neutral") for item in claim["claim_types"]]
                meta_badges.append(badge(f"Role: {claim.get('claim_role', 'core').title()}", "neutral"))
                if display_verdict == "Additional context":
                    meta_badges.append(badge("Additional context", "neutral"))
                else:
                    meta_badges.extend(badge(flag, claim_tone) for flag in claim["pattern_flags"])
                if claim.get("freshness_tag"):
                    meta_badges.append(badge(claim["freshness_tag"], "warn"))
                if meta_badges:
                    st.markdown(
                        "<div class='badge-row'>" + "".join(meta_badges) + "</div>",
                        unsafe_allow_html=True,
                    )

                st.markdown(
                    f"<p class='explanation'><strong>Explanation:</strong> {escape(claim['explanation'])}</p>",
                    unsafe_allow_html=True,
                )
                if claim.get("entity_resolution_explained") and claim["entity_resolution"] != "Not applicable":
                    st.markdown(
                        f"<p class='helper-text'><strong>Entity resolution:</strong> {escape(claim['entity_resolution_explained'])}</p>",
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    f"<p class='helper-text'><strong>Why this score?</strong> {escape(claim.get('score_why', 'The score reflects evidence quality and claim importance.'))}</p>",
                    unsafe_allow_html=True,
                )

                with st.expander("Detailed signals", expanded=False):
                    signal_pairs = [
                        ("Support Strength", f"{claim['signals'].get('support_strength') or 0:.1f}%"),
                        ("Evidence Overlap", f"{claim['signals']['evidence_overlap'] or 0:.1f}%"),
                        ("Entity Resolvability", f"{claim['signals']['entity_resolvability'] or 0:.1f}%"),
                        ("Extraction Confidence", f"{claim['extraction_confidence']:.1f}%"),
                        ("Extraction Method", claim.get("extraction_method", "normal").replace("_", " ").title()),
                        ("Numeric Support", f"{claim['signals']['numeric_support'] or 0:.1f}%"),
                        ("Date Match", f"{claim['signals']['date_match'] or 0:.1f}%"),
                        ("Attribution Match", f"{claim['signals']['attribution_match'] or 0:.1f}%"),
                    ]
                    signal_cols_top = st.columns(4)
                    signal_cols_bottom = st.columns(4)
                    for col, (label, value) in zip(signal_cols_top, signal_pairs[:4]):
                        with col:
                            st.markdown(card(label, value, "neutral"), unsafe_allow_html=True)
                    for col, (label, value) in zip(signal_cols_bottom, signal_pairs[4:]):
                        with col:
                            st.markdown(card(label, value, "neutral"), unsafe_allow_html=True)

                st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
                st.markdown("<div class='section-kicker'>Evidence</div>", unsafe_allow_html=True)
                evidence_sections = [
                    ("Direct evidence", claim.get("direct_evidence", []), "good"),
                    ("Background context", claim.get("background_evidence", []), "warn"),
                    ("Contradiction evidence", claim.get("contradicting_evidence", []), "risk"),
                    ("Neutral reference", claim.get("neutral_evidence", []), "neutral"),
                ]
                any_evidence = any(items for _, items, _ in evidence_sections)
                if not any_evidence:
                    st.info("No evidence was retrieved for this claim.")
                else:
                    for section_title, evidence_items, tone in evidence_sections:
                        if not evidence_items:
                            continue
                        st.markdown(f"<div class='section-kicker'>{escape(section_title)}</div>", unsafe_allow_html=True)
                        for evidence in evidence_items[:3]:
                            matched_span = evidence.get("matched_span") or preview_text(evidence["title"], evidence["summary"])
                            st.markdown(
                                f"""
                                <div class="evidence-card">
                                    <div class="badge-row" style="margin:0;">
                                        {badge(evidence['tier_label'], tone)}
                                        {badge(evidence['source'], 'neutral')}
                                        {badge(evidence.get('usefulness_label', evidence['stance'].title()), tone)}
                                    </div>
                                    <div class="evidence-title">{escape(evidence['title'])}</div>
                                    <p class="evidence-snippet">{escape(matched_span)}</p>
                                    <div class="compact-note">Relevance score: {evidence['relevance'] * 100:.1f}%</div>
                                    {f"<div class='compact-note'>{escape(evidence['contradiction_note'])}</div>" if evidence.get('contradiction_note') else ""}
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            if evidence["url"]:
                                st.markdown(f"[View Source]({evidence['url']})")
                        if len(evidence_items) > 3:
                            with st.expander(f"Show more {section_title.lower()}", expanded=False):
                                for evidence in evidence_items[3:]:
                                    matched_span = evidence.get("matched_span") or preview_text(evidence["title"], evidence["summary"])
                                    st.markdown(
                                        f"""
                                        <div class="evidence-card">
                                            <div class="badge-row" style="margin:0;">
                                                {badge(evidence['tier_label'], tone)}
                                                {badge(evidence['source'], 'neutral')}
                                                {badge(evidence.get('usefulness_label', evidence['stance'].title()), tone)}
                                            </div>
                                            <div class="evidence-title">{escape(evidence['title'])}</div>
                                            <p class="evidence-snippet">{escape(matched_span)}</p>
                                        </div>
                                        """,
                                        unsafe_allow_html=True,
                                    )
                                    if evidence["url"]:
                                        st.markdown(f"[View Source]({evidence['url']})")
    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)
    st.caption(
        "This product provides evidence-based verification signals and conservative verdicts. "
        "It helps audit AI answers, but it does not guarantee ground truth."
    )
