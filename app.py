"""CLI entry point for the AI Hallucination Verifier."""

from __future__ import annotations

import argparse
from typing import Dict, List

from checker import verify_answer


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Verify an AI-generated answer by decomposing it into claims and "
            "checking those claims against trusted evidence."
        )
    )
    parser.add_argument(
        "-q",
        "--question",
        help="Original user question.",
    )
    parser.add_argument(
        "-a",
        "--answer",
        help="AI-generated answer to audit.",
    )
    parser.add_argument(
        "--show-evidence",
        action="store_true",
        help="Print evidence snippets for each claim.",
    )
    return parser.parse_args()


def read_multiline_answer() -> str:
    """Read a multi-line AI answer from stdin until a blank line is entered twice."""
    print("Paste the AI-generated answer below.")
    print("Press Enter twice when you are done.\n")

    lines: List[str] = []
    blank_streak = 0
    while True:
        line = input()
        if not line.strip():
            blank_streak += 1
            if blank_streak >= 2:
                break
        else:
            blank_streak = 0
        lines.append(line)

    return "\n".join(lines).strip()


def print_claim_report(report: Dict[str, object], show_evidence: bool) -> None:
    """Print the forensic report in a readable CLI layout."""
    print("\nAI Hallucination Verifier")
    print("=" * 27)
    print(f"Question: {report['question']}")
    print(f"Overall Verdict: {report['overall_verdict']}")
    print(f"Reliability Score: {report['reliability_score']:.2f}%")
    print(f"Verdict Confidence: {report['verdict_confidence_label']} ({report['verdict_confidence']:.2f}%)")
    print(f"Retrieval Coverage: {report['retrieval_coverage']:.2f}%")
    if report.get("reliability_band"):
        print(f"Reliability Band: {report['reliability_band']}")
    print(f"Why this score: {report.get('score_why', 'The score reflects evidence quality, claim importance, and coverage.')}")
    if report.get("final_verdict_sentence"):
        print(f"Summary: {report['final_verdict_sentence']}")

    if report["overall_reasons"]:
        print("\nTop Reasons:")
        for reason in report["overall_reasons"]:
            print(f"- {reason}")

    if report.get("audit_takeaway"):
        print("\nAudit Takeaway:")
        for item in report["audit_takeaway"]:
            print(f"- {item}")

    total_claims = report.get("all_claim_count", len(report["claims"]))
    shown_claims = len(report["claims"])
    print(f"\nClaim-Level Report: showing top {shown_claims} of {total_claims} extracted claims")
    if not report["claims"]:
        print("- No verifiable claims were extracted from the answer.")
        return

    for index, claim in enumerate(report["claims"], start=1):
        print(f"\n{index}. Claim: {claim['claim_text']}")
        print(f"   Label: {claim.get('claim_label', claim['claim_mode'])}")
        print(f"   Types: {', '.join(claim['claim_types']) or 'General'}")
        print(f"   Verdict: {claim['verdict']}")
        print(f"   Confidence: {claim['claim_confidence']:.2f}% ({claim.get('confidence_band', 'N/A')})")
        print(f"   Extraction Confidence: {claim['extraction_confidence']:.2f}%")
        print(f"   Entity Resolution: {claim['entity_resolution']}")
        print(f"   Source Quality: {claim.get('source_quality', 'N/A')}")
        print(f"   Claim Support: {claim.get('claim_support_strength', 'N/A')}")
        print(f"   Patterns: {', '.join(claim['pattern_flags']) or 'None'}")
        print(f"   Explanation: {claim['explanation']}")
        print(f"   Why this score: {claim.get('score_why', 'The score reflects evidence quality and claim importance.')}")

        if show_evidence:
            evidence_groups = [
                ("Direct Evidence", claim.get("direct_evidence", [])),
                ("Background Context", claim.get("background_evidence", [])),
                ("Contradiction Evidence", claim.get("contradicting_evidence", [])),
                ("Neutral Reference", claim.get("neutral_evidence", [])),
            ]
            for label, evidence_items in evidence_groups:
                if not evidence_items:
                    continue
                print(f"   {label}:")
                for evidence in evidence_items[:3]:
                    matched_span = evidence.get("matched_span") or evidence["summary"]
                    print(
                        f"   - [{evidence['tier_label']}] {evidence['source']} | "
                        f"{evidence['title']}: {matched_span}"
                    )


def main() -> None:
    """Run the CLI workflow."""
    args = parse_args()
    question = (args.question or input("Enter the original question: ")).strip()
    if not question:
        raise SystemExit("Please provide a non-empty question.")

    answer = (args.answer or read_multiline_answer()).strip()
    if not answer:
        raise SystemExit("Please provide a non-empty AI-generated answer.")

    report = verify_answer(question, answer)
    print_claim_report(report, show_evidence=args.show_evidence)


if __name__ == "__main__":
    main()
