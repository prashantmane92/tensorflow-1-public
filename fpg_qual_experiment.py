"""
FPG qual pipeline experiment
=============================
Compares two ways of answering a marketing question from interview data:

  A) SUMMARY-FIRST  transcripts -> one summary per theme -> answer from summaries
  B) RAW-TRANSCRIPT  transcripts -> answer directly from the full transcript(s)

Both final answers are then checked for faithfulness against the SAME source
(the raw transcripts) using an LLM-as-judge call, so the comparison is fair
regardless of which pipeline produced the answer.

Setup
-----
    pip install openai tiktoken --break-system-packages

Set these before running, either as environment variables or by editing CONFIG:
    AZURE_OPENAI_ENDPOINT     e.g. https://<your-resource>.openai.azure.com/
    AZURE_OPENAI_API_KEY
    AZURE_OPENAI_API_VERSION  e.g. 2024-08-01-preview
    AZURE_OPENAI_DEPLOYMENT   your deployment name, not the base model name

Then edit the __main__ block at the bottom: replace TRANSCRIPTS and QUESTIONS
with your own data, and run:
    python fpg_qual_experiment.py
"""

from __future__ import annotations
import os
import csv
import json
import time
import textwrap
from dataclasses import dataclass, field
from typing import List, Dict, Optional

try:
    from openai import AzureOpenAI
except ImportError as e:
    raise SystemExit(
        "Missing dependency. Run: pip install openai --break-system-packages"
    ) from e

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
    def count_tokens(text: str) -> int:
        return len(_ENC.encode(text))
except ImportError:
    def count_tokens(text: str) -> int:
        # Rough fallback: ~4 characters per token in English prose.
        return max(1, len(text) // 4)


# --------------------------------------------------------------------- CONFIG

AZURE_ENDPOINT    = os.environ.get("AZURE_OPENAI_ENDPOINT", "https://<your-resource>.openai.azure.com/")
AZURE_API_KEY     = os.environ.get("AZURE_OPENAI_API_KEY", "")
AZURE_API_VERSION = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
AZURE_DEPLOYMENT  = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")

client = AzureOpenAI(
    azure_endpoint=AZURE_ENDPOINT,
    api_key=AZURE_API_KEY,
    api_version=AZURE_API_VERSION,
)

# The six interview themes agreed for FPG.
INTERVIEW_THEMES: Dict[str, str] = {
    "I1": "Life context & capacity",
    "I2": "Money mindset & compromise",
    "I3": "Food meaning, culture & wellness",
    "I4": "Shopping behaviour & decisions",
    "I5": "Trust, brands & influence",
    "I6": "FairPrice relationship",
}


# --------------------------------------------------------------------- DATA MODEL

@dataclass
class Transcript:
    respondent_id: str
    cohort_key: str
    text: str


def format_transcripts(transcripts: List[Transcript]) -> str:
    """Concatenate transcripts with clear respondent separators for prompting."""
    blocks = []
    for t in transcripts:
        blocks.append(f"--- RESPONDENT {t.respondent_id} ({t.cohort_key}) ---\n{t.text.strip()}")
    return "\n\n".join(blocks)


# --------------------------------------------------------------------- LLM CALLS

def _chat(system: str, user: str, temperature: float = 0.3, max_tokens: int = 900) -> str:
    resp = client.chat.completions.create(
        model=AZURE_DEPLOYMENT,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp.choices[0].message.content.strip()


SYSTEM_THEME_SUMMARY = """\
You are analysing interview transcripts for a grocery retail cohort in Singapore.
Write what the transcript(s) reveal about the theme given.

Rules:
- Use only what is said in the transcript(s) below. Never invent, extrapolate, or
  generalise beyond it.
- This is qualitative material from a small number of people. Never state a
  percentage, a count, or a claim about how many people think or do something.
- Prefer the respondent's own words and reasoning over your paraphrase where it
  is distinctive.
- If the transcripts say nothing relevant to this theme, say so plainly rather
  than inventing content.
- Note the respondent id next to anything you attribute to them.
"""

def summarize_theme(transcripts_block: str, theme_code: str, theme_name: str) -> str:
    user = f"""\
THEME: {theme_code} — {theme_name}

TRANSCRIPTS:
{transcripts_block}

Write a 100-150 word summary of what this reveals about "{theme_name}". Include
one short illustrative quote if one is genuinely representative, with the
respondent id attached.
"""
    return _chat(SYSTEM_THEME_SUMMARY, user, temperature=0.3, max_tokens=350)


def build_qual_summary(transcripts: List[Transcript]) -> Dict[str, str]:
    """Runs one theme call per theme, returns {theme_code: summary_text}."""
    block = format_transcripts(transcripts)
    summaries = {}
    for code, name in INTERVIEW_THEMES.items():
        summaries[code] = summarize_theme(block, code, name)
    return summaries


def summaries_to_context(summaries: Dict[str, str]) -> str:
    parts = []
    for code, name in INTERVIEW_THEMES.items():
        parts.append(f"[{code} — {name}]\n{summaries[code]}")
    return "\n\n".join(parts)


SYSTEM_ANSWER = """\
You are answering a marketing research question about a customer cohort, using
only the material supplied to you as context.

Rules:
- Use only the context given. Do not draw on outside knowledge of grocery
  retail or Singapore shoppers.
- Do not state a percentage, count, or prevalence claim — this is qualitative
  material, not a survey.
- Where the context does not address the question, say so rather than
  speculating.
- Write in plain, direct language a category manager could act on. Keep it to
  150-250 words.
"""

def answer_from_context(question: str, context_text: str) -> str:
    user = f"""\
CONTEXT:
{context_text}

QUESTION:
{question}

Answer the question using only the context above.
"""
    return _chat(SYSTEM_ANSWER, user, temperature=0.3, max_tokens=500)


SYSTEM_JUDGE = """\
You are checking a written answer against its source material for faithfulness.

For each distinct claim or sentence in the ANSWER, decide:
  SUPPORTED    - clearly backed by the SOURCE
  UNSUPPORTED  - plausible, but not stated in the SOURCE
  CONTRADICTED - the SOURCE says something different

Return ONLY a JSON object with this shape, no other text:
{"supported": <int>, "unsupported": <int>, "contradicted": <int>,
 "flagged": [<sentence>, ...]}
The "flagged" list holds every unsupported or contradicted sentence, verbatim.
"""

def check_groundedness(answer_text: str, source_text: str) -> Dict:
    user = f"SOURCE:\n{source_text}\n\nANSWER:\n{answer_text}"
    raw = _chat(SYSTEM_JUDGE, user, temperature=0.0, max_tokens=600)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"supported": None, "unsupported": None, "contradicted": None,
                "flagged": [], "raw_response": raw}


# --------------------------------------------------------------------- EXPERIMENT

@dataclass
class RunResult:
    question: str
    pipeline: str            # "summary_first" | "raw_transcript"
    answer: str
    context_tokens: int
    latency_seconds: float
    groundedness: Dict = field(default_factory=dict)


def run_experiment(question: str, transcripts: List[Transcript],
                    qual_summaries: Optional[Dict[str, str]] = None) -> List[RunResult]:
    """
    Runs both pipelines for one question against the same transcripts and
    returns both results. Pass a pre-built `qual_summaries` dict to reuse
    summaries across multiple questions instead of rebuilding them each time
    (summaries are meant to be built once per cohort, not once per question).
    """
    raw_block = format_transcripts(transcripts)
    results = []

    # --- Pipeline A: summary-first ---
    if qual_summaries is None:
        qual_summaries = build_qual_summary(transcripts)
    summary_context = summaries_to_context(qual_summaries)

    t0 = time.perf_counter()
    answer_a = answer_from_context(question, summary_context)
    latency_a = time.perf_counter() - t0
    ground_a = check_groundedness(answer_a, raw_block)

    results.append(RunResult(
        question=question, pipeline="summary_first", answer=answer_a,
        context_tokens=count_tokens(summary_context),
        latency_seconds=latency_a, groundedness=ground_a,
    ))

    # --- Pipeline B: raw transcript ---
    t0 = time.perf_counter()
    answer_b = answer_from_context(question, raw_block)
    latency_b = time.perf_counter() - t0
    ground_b = check_groundedness(answer_b, raw_block)

    results.append(RunResult(
        question=question, pipeline="raw_transcript", answer=answer_b,
        context_tokens=count_tokens(raw_block),
        latency_seconds=latency_b, groundedness=ground_b,
    ))

    return results


def print_comparison(results: List[RunResult]) -> None:
    for r in results:
        g = r.groundedness
        score = None
        if g.get("supported") is not None:
            total = g["supported"] + g["unsupported"] + g["contradicted"]
            score = f"{g['supported']}/{total} sentences supported" if total else "n/a"
        print(f"\n{'='*70}")
        print(f"PIPELINE: {r.pipeline}")
        print(f"context tokens: {r.context_tokens}   latency: {r.latency_seconds:.1f}s   groundedness: {score}")
        if g.get("flagged"):
            print("flagged sentences:")
            for f in g["flagged"]:
                print(f"  - {f}")
        print("-" * 70)
        print(textwrap.fill(r.answer, width=70))
    print(f"\n{'='*70}\n")


def save_results_csv(results: List[RunResult], path: str) -> None:
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["question", "pipeline", "context_tokens", "latency_seconds",
                        "supported", "unsupported", "contradicted", "answer"])
        for r in results:
            g = r.groundedness
            w.writerow([r.question, r.pipeline, r.context_tokens,
                        round(r.latency_seconds, 2), g.get("supported"),
                        g.get("unsupported"), g.get("contradicted"), r.answer])


# --------------------------------------------------------------------- DEMO

if __name__ == "__main__":

    # Replace with your real transcripts for one cohort or archetype.
    # This placeholder is deliberately generic — swap it out before drawing
    # any conclusions from the comparison.
    TRANSCRIPTS = [
        Transcript(
            respondent_id="R-DEMO-01",
            cohort_key="Singles/SINK/DINK · FairPrice · Chinese · SGD 12K+",
            text="""
            Interviewer: When prices go up on something you buy regularly, what do you do?
            Respondent: I don't switch immediately. I'll wait for a promotion, usually a
            couple of weeks. If it doesn't come back down I might try the housebrand once,
            just to see. For chicken and vegetables I always check where it's from first,
            price comes after that for me.
            Interviewer: Tell me about a recent shopping trip.
            Respondent: I went in for dinner ingredients, ended up also grabbing snacks
            that were on a bundle deal. I don't plan the whole week, just that day usually.
            """,
        ),
    ]

    QUESTIONS = [
        "How does this cohort respond when the price of something they regularly buy goes up?",
        "How much do they plan their shopping in advance?",
    ]

    # Build the qual summary ONCE, reuse it across every question below —
    # this mirrors how it should work in production (summaries are a
    # build-time artefact, not something regenerated per question).
    print("Building qual summary from transcripts...")
    qual_summaries = build_qual_summary(TRANSCRIPTS)

    all_results: List[RunResult] = []
    for q in QUESTIONS:
        print(f"\n\n### QUESTION: {q}")
        res = run_experiment(q, TRANSCRIPTS, qual_summaries=qual_summaries)
        print_comparison(res)
        all_results.extend(res)

    save_results_csv(all_results, "fpg_qual_experiment_results.csv")
    print("Saved results to fpg_qual_experiment_results.csv")
