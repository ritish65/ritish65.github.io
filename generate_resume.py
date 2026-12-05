"""Generate resume.pdf — pure stdlib, no dependencies.

Writes a clean one-page resume PDF using raw PDF construction
(Helvetica/Helvetica-Bold base fonts, no embedding needed).

Run:  python generate_resume.py
"""

# ---------------------------------------------------------------- content

NAME = "RITISH KHANDELWAL"
CONTACT = "ritishkhandelwal89@gmail.com  |  +91-7023188378  |  linkedin.com/in/ritish-khandelwal-96851a1ab  |  ritish65.github.io/portfolio"
HEADLINE = "AI Engineer — GenAI, Agentic Systems, LLM Infrastructure"

SUMMARY = (
    "Software engineer with ~5 years of production experience at Meditab (US healthcare IT), now focused on "
    "AI engineering: agentic systems, RAG pipelines, LLM evaluation, and inference optimization. Builds "
    "verifiable systems — 7 production-style AI projects, 110 automated tests, zero hand-waving."
)

EXPERIENCE = [
    (
        "Senior Programmer Analyst — Meditab Software (India) Pvt. Ltd",
        "Feb 2022 – Present · Ahmedabad/Gandhinagar, India",
        [
            "Own delivery of revenue-cycle and billing automation modules in Meditab's US healthcare platform "
            "— claims processing, payment posting, and denial workflows used across 25+ medical specialties.",
            "Build and maintain backend services in C#/.NET and SQL Server for high-volume claim processing — "
            "validation rules, payer-specific business logic, and reconciliation pipelines.",
            "Automated recurring finance and billing operations, eliminating repetitive manual work for "
            "operations teams and reducing processing errors.",
            "Driving AI adoption: prototyped LLM-powered tooling for documentation and claims automation — "
            "extraction pipelines, output validation, human-review routing — in a HIPAA-conscious environment.",
            "Introduced evaluation-first AI practices: regression eval sets, prompt versioning, output "
            "guardrails — so GenAI features ship safely in compliance-sensitive workflows.",
        ],
    )
]

PROJECTS = [
    (
        "Agent Platform — MCP, Memory & Context Engineering",
        "Real Model Context Protocol implementation (JSON-RPC 2.0 over stdio): handshake, dynamic tool "
        "discovery, schema-validated invocation. Two-system agent memory with decay, token-budgeted "
        "context compaction, streaming responses.",
    ),
    (
        "LLM Inference Engine — Continuous Batching & KV Cache",
        "Iteration-level continuous batching vs naive static batching: 3.3x lower TTFT, 2.1x throughput. "
        "PagedAttention-style block memory, admission control, TTFT/TPOT/p99 benchmarking.",
    ),
    (
        "Medical Knowledge RAG Platform",
        "Hybrid retrieval (dense + from-scratch BM25 + reciprocal rank fusion + reranker), query rewriting, "
        "eval gate: 1.0 hit-rate@5, 1.0 MRR, 1.0 citation validity.",
    ),
    (
        "Agentic Clinical Documentation Assistant",
        "Custom state-graph runtime; planner-extractor-drafter-critic self-correction loop, human-in-the-loop "
        "checkpoint, negation-aware clinical NLP, ICD-10 and drug-interaction tools.",
    ),
    (
        "LLMOps & Guardrails Toolkit",
        "Versioned prompt registry, eval harness with ship gates, PII redaction with Luhn validation, "
        "hallucination detection via numeric/entity fidelity, cost/latency observability.",
    ),
    (
        "Intelligent Claims Processing Automation",
        "Confidence-scored extraction, CMS-spec NPI check-digit validation, duplicate detection, "
        "explainable auto-approve/review/reject routing.",
    ),
    (
        "Fine-tuning Data Pipeline",
        "Quality filtering, shingle near-dedup, PII scrubbing, train/eval contamination detection, "
        "regression-aware ship verdicts.",
    ),
]

SKILLS = [
    ("GenAI & Agentic", "LLM orchestration, MCP, tool use, multi-agent systems, agent memory, context engineering, RAG, prompt engineering, evals, guardrails"),
    ("LLM Systems & Inference", "continuous batching, KV-cache management, TTFT/TPOT optimization, streaming, observability"),
    ("Backend", "Python, C#/.NET, REST APIs, SQL Server, PostgreSQL, data pipelines"),
    ("Cloud & Tools", "Azure, Git, Docker basics, pytest, CI mindset"),
]

EDUCATION = [
    ("B.Tech, Information Technology — Rajasthan Technical University, Kota", "2018 – 2022 · CGPA 8.63/10"),
    ("CBSE Class XII — D.A.V. Public School, Kota", "2017 – 2018 · 76.6%"),
]

# ---------------------------------------------------------------- pdf engine

PAGE_W, PAGE_H = 595, 842  # A4 points
MARGIN = 50
FONT, FONT_BOLD = "F1", "F2"


def esc(text):
    """Escape for PDF string; replace chars outside latin-1."""
    text = (text.replace("–", "-").replace("—", "-").replace("×", "x")
                .replace("·", "|").replace("’", "'").replace("“", '"').replace("”", '"'))
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


class PDF:
    def __init__(self):
        self.ops = []
        self.y = PAGE_H - MARGIN

    def text(self, x, y, s, size, font=FONT):
        self.ops.append(f"BT /{font} {size} Tf {x} {y:.1f} Td ({esc(s)}) Tj ET")

    def line(self, x1, y1, x2, y2, width=0.6):
        self.ops.append(f"{width} w {x1} {y1:.1f} m {x2} {y2:.1f} l S")

    def wrap(self, s, size, max_width):
        """Rough width estimate: 0.5 * size per char avg for Helvetica."""
        max_chars = int(max_width / (size * 0.47))
        words, lines, cur = s.split(), [], ""
        for w in words:
            trial = (cur + " " + w).strip()
            if len(trial) <= max_chars:
                cur = trial
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    def build(self):
        content = "\n".join(self.ops).encode("latin-1", errors="replace")
        objects = []
        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        objects.append(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}] "
            f"/Contents 4 0 R /Resources << /Font << "
            f"/F1 5 0 R /F2 6 0 R >> >> >>".encode()
        )
        objects.append(
            b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream"
        )
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

        out = bytearray(b"%PDF-1.4\n")
        offsets = []
        for i, obj in enumerate(objects, start=1):
            offsets.append(len(out))
            out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
        xref_pos = len(out)
        out += f"xref\n0 {len(objects)+1}\n".encode()
        out += b"0000000000 65535 f \n"
        for off in offsets:
            out += f"{off:010d} 00000 n \n".encode()
        out += (
            f"trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF".encode()
        )
        return bytes(out)


# ---------------------------------------------------------------- layout

def section_header(pdf, title):
    pdf.y -= 11
    pdf.text(MARGIN, pdf.y, title.upper(), 9.5, FONT_BOLD)
    pdf.y -= 5
    pdf.line(MARGIN, pdf.y, PAGE_W - MARGIN, pdf.y)
    pdf.y -= 11


def bullet_lines(pdf, text, size=9.2, indent=12):
    lines = pdf.wrap(text, size, PAGE_W - 2 * MARGIN - indent)
    for i, ln in enumerate(lines):
        prefix = "-  " if i == 0 else "   "
        pdf.text(MARGIN + (indent - 10 if i == 0 else indent - 10), pdf.y, prefix + ln if i == 0 else "   " + ln, size)
        pdf.y -= size + 2.8


def main():
    pdf = PDF()

    # header
    pdf.text(MARGIN, pdf.y, NAME, 21, FONT_BOLD)
    pdf.y -= 15
    pdf.text(MARGIN, pdf.y, HEADLINE, 10.5, FONT_BOLD)
    pdf.y -= 13
    pdf.text(MARGIN, pdf.y, CONTACT, 7.6)
    pdf.y -= 6
    pdf.line(MARGIN, pdf.y, PAGE_W - MARGIN, pdf.y, width=1.2)

    # summary
    section_header(pdf, "Summary")
    for ln in pdf.wrap(SUMMARY, 9.2, PAGE_W - 2 * MARGIN):
        pdf.text(MARGIN, pdf.y, ln, 9.2)
        pdf.y -= 12.5

    # experience
    section_header(pdf, "Experience")
    for role, period, bullets in EXPERIENCE:
        pdf.text(MARGIN, pdf.y, role, 9.8, FONT_BOLD)
        pdf.y -= 12
        pdf.text(MARGIN, pdf.y, period, 8.4)
        pdf.y -= 13
        for b in bullets:
            bullet_lines(pdf, b)
            pdf.y -= 1.5

    # projects
    section_header(pdf, "Selected AI Projects  (all runnable, tested — github.com/ritish65/ritish65.github.io)")
    for title, desc in PROJECTS:
        pdf.text(MARGIN, pdf.y, title, 9.4, FONT_BOLD)
        pdf.y -= 11.5
        for ln in pdf.wrap(desc, 8.8, PAGE_W - 2 * MARGIN - 8):
            pdf.text(MARGIN + 8, pdf.y, ln, 8.8)
            pdf.y -= 10.8
        pdf.y -= 2

    # skills
    section_header(pdf, "Skills")
    for label, items in SKILLS:
        pdf.text(MARGIN, pdf.y, label + ":", 9.2, FONT_BOLD)
        first = True
        for ln in pdf.wrap(items, 8.8, PAGE_W - 2 * MARGIN - 118):
            if first:
                pdf.text(MARGIN + 118, pdf.y, ln, 8.8)
                first = False
            else:
                pdf.y -= 11
                pdf.text(MARGIN + 118, pdf.y, ln, 8.8)
        pdf.y -= 13

    # education
    section_header(pdf, "Education")
    for degree, detail in EDUCATION:
        pdf.text(MARGIN, pdf.y, degree, 9.2, FONT_BOLD)
        pdf.y -= 11.5
        pdf.text(MARGIN, pdf.y, detail, 8.6)
        pdf.y -= 13.5

    data = pdf.build()
    with open("resume.pdf", "wb") as f:
        f.write(data)
    print(f"resume.pdf written: {len(data)} bytes, final y={pdf.y:.0f} (bottom margin {MARGIN})")


if __name__ == "__main__":
    main()
