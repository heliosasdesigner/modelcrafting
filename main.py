#!/usr/bin/env python3
"""
ModelCrafting Site Builder
=========================
Reads the Obsidian vault (ModelCrafting-docs/) and generates a static website
in site/content/ with JSON files for each topic plus a topics.json manifest.

Usage:
    python main.py
"""

import json
import os
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

VAULT_DIR = Path(__file__).parent / "ModelCrafting-docs"
SITE_DIR = Path(__file__).parent / "site"
CONTENT_DIR = SITE_DIR / "content"
NOTES_DIR = CONTENT_DIR / "notes"

# Category ordering for Core topics
CORE_CATEGORIES = ["Data", "Attention", "Architecture", "Training", "Reference"]

# Explore problem-question folders
EXPLORE_CATEGORIES = [
    "Design Choices",
    "Stable Training",
    "Long & Cheap Context",
    "Scale Capacity",
    "Better Generation",
    "Fast Inference",
    "Adapt to Tasks",
    "Beyond Attention",
    "Beyond Text",
]

# Explore category questions (for display)
EXPLORE_QUESTIONS = {
    "Design Choices": "What are the fundamental architecture decisions?",
    "Stable Training": "How do we stop training from blowing up?",
    "Long & Cheap Context": "How do we handle more tokens affordably?",
    "Scale Capacity": "How do models get bigger without linear cost?",
    "Better Generation": "How do we make output quality better?",
    "Fast Inference": "How do we make generation faster?",
    "Adapt to Tasks": "How do we specialize a model cheaply?",
    "Beyond Attention": "Can we move past quadratic attention?",
    "Beyond Text": "How do transformers handle other modalities?",
}

# Recommended learning order (from the index note)
LEARNING_ORDER = [
    "Transformer Families",
    "Scaling Laws & Chinchilla",
    "RoPE & ALiBi",
    "Pre-LN & RMSNorm",
    "SwiGLU & GLU Variants",
    "DeepNorm & DeepNet",
    "FlashAttention",
    "KV Cache",
    "Multi-Query & Grouped-Query Attention",
    "Mixture of Experts (MoE)",
    "RAG",
    "Instruction Tuning & RLHF",
    "DPO",
    "LoRA & QLoRA",
    "Mamba & State-Space Models",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def slugify(text: str) -> str:
    """Convert a topic title to a URL-friendly slug."""
    text = text.lower()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    text = text.strip("-")
    return text


def parse_frontmatter(content: str) -> tuple[dict, str]:
    """Extract YAML frontmatter and body from markdown."""
    fm = {}
    body = content
    if content.startswith("---"):
        parts = content.split("---", 2)
        if len(parts) >= 3:
            yaml_block = parts[1].strip()
            body = parts[2].strip()
            for line in yaml_block.split("\n"):
                line = line.strip()
                if ":" in line and not line.startswith("-"):
                    key, val = line.split(":", 1)
                    fm[key.strip()] = val.strip().strip('"').strip("'")
    return fm, body


def extract_depth(frontmatter: dict) -> str:
    """Extract depth marker from frontmatter."""
    depth = frontmatter.get("depth", "")
    if "name-only" in depth:
        return "name-only"
    elif "concept" in depth:
        return "concept"
    elif "deep" in depth:
        return "deep"
    elif "implemented" in depth:
        return "implemented"
    return ""


def extract_depth_emoji(depth: str) -> str:
    """Get emoji for depth level."""
    return {
        "name-only": "🔴",
        "concept": "🟡",
        "deep": "🟢",
        "implemented": "✅",
    }.get(depth, "")


def extract_prereqs(frontmatter: dict, body: str) -> list[str]:
    """Extract prerequisite links from frontmatter and body."""
    prereqs = []
    # From frontmatter
    prereqs_str = frontmatter.get("prereqs", "")
    if prereqs_str:
        links = re.findall(r"\[\[(.*?)\]\]", prereqs_str)
        prereqs.extend(links)

    # From body builds-on lines
    for line in body.split("\n"):
        if "builds-on" in line.lower():
            links = re.findall(r"\[\[(.*?)\]\]", line)
            prereqs.extend(links)
    return list(set(prereqs))


def extract_summary(body: str) -> str:
    """Extract first meaningful paragraph as summary."""
    lines = body.split("\n")
    summary_lines = []
    found_heading = False

    for line in lines:
        stripped = line.strip()
        # Skip blockquotes, dividers, and link-only lines at the top
        if stripped.startswith(">") or stripped == "---" or stripped == "":
            if summary_lines:
                break
            continue
        if stripped.startswith("#"):
            if summary_lines:
                break
            found_heading = True
            continue
        if stripped.startswith("- builds-on") or stripped.startswith("- enables") or stripped.startswith("- contrast"):
            continue
        if stripped.startswith("|"):
            # Skip table rows unless we have nothing
            if summary_lines:
                break
            continue
        if stripped.startswith("```"):
            if summary_lines:
                break
            continue
        # Found a real text line
        summary_lines.append(stripped)
        # Collect up to 2 lines for a reasonable summary
        if len(summary_lines) >= 2:
            break

    summary = " ".join(summary_lines)
    # Clean markdown formatting
    summary = re.sub(r"\*\*(.*?)\*\*", r"\1", summary)
    summary = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", summary)
    # Clean wikilinks [[title]] or [[title#section]]
    summary = re.sub(r"\[\[([^\]|]+?)(?:#[^\]]*?)?\]\]", r"\1", summary)
    if len(summary) > 300:
        summary = summary[:297] + "..."
    return summary


def extract_one_sentence(body: str) -> str:
    """Extract the 'One sentence' section from Explore notes."""
    in_section = False
    for line in body.split("\n"):
        stripped = line.strip()
        if stripped.startswith("## One sentence"):
            in_section = True
            continue
        if in_section:
            if stripped.startswith("##"):
                break
            if stripped:
                return stripped
    return ""


def convert_wikilinks(text: str, topic_slugs: dict) -> str:
    """Convert [[wikilinks]] to HTML links."""
    def replace_link(match):
        full = match.group(1)
        # Handle section links like [[07 - Self-Attention#Scaled Dot-Product]]
        parts = full.split("#", 1)
        title = parts[0].strip()
        section = parts[1].strip() if len(parts) > 1 else ""

        slug = topic_slugs.get(title, slugify(title))
        display = title
        if section:
            display = f"{title} § {section}"

        return f'<a href="topic.html?id={slug}" class="wikilink">{display}</a>'

    return re.sub(r"\[\[(.*?)\]\]", replace_link, text)


def convert_callouts(text: str) -> str:
    """Convert Obsidian callout blocks to HTML."""
    lines = text.split("\n")
    result = []
    i = 0
    while i < len(lines):
        line = lines[i]
        # Match callout start: > [!note], > [!tip], > [!important], > [!warning]
        callout_match = re.match(r"^>\s*\[!(note|tip|important|warning|caution)\]", line, re.IGNORECASE)
        if callout_match:
            ctype = callout_match.group(1).lower()
            callout_lines = []
            i += 1
            while i < len(lines) and lines[i].startswith(">"):
                content = lines[i][1:].strip()
                if content.startswith(">"):
                    content = content[1:].strip()
                callout_lines.append(content)
                i += 1
            content_html = "\n".join(callout_lines)
            icons = {"note": "📝", "tip": "💡", "important": "⚠️", "warning": "🚨", "caution": "🔥"}
            icon = icons.get(ctype, "📝")
            result.append(f'<div class="callout callout-{ctype}">')
            result.append(f'<div class="callout-header">{icon} {ctype.title()}</div>')
            result.append(f'<div class="callout-body">{content_html}</div>')
            result.append("</div>")
        else:
            result.append(line)
            i += 1
    return "\n".join(result)


def extract_sections(body: str) -> list[dict]:
    """Break markdown body into sections by headers."""
    sections = []
    current = {"level": 0, "title": "", "content": []}
    for line in body.split("\n"):
        header_match = re.match(r"^(#{1,6})\s+(.*)", line)
        if header_match:
            if current["content"] or current["title"]:
                current["content"] = "\n".join(current["content"])
                sections.append(current)
            level = len(header_match.group(1))
            title = header_match.group(2).strip()
            current = {"level": level, "title": title, "content": []}
        else:
            current["content"].append(line)

    if current["content"] or current["title"]:
        current["content"] = "\n".join(current["content"])
        sections.append(current)

    return sections


def extract_open_questions(body: str) -> list[dict]:
    """Extract open questions from Explore notes."""
    questions = []
    in_section = False
    for line in body.split("\n"):
        stripped = line.strip()
        if stripped.startswith("## Open questions"):
            in_section = True
            continue
        if in_section:
            if stripped.startswith("##"):
                break
            checked = re.match(r"^-\s*\[([ xX])\]\s*(.*)", stripped)
            if checked:
                questions.append({
                    "done": checked.group(1).lower() == "x",
                    "text": checked.group(2).strip(),
                })
    return questions


def get_note_number(filename: str) -> int:
    """Extract note number from filename like '07 - Self-Attention.md'."""
    match = re.match(r"^(\d+)", filename)
    return int(match.group(1)) if match else 999


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def build():
    """Main build function."""
    print("🔨 ModelCrafting Site Builder")
    print("=" * 50)

    # Ensure output dirs exist
    NOTES_DIR.mkdir(parents=True, exist_ok=True)

    topics = []
    topic_slugs = {}  # title -> slug mapping for link resolution

    # ------------------------------------------------------------------
    # Pass 1: Collect all topic titles and slugs
    # ------------------------------------------------------------------
    print("\n📖 Pass 1: Scanning topics...")

    # Core topics
    for category in CORE_CATEGORIES:
        cat_dir = VAULT_DIR / "Core" / category
        if not cat_dir.exists():
            continue
        for md_file in sorted(cat_dir.glob("*.md")):
            title = md_file.stem
            slug = slugify(title)
            topic_slugs[title] = slug

    # Explore topics
    for category in EXPLORE_CATEGORIES:
        cat_dir = VAULT_DIR / "Explore" / category
        if not cat_dir.exists():
            continue
        for md_file in sorted(cat_dir.glob("*.md")):
            title = md_file.stem
            slug = slugify(title)
            topic_slugs[title] = slug

    # Also add the index note
    topic_slugs["00 - Building GPT From Scratch"] = "index"
    topic_slugs["_Vault Guide"] = "vault-guide"

    print(f"   Found {len(topic_slugs)} topics")

    # ------------------------------------------------------------------
    # Pass 2: Process each topic
    # ------------------------------------------------------------------
    print("\n📝 Pass 2: Processing topics...")

    # Core topics
    for category in CORE_CATEGORIES:
        cat_dir = VAULT_DIR / "Core" / category
        if not cat_dir.exists():
            continue
        for md_file in sorted(cat_dir.glob("*.md")):
            title = md_file.stem
            slug = topic_slugs[title]
            content = md_file.read_text(encoding="utf-8")
            fm, body = parse_frontmatter(content)

            # Extract metadata
            note_num = get_note_number(md_file.name)
            summary = extract_summary(body)
            prereqs = extract_prereqs(fm, body)
            sections = extract_sections(body)

            # Convert wikilinks in the body
            processed_body = convert_wikilinks(body, topic_slugs)
            processed_body = convert_callouts(processed_body)

            topic = {
                "id": slug,
                "title": title,
                "category": category,
                "tier": "core",
                "depth": "implemented",
                "depthEmoji": "✅",
                "noteNumber": note_num,
                "summary": summary,
                "prereqs": prereqs,
                "order": note_num,
            }
            topics.append(topic)

            # Write individual note JSON
            note_data = {
                "id": slug,
                "title": title,
                "tier": "core",
                "category": category,
                "depth": "implemented",
                "depthEmoji": "✅",
                "summary": summary,
                "prereqs": prereqs,
                "sections": sections,
                "rawMarkdown": body,
                "processedMarkdown": processed_body,
                "openQuestions": [],
            }
            note_file = NOTES_DIR / f"{slug}.json"
            note_file.write_text(json.dumps(note_data, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"   ✅ Core/{category}/{title}")

    # Explore topics
    for category in EXPLORE_CATEGORIES:
        cat_dir = VAULT_DIR / "Explore" / category
        if not cat_dir.exists():
            continue
        for md_file in sorted(cat_dir.glob("*.md")):
            title = md_file.stem
            slug = topic_slugs[title]
            content = md_file.read_text(encoding="utf-8")
            fm, body = parse_frontmatter(content)

            depth = extract_depth(fm)
            depth_emoji = extract_depth_emoji(depth)
            one_sentence = extract_one_sentence(body)
            summary = one_sentence if one_sentence else extract_summary(body)
            prereqs = extract_prereqs(fm, body)
            sections = extract_sections(body)
            open_questions = extract_open_questions(body)

            # Learning order position
            learn_order = None
            if title in LEARNING_ORDER:
                learn_order = LEARNING_ORDER.index(title) + 1

            # Convert wikilinks
            processed_body = convert_wikilinks(body, topic_slugs)
            processed_body = convert_callouts(processed_body)

            topic = {
                "id": slug,
                "title": title,
                "category": category,
                "categoryQuestion": EXPLORE_QUESTIONS.get(category, ""),
                "tier": "explore",
                "depth": depth,
                "depthEmoji": depth_emoji,
                "summary": summary,
                "prereqs": prereqs,
                "learningOrder": learn_order,
                "openQuestionsCount": len(open_questions),
                "openQuestionsRemaining": sum(1 for q in open_questions if not q["done"]),
            }
            topics.append(topic)

            note_data = {
                "id": slug,
                "title": title,
                "tier": "explore",
                "category": category,
                "categoryQuestion": EXPLORE_QUESTIONS.get(category, ""),
                "depth": depth,
                "depthEmoji": depth_emoji,
                "summary": summary,
                "prereqs": prereqs,
                "sections": sections,
                "rawMarkdown": body,
                "processedMarkdown": processed_body,
                "openQuestions": open_questions,
                "learningOrder": learn_order,
            }
            note_file = NOTES_DIR / f"{slug}.json"
            note_file.write_text(json.dumps(note_data, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"   {'🟡' if depth == 'concept' else '🔴'} Explore/{category}/{title}")

    # ------------------------------------------------------------------
    # Write topics.json manifest
    # ------------------------------------------------------------------
    manifest = {
        "generatedAt": __import__("datetime").datetime.now().isoformat(),
        "totalTopics": len(topics),
        "coreCount": sum(1 for t in topics if t["tier"] == "core"),
        "exploreCount": sum(1 for t in topics if t["tier"] == "explore"),
        "coreCategories": CORE_CATEGORIES,
        "exploreCategories": EXPLORE_CATEGORIES,
        "exploreQuestions": EXPLORE_QUESTIONS,
        "learningOrder": LEARNING_ORDER,
        "topics": topics,
        "milestones": [
            {"year": "2016", "name": "LayerNorm", "desc": "Normalization idea that became central to transformer training"},
            {"year": "2017", "name": "Transformer", "desc": "Attention replaces recurrence for sequence modeling"},
            {"year": "2018", "name": "GPT-1, BERT", "desc": "Generative pretraining vs bidirectional understanding"},
            {"year": "2019", "name": "Transformer-XL, T5", "desc": "Longer context, unified text-to-text framing"},
            {"year": "2020", "name": "GPT-3, Scaling Laws, RAG", "desc": "Scale + in-context learning + retrieval"},
            {"year": "2021", "name": "Switch Transformer, RoPE, ALiBi", "desc": "Sparse scaling, better positions"},
            {"year": "2022", "name": "InstructGPT, Chinchilla, FlashAttention", "desc": "Alignment, compute-optimal, fast kernels"},
            {"year": "2023", "name": "LLaMA, GQA, QLoRA, Mamba", "desc": "Open LLM recipe, efficient adaptation, attention alternatives"},
            {"year": "2024–25", "name": "DeepSeekMoE, Mamba-2, Titans", "desc": "Sparse specialization, KV-cache compression, memory modules"},
        ],
        "architectureDiagram": (
            "token ids (B, T)\n"
            "     │\n"
            "     ├──► Token Embedding    (vocab_size, n_embd)\n"
            "     ├──► Position Embedding (block_size, n_embd)\n"
            "     │\n"
            "     ▼\n"
            "     x = tok_emb + pos_emb\n"
            "     │\n"
            "     ▼\n"
            "┌──── Transformer Block (×N) ─────────────────────────────────┐\n"
            "│  x = x + MultiHeadAttention(LayerNorm(x))                   │\n"
            "│  x = x + FeedForward(LayerNorm(x))                          │\n"
            "└──────────────────────────────────────────────────────────────┘\n"
            "     │\n"
            "     ▼\n"
            "     Final LayerNorm → Linear Head → Logits → Softmax → Loss"
        ),
        "modelStages": [
            {"stage": 1, "name": "Bigram", "params": "4,225", "context": "1 token", "components": "Embedding only"},
            {"stage": 2, "name": "+ Self-Attention", "params": "~9K", "context": "8 tokens", "components": "+ Q/K/V + Pos Emb"},
            {"stage": 3, "name": "+ Multi-Head", "params": "~9K", "context": "8 tokens", "components": "+ 4 parallel heads"},
            {"stage": 4, "name": "+ Feed-Forward", "params": "~10K", "context": "8 tokens", "components": "+ MLP layer"},
            {"stage": 5, "name": "Full GPT", "params": "~10.8M", "context": "256 tokens", "components": "6 blocks, 6 heads, dropout, LayerNorm"},
        ],
    }

    manifest_file = CONTENT_DIR / "topics.json"
    manifest_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n📦 Written topics.json ({len(topics)} topics)")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 50)
    print(f"✅ Build complete!")
    print(f"   Core topics:    {manifest['coreCount']}")
    print(f"   Explore topics: {manifest['exploreCount']}")
    print(f"   Output:         {SITE_DIR.resolve()}")
    print(f"\n   Open site/index.html in your browser to view the site.")


if __name__ == "__main__":
    build()
