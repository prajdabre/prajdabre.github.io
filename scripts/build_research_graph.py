#!/usr/bin/env python3
"""Generate assets/data/research_graph.json from _bibliography/papers.bib and _pages/talks.md.

Run from the repository root:
    python3 scripts/build_research_graph.py
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIB_PATH = ROOT / "_bibliography" / "papers.bib"
TALKS_PATH = ROOT / "_pages" / "talks.md"
OUT_PATH = ROOT / "assets" / "data" / "research_graph.json"

# Ordered research area hubs with concise labels, subtle palette hints, and match patterns.
# Matching runs on lowercased title + venue (+ extra context for talks).
HUBS = [
    {
        "id": "mt",
        "label": "Machine Translation",
        "color_light": "#1D4ED8",
        "color_dark": "#60A5FA",
        "patterns": [
            r"\bmachine translation\b", r"\bnmt\b", r"\bmnmt\b", r"\bsmt\b", r"\brbmt\b",
            r"\btranslation\b", r"\btranslate\b", r"\bwmt\b", r"\bwat\b", r"\bdecomt\b",
            r"\bcycledistill\b", r"\bindictrans", r"\bback-?translation\b", r"\bmulti-source\b",
            r"\bparallel\b", r"\bmixmt\b", r"\bpost-editing\b", r"\bquality estimation\b",
            r"\bbytf\b", r"\bhybridization\b", r"\binline tag\b",
        ],
    },
    {
        "id": "indic",
        "label": "Indic & Low-Resource",
        "color_light": "#0284C7",
        "color_dark": "#38BDF8",
        "patterns": [
            r"\bindic\b", r"\bindian\b", r"\bhindi\b", r"\bmarathi\b", r"\btamil\b",
            r"\bbengali\b", r"\bodia\b", r"\bkhmer\b", r"\bprahokbart\b", r"\bpralekha\b",
            r"\bbhasaanuvaad\b", r"\bairavata\b", r"\bhindibart\b", r"\bhinglish\b",
            r"\blow[- ]resource\b", r"\bunder[- ]resourced\b", r"\bnew languages?\b",
            r"\bafrican\b", r"\bnglueni\b", r"\basian\b", r"\bsanskrit\b", r"\bnepali\b",
            r"\bgujarati\b", r"\bmalayalam\b", r"\btelugu\b", r"\bkannada\b", r"\bmyanmar\b",
            r"\bdravidian\b", r"\brelated languages?\b", r"\bindicbart", r"\bindictrans",
            r"\bindicllm", r"\bindicrag", r"\bindicifeval", r"\bindicinstruct",
            r"\broman(?:setu|lens)\b", r"\bsinhala\b", r"\burdu\b", r"\bpashto\b", r"\bthai\b",
            r"\bmorisi", r"\bcreole",
        ],
    },
    {
        "id": "multimodal",
        "label": "Multimodal & VLMs",
        "color_light": "#7C3AED",
        "color_dark": "#A78BFA",
        "patterns": [
            r"\bmultimodal\b", r"\bvisual\b", r"\bvision\b", r"\bvlm\b", r"\bvqa\b",
            r"\bcvqa\b", r"\bworldcuisines\b", r"\bcammt\b", r"\bimage\b", r"\bvideo",
            r"\btikzero\b", r"\bgraphics program\b", r"\bfigure caption\b", r"\bscicap\b",
            r"\bbraille\b", r"\bocr\b", r"\bmulticultur",
        ],
    },
    {
        "id": "llm",
        "label": "LLMs & Post-Training",
        "color_light": "#4F46E5",
        "color_dark": "#818CF8",
        "patterns": [
            r"\bllm\b", r"\bllms\b", r"\blarge language model", r"\binstruction[- ]follow",
            r"\binstruction[- ]tun", r"\bairavata\b", r"\bpre-?train", r"\bfine-?tun",
            r"\bprompting\b", r"\bprompt\b", r"\btransformer", r"\bbert\b", r"\bbart\b",
            r"\bseq2seq\b", r"\bsequence-to-sequence\b", r"\blanguage model",
            r"\bgenerative\b", r"\bgan\b", r"\bgenerative adversarial\b", r"\bfoundation model",
            r"\bmultilingual model", r"\bautoregressive\b", r"\bword sense disambiguation\b",
            r"\bin-context\b", r"\badapter", r"\bdistill", r"\bscaling\b", r"\bmassively multilingual\b",
        ],
    },
    {
        "id": "eval",
        "label": "Evaluation & Benchmarks",
        "color_light": "#0D9488",
        "color_dark": "#2DD4BF",
        "patterns": [
            r"\bevaluat", r"\bbenchmark", r"\bmetric", r"\bscorer\b", r"\bctq\b",
            r"\bbytf\b", r"\bquality estimation\b", r"\bifeval\b", r"\bauto evaluation\b",
            r"\bcia\b", r"\brobustness\b", r"\bperturbation", r"\bmos prediction\b",
            r"\bhuman rating", r"\bshared task\b", r"\bdataset", r"\bcorpus\b",
            r"\bcreoleval\b", r"\bnglueni\b", r"\bsurvey\b", r"\boverview of the\b",
            r"\bfindings of the\b", r"\bcomparison of\b", r"\bempirical comparison\b",
            r"\binvestigation\b", r"\bwhat matters\b",
        ],
    },
    {
        "id": "reasoning",
        "label": "Reasoning",
        "color_light": "#DB2777",
        "color_dark": "#F472B6",
        "patterns": [
            r"\breasoning\b", r"\briddlebench\b", r"\blingua franca\b",
            r"\bword sense disambiguation\b", r"\bpragmatic", r"\bquestion answering\b",
            r"\bcomprehension\b", r"\bverifiable instruction",
        ],
    },
    {
        "id": "creole_dialect",
        "label": "Creoles & Dialects",
        "color_light": "#EA580C",
        "color_dark": "#FB923C",
        "patterns": [
            r"\bcreole", r"\bdialect", r"\bmorisien\b", r"\bmauritian\b", r"\bkadodi\b",
            r"\bcode-?mix", r"\bhinglish\b", r"\bmixmt\b", r"\bsociolinguistic",
            r"\bvariety\b", r"\bregional\b", r"\bmultilingual creole\b",
        ],
    },
    {
        "id": "speech",
        "label": "Speech & Accessibility",
        "color_light": "#059669",
        "color_dark": "#34D399",
        "patterns": [
            r"\bspeech\b", r"\basr\b", r"\bwhisper\b", r"\bpunctuation\b", r"\bcadence\b",
            r"\baudio\b", r"\btranscription\b", r"\bsimultaneous\b", r"\biwsl?t\b",
            r"\breal-time\b", r"\bbraille\b", r"\bmos\b", r"\bspoken\b", r"\bacoustic\b",
            r"\bvoice\b", r"\bstreaming\b", r"\bprosod", r"\bspeaker\b",
        ],
    },
    {
        "id": "efficiency",
        "label": "Efficiency & Decoding",
        "color_light": "#2563EB",
        "color_dark": "#93C5FD",
        "patterns": [
            r"\befficien", r"\bprun", r"\bcompress", r"\bcompact\b", r"\bdistill",
            r"\bquantiz", r"\bfewer layers\b", r"\bmulti-layer\b", r"\bdeep\b.*\bshallow\b",
            r"\bshallow\b", r"\bdecod", r"\bbeam\b", r"\btop-b\b", r"\bentropic\b",
            r"\bsoftmax\b", r"\bfaster\b", r"\bspeed\b", r"\brecurrent\b", r"\bsparse\b",
            r"\bsupershaper\b", r"\biterabre\b", r"\bblock reduction\b", r"\bdropout\b",
            r"\blite\b", r"\bparameter[- ]efficien", r"\badapter", r"\blightweight\b",
            r"\bweight sharing\b", r"\bflexible\b", r"\bmemory\b",
        ],
    },
    {
        "id": "scripts",
        "label": "Scripts & Morphology",
        "color_light": "#9333EA",
        "color_dark": "#C084FC",
        "patterns": [
            r"\bscript", r"\btransliterat", r"\bromaniz", r"\bromanlens\b", r"\bromansetu\b",
            r"\bdevanagari\b", r"\bsubword\b", r"\btokeniz", r"\bbyte level\b", r"\bbytf\b",
            r"\bmorpholog", r"\baffix\b", r"\bpunctuation\b", r"\bwriting system",
            r"\bsegmentation\b", r"\bcharacter[- ]", r"\bfactored\b", r"\btag transfer\b",
            r"\borthograph", r"\bspelling\b",
        ],
    },
    {
        "id": "culture",
        "label": "Cultural Grounding",
        "color_light": "#E11D48",
        "color_dark": "#FB7185",
        "patterns": [
            r"\bcultur", r"\bcuisine", r"\bworldcuisines\b", r"\bcvqa\b", r"\bcammt\b",
            r"\bpragmatic", r"\bmulticultur", r"\bkadodi\b", r"\bdivers", r"\bhonorific",
            r"\bpoliteness\b", r"\bindigen", r"\bsocial\b",
        ],
    },
    {
        "id": "nlg_rag",
        "label": "NLG, RAG & Representations",
        "color_light": "#475569",
        "color_dark": "#CBD5E1",
        "patterns": [
            r"\brag\b", r"\bretrieval", r"\bsummar", r"\bnlg\b", r"\bnatural language generation\b",
            r"\bcaption", r"\bparaphras", r"\bknowledge[- ]augment", r"\bdocument alignment\b",
            r"\bpralekha\b", r"\brepresentation", r"\balignment hurts\b", r"\bembedding",
            r"\bdomain adaptation\b", r"\bmulti-domain\b", r"\bcross-lingual\b",
            r"\bmonolingual\b", r"\bdata selection\b", r"\bdata augmentation\b",
            r"\bnoise\b", r"\bsynthetic\b",
        ],
    },
]

COMPILED_HUBS = [
    (h["id"], [re.compile(p, re.I) for p in h["patterns"]]) for h in HUBS
]


def clean_tex(s: str) -> str:
    if not s:
        return ""
    s = re.sub(r"\{\\'([a-zA-Z])\}", lambda m: m.group(1), s)
    s = re.sub(r"\{\\v\{([a-zA-Z])\}\}", lambda m: m.group(1), s)
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\\&", "&").replace("--", "–").replace("``", '"').replace("''", '"')
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_field(entry: str, name: str) -> str:
    m = re.search(rf"\b{name}\s*=\s*\{{([^{{}}]*(?:\{{[^{{}}]*\}}[^{{}}]*)*)\}}", entry, re.S | re.I)
    if not m:
        m = re.search(rf'\b{name}\s*=\s*"([^"]*)"', entry, re.S | re.I)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def parse_papers() -> list[dict]:
    txt = BIB_PATH.read_text(encoding="utf-8")
    raw_entries = [e.strip() for e in re.split(r"\n(?=@)", txt.strip()) if e.strip().startswith("@")]
    papers = []

    for e in raw_entries:
        m_head = re.match(r"@(\w+)\s*\{\s*([^,]+),", e)
        if not m_head:
            continue
        key = m_head.group(2).strip()
        title = clean_tex(extract_field(e, "title"))
        author_raw = clean_tex(extract_field(e, "author"))
        # Shorten long author lists nicely for card display
        raw_authors = [a.strip() for a in author_raw.split(" and ") if a.strip()]
        authors_list = []
        for a in raw_authors:
            if "," in a:
                parts = [p.strip() for p in a.split(",", 1)]
                authors_list.append(f"{parts[1]} {parts[0]}".strip())
            else:
                authors_list.append(a)
        if len(authors_list) > 5:
            authors_disp = ", ".join(authors_list[:5]) + f" +{len(authors_list) - 5} more"
        else:
            authors_disp = ", ".join(authors_list)

        year_raw = extract_field(e, "year")
        year = int(year_raw) if year_raw.isdigit() else None
        venue = clean_tex(extract_field(e, "booktitle") or extract_field(e, "journal"))
        arxiv = extract_field(e, "arxiv").strip()
        html = extract_field(e, "html").strip()
        pdf = extract_field(e, "pdf").strip()
        doi = extract_field(e, "doi").strip()

        links = []
        if html:
            label = "ACL Anthology" if "aclanthology.org" in html else ("arXiv" if "arxiv.org" in html else ("OpenReview" if "openreview.net" in html else "Paper"))
            links.append({"label": label, "url": html})
        if arxiv and not any("arxiv.org" in l["url"] for l in links):
            links.append({"label": "arXiv", "url": f"https://arxiv.org/abs/{arxiv}"})
        if pdf and not any(l["url"] == pdf for l in links):
            links.append({"label": "PDF", "url": pdf})
        if doi and not any(doi in l["url"] for l in links):
            links.append({"label": "DOI", "url": f"https://doi.org/{doi}"})

        haystack = f"{title} {venue} {key}".lower()
        hubs = [hid for hid, regexes in COMPILED_HUBS if any(r.search(haystack) for r in regexes)]
        if not hubs:
            # Fallback to NLG/MT for edge-case general papers
            hubs = ["mt" if "wmt" in haystack or "wat" in haystack else "nlg_rag"]

        papers.append({
            "id": f"paper:{key}",
            "bib_key": key,
            "kind": "paper",
            "title": title,
            "authors": authors_disp,
            "year": year,
            "venue": venue or ("arXiv preprint" if arxiv else ""),
            "links": links,
            "hubs": hubs,
        })

    return papers


def parse_talks() -> list[dict]:
    txt = TALKS_PATH.read_text(encoding="utf-8")
    talks = []
    current_year = None
    idx = 0

    for line in txt.splitlines():
        m_year = re.match(r"^###\s+(\d{4})", line.strip())
        if m_year:
            current_year = int(m_year.group(1))
            continue
        if not line.strip().startswith("- ") or current_year is None:
            continue

        idx += 1
        raw_item = line.strip()[2:].strip()
        # Extract all markdown links
        md_links = re.findall(r"\[([^\]]+)\]\((https?://[^)]+)\)", raw_item)
        # Strip markdown links to readable plain text
        plain = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1", raw_item)
        plain = plain.replace('"', "").replace("  ", " ").strip().rstrip(".")

        links = []
        seen_urls = set()
        for label, url in md_links:
            if url in seen_urls:
                continue
            seen_urls.add(url)
            ll = label.lower()
            if "youtube" in url or "video" in ll:
                nice = "Video"
            elif "docs.google.com/presentation" in url or "slides" in ll:
                nice = "Slides"
            elif "colab" in url:
                nice = "Colab"
            elif "aclanthology.org" in url:
                nice = "ACL Anthology"
            elif "github.com" in url:
                nice = "GitHub"
            else:
                nice = "Link"
            links.append({"label": nice, "url": url})

        # Determine talk kind/venue cleanly
        pl = plain.lower()
        if "tutorial" in pl:
            venue = "Tutorial"
        elif "guest lecture" in pl or "invited lecture" in pl:
            venue = "Invited Lecture"
        elif "invited talk" in pl:
            venue = "Invited Talk"
        elif "virtual talk" in pl:
            venue = "Virtual Talk"
        else:
            venue = "Talk"

        # Prefer clean shorter title from first link if it's descriptive, else plain text
        title = plain
        if md_links and len(md_links[0][0]) > 14:
            title = md_links[0][0].strip()
        after = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1", raw_item)
        for tag in ["EMNLP 2025", "AACL-IJCNLP 2023", "COLING 2020", "IJCNLP 2017", "MSR, India", "OdiaGenAI workshop", "MBZUAI", "Kyoto University", "AI4Bharat"]:
            if tag.lower() in after.lower():
                venue = f"{venue} · {tag}"
                break

        haystack = f"{plain} {title}".lower()
        hubs = [hid for hid, regexes in COMPILED_HUBS if any(r.search(haystack) for r in regexes)]
        if not hubs:
            hubs = ["llm"]

        talks.append({
            "id": f"talk:{current_year}-{idx}",
            "kind": "talk",
            "title": title,
            "authors": "Raj Dabre",
            "year": current_year,
            "venue": venue,
            "links": links,
            "hubs": hubs,
        })

    return talks


def main() -> None:
    papers = parse_papers()
    talks = parse_talks()
    items = papers + talks

    # Build hub-to-hub edge weights based on co-occurring papers/talks
    hub_counts = Counter()
    pair_counts = Counter()
    for it in items:
        hs = sorted(set(it["hubs"]))
        for h in hs:
            hub_counts[h] += 1
        for i in range(len(hs)):
            for j in range(i + 1, len(hs)):
                pair_counts[(hs[i], hs[j])] += 1

    hub_out = []
    for h in HUBS:
        hid = h["id"]
        hub_out.append({
            "id": hid,
            "label": h["label"],
            "colorLight": h["color_light"],
            "colorDark": h["color_dark"],
            "count": hub_counts[hid],
            "paperCount": sum(1 for it in papers if hid in it["hubs"]),
            "talkCount": sum(1 for it in talks if hid in it["hubs"]),
        })

    hub_edges = [
        {"source": a, "target": b, "weight": w}
        for (a, b), w in pair_counts.most_common()
        if w >= 2
    ]

    data = {
        "meta": {
            "paperCount": len(papers),
            "talkCount": len(talks),
            "hubCount": len(hub_out),
        },
        "hubs": hub_out,
        "hubEdges": hub_edges,
        "items": items,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")
    print(f"Papers: {len(papers)}, Talks: {len(talks)}, Total items: {len(items)}, Hub edges: {len(hub_edges)}")
    print("\nHub breakdown:")
    for h in hub_out:
        print(f"  {h['label']:28s} total={h['count']:3d} (papers={h['paperCount']:3d}, talks={h['talkCount']:2d})")


if __name__ == "__main__":
    main()
