#!/usr/bin/env python3
"""
gs_radar.py — Report settimanale su 3D Gaussian Splatting / 3D generation.

Unisce in un unico report due fonti:
  A) arXiv API        -> paper nuovi (il ruolo "Scholar Inbox": il feed grezzo)
  B) awesome-3dgs     -> aggiunte curate alla lista di MrNeRF (diff settimanale)

La venue (CVPR/ECCV/NeurIPS/...) viene recuperata per TUTTO in un unico
passaggio via Semantic Scholar, usando l'arXiv ID. I preprint senza venue
ancora assegnata finiscono nel gruppo "Preprint (arXiv)".

Stato persistente in --state (JSON): ricordando gli ID già visti, ogni run
mostra solo le NOVITA' della settimana.

Dipendenze:  pip install pyyaml        (requests NON necessario: usa urllib)
Uso tipico:  python gs_radar.py --days 7 --out report.md
Cron sett.:  0 9 * * 1  cd /path && python gs_radar.py --days 7 --out report.md
             (per datare il file: usa $(date +%F) nel comando di shell)
"""

import argparse
import datetime as dt
import html
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import yaml

# --------------------------------------------------------------------------
# CONFIG — modifica qui le keyword se vuoi restringere/allargare il dominio
# --------------------------------------------------------------------------
ARXIV_QUERIES = [
    '"gaussian splatting"',
    '"3d generation"',
    '"text-to-3d"',
    '"3d gaussian"',
]
ARXIV_CATEGORIES = ["cs.CV", "cs.GR", "cs.LG"]  # filtro categoria (OR)
AWESOME_YAML_URL = (
    "https://raw.githubusercontent.com/MrNeRF/"
    "awesome-3D-gaussian-splatting/main/awesome_3dgs_papers.yaml"
)
S2_BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"

# Ordine di priorità con cui i gruppi-venue compaiono nel report.
VENUE_ORDER = [
    "CVPR", "ICCV", "ECCV", "NeurIPS", "ICLR", "ICML",
    "SIGGRAPH", "SIGGRAPH Asia", "AAAI", "ACM MM", "WACV",
    "3DV", "BMVC", "TPAMI", "TOG", "IROS", "ICRA", "CoRL", "RAL",
]
USER_AGENT = "gs-radar/1.0 (personal research digest)"


# --------------------------------------------------------------------------
# Utilità
# --------------------------------------------------------------------------
def _get(url, data=None, headers=None, timeout=30):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    req.add_header("User-Agent", USER_AGENT)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def arxiv_id_from_url(u):
    if not u or u == "None":
        return None
    m = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", u)
    return m.group(1) if m else None


def norm_title(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (t or "").lower())).strip()


def load_state(path):
    if os.path.exists(path):
        with open(path) as f:
            s = json.load(f)
            s.setdefault("seen_ids", [])
            s.setdefault("seen_titles", [])
            return s
    return {"seen_ids": [], "seen_titles": []}


def save_state(path, state):
    with open(path, "w") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


# --------------------------------------------------------------------------
# Fonte A — arXiv
# --------------------------------------------------------------------------
def fetch_arxiv(days, max_results=200):
    """Paper arXiv recenti che matchano le keyword nelle categorie scelte."""
    kw = " OR ".join(f"all:{q}" for q in ARXIV_QUERIES)
    cats = " OR ".join(f"cat:{c}" for c in ARXIV_CATEGORIES)
    search = f"({kw}) AND ({cats})"
    params = urllib.parse.urlencode({
        "search_query": search,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    })
    url = f"http://export.arxiv.org/api/query?{params}"
    raw = _get(url, timeout=60)

    ns = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(raw)
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)
    papers = []
    for e in root.findall("a:entry", ns):
        published = e.findtext("a:published", default="", namespaces=ns)
        try:
            pub_dt = dt.datetime.fromisoformat(published.replace("Z", "+00:00"))
        except ValueError:
            continue
        if pub_dt < cutoff:
            continue
        abs_url = e.findtext("a:id", default="", namespaces=ns)
        aid = arxiv_id_from_url(abs_url)
        authors = [a.findtext("a:name", default="", namespaces=ns)
                   for a in e.findall("a:author", ns)]
        papers.append({
            "id": aid,
            "title": " ".join(e.findtext("a:title", "", ns).split()),
            "authors": ", ".join(authors[:8]),
            "year": str(pub_dt.year),
            "date": pub_dt.date().isoformat(),
            "paper": abs_url,
            "project_page": None,
            "code": None,
            "tags": [],
            "abstract": " ".join(e.findtext("a:summary", "", ns).split()),
            "source": "arxiv",
            "venue": None,
        })
    return papers


# --------------------------------------------------------------------------
# Fonte B — awesome-3dgs (MrNeRF), diff strutturato
# --------------------------------------------------------------------------
def fetch_awesome():
    raw = _get(AWESOME_YAML_URL, timeout=60)
    data = yaml.safe_load(raw)
    papers = []
    for e in data:
        if not isinstance(e, dict):
            continue
        tags = e.get("tags")
        if isinstance(tags, str):
            try:
                tags = yaml.safe_load(tags)
            except Exception:
                tags = []
        papers.append({
            "id": arxiv_id_from_url(e.get("paper")),
            "key": e.get("id"),
            "title": (e.get("title") or "").strip(),
            "authors": e.get("authors") or "",
            "year": str(e.get("year") or ""),
            "date": (e.get("publication_date") or "")[:10] or None,
            "paper": e.get("paper"),
            "project_page": None if e.get("project_page") in (None, "None") else e.get("project_page"),
            "code": None if e.get("code") in (None, "None") else e.get("code"),
            "tags": tags or [],
            "abstract": " ".join((e.get("abstract") or "").split()),
            "source": "awesome-3dgs",
            "venue": None,
        })
    return papers


# --------------------------------------------------------------------------
# Arricchimento venue — Semantic Scholar batch (best-effort)
# --------------------------------------------------------------------------
def enrich_venues(papers):
    ids = sorted({p["id"] for p in papers if p.get("id")})
    if not ids:
        return
    venue_by_id = {}
    # S2 batch: max ~500 id per chiamata
    for i in range(0, len(ids), 400):
        chunk = ids[i:i + 400]
        body = json.dumps({"ids": [f"ARXIV:{x}" for x in chunk]}).encode()
        url = (S2_BATCH_URL +
               "?fields=externalIds,venue,publicationVenue,year")
        try:
            raw = _get(url, data=body,
                       headers={"Content-Type": "application/json"}, timeout=60)
            for rec in json.loads(raw):
                if not rec:
                    continue
                ax = (rec.get("externalIds") or {}).get("ArXiv")
                venue = rec.get("venue") or (
                    (rec.get("publicationVenue") or {}).get("name"))
                if ax and venue:
                    venue_by_id[ax] = venue.strip()
        except Exception as ex:  # rete/limiti: degrada senza rompere
            print(f"  [warn] enrich venue fallito su un blocco: {ex}",
                  file=sys.stderr)
        time.sleep(1.2)  # gentile col rate limit non autenticato
    for p in papers:
        if p.get("id") in venue_by_id:
            p["venue"] = venue_by_id[p["id"]]


# --------------------------------------------------------------------------
# Merge + dedup + filtro novità
# --------------------------------------------------------------------------
def merge_new(arxiv_p, awesome_p, state):
    seen_ids = set(state["seen_ids"])
    seen_titles = set(state["seen_titles"])
    out, batch_ids, batch_titles = {}, set(), set()

    # awesome ha priorità (porta link a code/project); arxiv riempie i buchi
    for p in awesome_p + arxiv_p:
        key = p.get("id") or norm_title(p["title"])
        is_new = (p.get("id") not in seen_ids if p.get("id")
                  else norm_title(p["title"]) not in seen_titles)
        if not is_new:
            continue
        if key in out:  # dedup tra le due fonti
            if not out[key].get("code") and p.get("code"):
                out[key]["code"] = p["code"]
            if not out[key].get("project_page") and p.get("project_page"):
                out[key]["project_page"] = p["project_page"]
            if not out[key].get("abstract") and p.get("abstract"):
                out[key]["abstract"] = p["abstract"]
            continue
        out[key] = p
        if p.get("id"):
            batch_ids.add(p["id"])
        nt = norm_title(p["title"])
        if nt:
            batch_titles.add(nt)

    state["seen_ids"] = sorted(seen_ids | batch_ids)
    state["seen_titles"] = sorted(seen_titles | batch_titles)
    return list(out.values())


# --------------------------------------------------------------------------
# Report markdown raggruppato per venue
# --------------------------------------------------------------------------
def venue_bucket(v):
    if not v:
        return "Preprint (arXiv)"
    vl = v.lower()
    for canon in VENUE_ORDER:
        if canon.lower() in vl:
            return canon
    return v  # venue riconosciuta ma non in lista: la teniamo com'è


def venue_sort_key(name):
    if name in VENUE_ORDER:
        return (0, VENUE_ORDER.index(name))
    if name == "Preprint (arXiv)":
        return (2, 0)
    return (1, name)


def origine_str(p):
    """Stringa 'origine' leggibile: venue+anno se nota, altrimenti preprint."""
    v = p.get("venue")
    year = p.get("year") or ""
    if v:
        bucket = venue_bucket(v)
        label = bucket if bucket in VENUE_ORDER else v
        return f"{label} {year}".strip()
    return f"arXiv (preprint) · {p.get('date') or year}".strip(" ·")


def venues_by_recency(by_venue):
    """Ordina i gruppi-venue dal piu' recente (paper piu' nuovo) al piu' vecchio."""
    def newest(v):
        return max((p.get("date") or "" for p in by_venue[v]), default="")
    return sorted(by_venue, key=newest, reverse=True)


def render(papers, days):
    by_venue = {}
    for p in papers:
        by_venue.setdefault(venue_bucket(p.get("venue")), []).append(p)

    today = dt.date.today().isoformat()
    lines = [
        f"# 3DGS & 3D Generation — radar settimanale ({today})",
        "",
        f"Finestra: ultimi {days} giorni · novità totali: **{len(papers)}**",
        "",
    ]
    if not papers:
        lines.append("_Nessun paper nuovo in questa finestra._")
        return "\n".join(lines)

    # indice rapido in cima
    for venue in venues_by_recency(by_venue):
        lines.append(f"- {venue}: {len(by_venue[venue])}")
    lines.append("")

    for venue in venues_by_recency(by_venue):
        items = sorted(by_venue[venue], key=lambda x: x.get("date") or "", reverse=True)
        lines.append(f"## {venue}  ({len(items)})")
        lines.append("")
        for p in items:
            links = []
            if p.get("paper"):
                links.append(f"[paper]({p['paper']})")
            if p.get("project_page"):
                links.append(f"[project]({p['project_page']})")
            if p.get("code"):
                links.append(f"[code]({p['code']})")
            src = "novità su arXiv" if p["source"] == "arxiv" else "aggiunta a awesome-3dgs"
            tags = p.get("tags") or []
            abstract = p.get("abstract") or "_(abstract non disponibile)_"

            lines.append(f"### {p['title']}")
            lines.append("")
            lines.append(f"- **Codice:** `{p.get('id') or '—'}`")
            lines.append(f"- **Autori:** {p.get('authors') or '—'}")
            lines.append(f"- **Origine:** {origine_str(p)}  ·  _{src}_")
            if tags:
                lines.append(f"- **Tag:** {', '.join(tags)}")
            if links:
                lines.append(f"- **Link:** {' · '.join(links)}")
            lines.append("")
            lines.append(f"**Abstract.** {abstract}")
            lines.append("")
            lines.append("---")
            lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Rendering per Telegram: testo semplice, link "nudi" (auto-cliccabili),
# spezzato in piu' messaggi sotto il limite, mai a meta' di un paper.
# --------------------------------------------------------------------------
TG_LIMIT = 3800          # margine sotto il limite reale di 4096 caratteri
TG_MAX_MESSAGES = 15     # tetto anti-flood (utile dopo un reset dello stato)
TG_ABSTRACT_CHARS = 300  # abstract accorciato nei messaggi Telegram (0 = intero)

# Filtro venue (interruttore): "all" = tutto; "major" = solo venue importanti
# (piu' i preprint, che altrimenti sparirebbero perche' non hanno ancora venue).
VENUE_MODE = "all"
MAJOR_VENUES = {"CVPR", "ICCV", "ECCV", "NeurIPS", "ICLR", "ICML",
                "SIGGRAPH", "SIGGRAPH Asia"}
INCLUDE_PREPRINTS = True
MIN_YEAR = 2025          # tieni solo paper dal 2025 in poi (None = nessun limite)


def paper_year(p):
    for v in (p.get("year"), p.get("date")):
        m = re.search(r"(20\d{2})", str(v or ""))
        if m:
            return int(m.group(1))
    return None


def _short(text, n):
    text = (text or "").strip()
    if n <= 0 or len(text) <= n:
        return text
    cut = text[:n]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if end > n * 0.5:
        return cut[:end + 1]
    return cut.rsplit(" ", 1)[0] + "…"


def passes_venue(p):
    if VENUE_MODE != "major":
        return True
    b = venue_bucket(p.get("venue"))
    if b == "Preprint (arXiv)":
        return INCLUDE_PREPRINTS
    return b in MAJOR_VENUES


def _tg_block(p):
    title = html.escape(p["title"])
    meta = html.escape(f"{p.get('id') or '—'} · {origine_str(p)}")
    authors = html.escape(p.get("authors") or "—")
    abstract = html.escape(
        _short(p.get("abstract"), TG_ABSTRACT_CHARS) or "(abstract non disponibile)")
    parts = [f"▸ <b>{title}</b>", meta, authors, "", abstract]
    links = []
    if p.get("paper"):
        links.append(f'<a href="{html.escape(p["paper"])}">Paper</a>')
    if p.get("project_page"):
        links.append(f'<a href="{html.escape(p["project_page"])}">Project</a>')
    if p.get("code"):
        links.append(f'<a href="{html.escape(p["code"])}">Code</a>')
    if links:
        parts.append("")
        parts.append(" · ".join(links))
    return "\n".join(parts)


def render_telegram(papers, days):
    by_venue = {}
    for p in papers:
        by_venue.setdefault(venue_bucket(p.get("venue")), []).append(p)

    today = dt.date.today().isoformat()
    order = venues_by_recency(by_venue)
    idx = html.escape(" · ".join(f"{v}: {len(by_venue[v])}" for v in order))
    blocks = [f"📡 <b>3DGS Radar — {len(papers)} nuovi paper ({today})</b>\n\n{idx}"]

    shown = 0
    truncated = 0
    for venue in order:
        items = sorted(by_venue[venue], key=lambda x: x.get("date") or "", reverse=True)
        blocks.append(f"—— <b>{html.escape(venue)} ({len(items)})</b> ——")
        for p in items:
            if shown >= 200:           # limite di sicurezza assoluto
                truncated += 1
                continue
            blocks.append(_tg_block(p))
            shown += 1

    # impacchetta i blocchi in messaggi sotto TG_LIMIT
    messages, cur = [], ""
    for b in blocks:
        b = b[:TG_LIMIT]              # safety: un singolo blocco enorme viene tagliato
        if cur and len(cur) + len(b) + 2 > TG_LIMIT:
            messages.append(cur)
            cur = b
        else:
            cur = f"{cur}\n\n{b}" if cur else b
    if cur:
        messages.append(cur)

    if len(messages) > TG_MAX_MESSAGES:
        extra = sum(m.count("▸ ") for m in messages[TG_MAX_MESSAGES:])
        messages = messages[:TG_MAX_MESSAGES]
        messages.append(f"… e altri ~{extra} paper non mostrati qui. "
                        f"Report completo (con tutto) nel repository GitHub.")
    return messages


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Report settimanale 3DGS / 3D generation")
    ap.add_argument("--days", type=int, default=7, help="finestra in giorni (default 7)")
    ap.add_argument("--out", default="gs_report.md", help="file markdown di output")
    ap.add_argument("--state", default="gs_state.json", help="file di stato (ID già visti)")
    ap.add_argument("--no-venue", action="store_true", help="salta l'arricchimento venue (S2)")
    ap.add_argument("--no-arxiv", action="store_true", help="usa solo la lista awesome-3dgs")
    ap.add_argument("--no-awesome", action="store_true", help="usa solo arXiv")
    ap.add_argument("--telegram-dir", default=None,
                    help="se impostato, scrive i messaggi Telegram pronti in questa cartella")
    args = ap.parse_args()

    state = load_state(args.state)

    arxiv_p = [] if args.no_arxiv else _safe("arXiv", fetch_arxiv, args.days)
    awesome_p = [] if args.no_awesome else _safe("awesome-3dgs", fetch_awesome)

    new = merge_new(arxiv_p, awesome_p, state)
    print(f"Novità grezze: {len(new)}")

    if MIN_YEAR:
        new = [p for p in new if (paper_year(p) or MIN_YEAR) >= MIN_YEAR]
        print(f"Dopo filtro anno (>= {MIN_YEAR}): {len(new)}")

    if new and not args.no_venue:
        print("Arricchimento venue via Semantic Scholar…")
        enrich_venues(new)

    if VENUE_MODE == "major":
        new = [p for p in new if passes_venue(p)]
        print(f"Dopo filtro venue ({VENUE_MODE}): {len(new)}")

    print(f"NEW_COUNT={len(new)}")  # riga ASCII per il workflow CI

    report = render(new, args.days)
    with open(args.out, "w") as f:
        f.write(report)

    if args.telegram_dir and new:
        os.makedirs(args.telegram_dir, exist_ok=True)
        for old in os.listdir(args.telegram_dir):
            if old.startswith("msg_") and old.endswith(".txt"):
                os.remove(os.path.join(args.telegram_dir, old))
        msgs = render_telegram(new, args.days)
        for i, m in enumerate(msgs, 1):
            with open(os.path.join(args.telegram_dir, f"msg_{i:03d}.txt"), "w") as f:
                f.write(m)
        print(f"Messaggi Telegram scritti: {len(msgs)} in {args.telegram_dir}")

    save_state(args.state, state)
    print(f"Report scritto in: {args.out}")
    print(f"Stato aggiornato:  {args.state}")


def _safe(name, fn, *a):
    try:
        res = fn(*a)
        print(f"  {name}: {len(res)} voci")
        return res
    except Exception as ex:
        print(f"  [warn] {name} non raggiungibile: {ex}", file=sys.stderr)
        return []


if __name__ == "__main__":
    main()
