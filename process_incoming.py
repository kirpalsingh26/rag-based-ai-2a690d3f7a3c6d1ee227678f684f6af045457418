import json
import os
import re
import sys
import time
import joblib
import numpy as np
import requests
from rich import box
from rich.align import Align
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "bge-m3")
LLM_MODEL = os.environ.get("OLLAMA_LLM_MODEL", "llama3.2")
EMBEDDINGS_PATH = "embeddings.joblib"
MIN_SIMILARITY = 0.48
TOP_RESULTS = 6

STOPWORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "can", "do",
    "does", "explain", "for", "from", "how", "i", "in", "is", "it", "me",
    "of", "on", "or", "please", "tell", "that", "the", "this", "to", "use",
    "what", "when", "where", "which", "who", "why", "will", "with", "you",
}

console = Console()
_session = requests.Session()
_session.trust_env = False


def create_embedding(text_list):
    """Fetch embeddings from the local Ollama server."""
    r = _session.post(
        f"{OLLAMA_BASE_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": text_list},
        timeout=60,
    )
    r.raise_for_status()
    data = r.json()
    if "embeddings" not in data:
        raise ValueError(f"Unexpected Ollama embed response: {data}")
    return data["embeddings"]


def stream_inference(prompt):
    """Yield response text chunks from the local Ollama LLM."""
    with _session.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": 0.25,
                "num_predict": 1400,
                "num_ctx": 8192,
            },
        },
        stream=True,
        timeout=180,
    ) as r:
        r.raise_for_status()
        for raw_line in r.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            chunk = json.loads(raw_line)
            if "error" in chunk:
                raise ValueError(chunk["error"])
            token = chunk.get("response", "")
            if token:
                yield token
            if chunk.get("done"):
                break


def format_time(seconds):
    """Format seconds as M m SSs."""
    total = max(0, int(round(float(seconds))))
    return f"{total // 60}m {total % 60:02d}s"


def load_knowledge_base(path=EMBEDDINGS_PATH):
    """Load embeddings DataFrame and return (df, l2_normalized_matrix)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Knowledge base '{path}' not found. Run 'python read_chunks.py' first."
        )
    df = joblib.load(path)
    required_cols = {"number", "title", "start", "end", "text", "embedding"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"'{path}' is missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"'{path}' contains no chunks.")

    matrix = np.vstack(df["embedding"].values).astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return df.reset_index(drop=True), matrix / norms


def _tokenize_keywords(text):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if t not in STOPWORDS and len(t) > 1}


def _overlaps_existing(candidate, selected_rows, threshold=0.5):
    cand_num = str(candidate["number"])
    c_start, c_end = float(candidate["start"]), float(candidate["end"])
    c_dur = max(1e-6, c_end - c_start)
    for row in selected_rows:
        if str(row["number"]) != cand_num:
            continue
        inter = max(0.0, min(c_end, float(row["end"])) - max(c_start, float(row["start"])))
        if inter / c_dur > threshold:
            return True
    return False


def retrieve_chunks(query, df, norm_matrix, top_k=TOP_RESULTS, min_similarity=MIN_SIMILARITY):
    """Retrieve top non-redundant course chunks matching the query."""
    q_vec = np.asarray(create_embedding([query])[0], dtype=np.float32)
    q_norm = np.linalg.norm(q_vec)
    if q_norm == 0:
        return df.iloc[0:0].copy()

    raw_sims = norm_matrix @ (q_vec / q_norm)
    if float(np.max(raw_sims)) < min_similarity:
        return df.iloc[0:0].copy()

    keywords = _tokenize_keywords(query)
    if keywords:
        scores = raw_sims.copy()
        for idx in range(len(df)):
            if raw_sims[idx] < min_similarity * 0.85:
                continue
            title_tokens = set(re.findall(r"[a-z0-9]+", str(df.at[idx, "title"]).lower()))
            text_tokens = set(re.findall(r"[a-z0-9]+", str(df.at[idx, "text"]).lower()))
            title_ratio = len(keywords & title_tokens) / len(keywords)
            text_ratio = len(keywords & text_tokens) / len(keywords)
            scores[idx] += 0.04 * title_ratio + 0.02 * text_ratio
    else:
        scores = raw_sims

    ranked_indices = np.argsort(scores)[::-1]
    selected = []
    for idx in ranked_indices:
        if raw_sims[idx] < min_similarity:
            continue
        row = df.iloc[idx].copy()
        row["similarity"] = float(raw_sims[idx])
        if _overlaps_existing(row, selected):
            continue
        selected.append(row)
        if len(selected) >= top_k:
            break

    if not selected:
        return df.iloc[0:0].copy()
    return df.iloc[[int(r.name) for r in selected]].assign(
        similarity=[r["similarity"] for r in selected]
    )


def _merge_text_overlap(left, right):
    """Merge two sequential text chunks while stripping duplicated overlap words."""
    left_words = left.split()
    right_words = right.split()
    max_k = min(len(left_words), len(right_words), 60)
    for k in range(max_k, 2, -1):
        if left_words[-k:] == right_words[:k]:
            return " ".join(left_words + right_words[k:])
    return f"{left} {right}".strip()


def expand_matched_context(matched_df, df, neighbor_radius=1):
    """Expand matched chunks with immediate same-video neighbors and merge contiguous spans."""
    if matched_df.empty:
        return []

    grouped_indices = {}
    for idx in matched_df.index:
        vid_num = str(df.at[idx, "number"])
        title = str(df.at[idx, "title"])
        lo = max(0, int(idx) - neighbor_radius)
        hi = min(len(df) - 1, int(idx) + neighbor_radius)
        bucket = grouped_indices.setdefault((vid_num, title), set())
        for j in range(lo, hi + 1):
            if str(df.at[j, "number"]) == vid_num:
                bucket.add(j)

    passages = []
    # Preserve relevance order by iterating matched_df video order
    seen_videos = set()
    for idx in matched_df.index:
        key = (str(df.at[idx, "number"]), str(df.at[idx, "title"]))
        if key in seen_videos:
            continue
        seen_videos.add(key)

        indices = sorted(grouped_indices[key])
        # Split into contiguous runs so non-adjacent parts of a video stay separate
        runs = []
        for j in indices:
            if not runs or j != runs[-1][-1] + 1:
                runs.append([j])
            else:
                runs[-1].append(j)

        vid_num, title = key
        for run in runs:
            merged_text = str(df.at[run[0], "text"]).strip()
            for j in run[1:]:
                merged_text = _merge_text_overlap(merged_text, str(df.at[j, "text"]).strip())
            passages.append({
                "number": vid_num,
                "title": title,
                "start": float(df.at[run[0], "start"]),
                "end": float(df.at[run[-1], "end"]),
                "text": merged_text,
            })

    return passages


def build_prompt(query, matched_df, df):
    """Build a grounded RAG prompt requesting a detailed, structured Markdown answer."""
    passages = expand_matched_context(matched_df, df, neighbor_radius=1)
    excerpts = []
    for i, p in enumerate(passages, 1):
        start_str = format_time(p["start"])
        end_str = format_time(p["end"])
        excerpts.append(
            f"[Passage {i}] Video {p['number']}: \"{p['title']}\" "
            f"({start_str} to {end_str})\n"
            f"{p['text']}"
        )

    context_block = "\n\n".join(excerpts)
    return (
        "You are an expert, thorough teaching assistant for the Sigma Web Development Course "
        "(covering VS Code setup, HTML, and CSS in videos 1–18).\n\n"
        "Relevant course transcript passages:\n"
        f"{context_block}\n\n"
        "---------------------------------\n"
        f"Student Question: {query}\n\n"
        "Instructions:\n"
        "1. Give a **detailed, comprehensive, and easy-to-follow answer** using ONLY the "
        "information, examples, and concepts taught in the transcript passages above.\n"
        "2. Do NOT summarize briefly — explain each relevant concept, step, tag, property, "
        "or distinction thoroughly as taught in the video, using clean Markdown structure:\n"
        "   - Start with a clear overview answering the question directly.\n"
        "   - Include a `### Detailed Breakdown` section with well-organized subheadings or bullet "
        "points covering all relevant details, examples, and practical usage from the passages.\n"
        "   - When HTML tags, CSS properties, or syntax are discussed in the passages, show short, "
        "accurate inline code or fenced code examples (`html` / `css`) illustrating them.\n"
        "   - Include a `### Key Takeaways` section highlighting important tips, rules, or caveats "
        "mentioned by the instructor.\n"
        "   - End with a `### Where to Watch` section listing ONLY the relevant Video numbers, titles, "
        "and timestamp ranges that appear in the transcripts above, formatted as "
        "`- **Video <number> — <title>** (`<start> – <end>`)`.\n"
        "3. Stay strictly grounded in the provided transcripts: do NOT invent video numbers, "
        "timestamps, or facts not covered above. Write naturally as a teaching assistant — never "
        "say 'in the passage', 'in the excerpt', or refer to passage numbers.\n"
        "4. If the passages do not contain enough information to answer the question, or if the "
        "question is unrelated to web development in this course, clearly say so."
    )


def render_banner(df):
    """Display the application header panel."""
    video_count = df["number"].nunique()
    chunk_count = len(df)
    header_text = Text.assemble(
        ("🎓  Sigma Web Dev Course AI\n", "bold bright_cyan"),
        (f"{video_count} Videos  •  {chunk_count} Indexed Chunks  •  ", "white"),
        (f"{LLM_MODEL} + {EMBED_MODEL}\n", "dim cyan"),
        ("Commands: ", "dim"),
        ("videos", "bold yellow"),
        ("  •  ", "dim"),
        ("help", "bold yellow"),
        ("  •  ", "dim"),
        ("clear", "bold yellow"),
        ("  •  ", "dim"),
        ("exit", "bold yellow"),
        justify="center",
    )
    console.print()
    console.print(
        Panel(
            Align.center(header_text),
            border_style="bright_cyan",
            box=box.ROUNDED,
            padding=(1, 3),
        )
    )
    console.print()


def display_videos(df):
    """Render a clean table of all indexed course videos."""
    summary = (
        df.assign(_num=df["number"].astype(int))
        .groupby(["_num", "number", "title"], as_index=False)
        .agg(chunks=("text", "count"), duration=("end", "max"))
        .sort_values("_num")
    )

    table = Table(
        title="[bold cyan]📚 Indexed Course Videos[/bold cyan]",
        title_justify="left",
        show_header=True,
        header_style="bold white on dark_blue",
        border_style="cyan",
        box=box.ROUNDED,
        expand=True,
    )
    table.add_column("Ep.", justify="center", style="bold yellow", width=4, no_wrap=True)
    table.add_column("Video Title", style="white", ratio=1, overflow="ellipsis", no_wrap=True)
    table.add_column("Chunks", justify="right", style="cyan", width=7, no_wrap=True)
    table.add_column("Length", justify="right", style="green", width=9, no_wrap=True)

    for _, row in summary.iterrows():
        table.add_row(
            str(row["number"]),
            str(row["title"]),
            str(row["chunks"]),
            format_time(row["duration"]),
        )

    console.print(table)
    console.print()


def display_help():
    """Render command help and sample prompts."""
    help_md = (
        "### Available Commands\n"
        "- `videos` — List all 18 indexed course videos and durations\n"
        "- `clear` — Clear the terminal screen\n"
        "- `help` — Show this help message\n"
        "- `exit` / `quit` — Exit the assistant\n\n"
        "### Example Questions\n"
        "- *What is CSS and how do I add it to HTML?*\n"
        "- *Explain margin, padding, and border in the CSS box model*\n"
        "- *How do I create a form and input fields in HTML?*\n"
        "- *What are semantic tags in HTML and why use them?*"
    )
    console.print(
        Panel(
            Markdown(help_md),
            title="[bold yellow]Help[/bold yellow]",
            title_align="left",
            border_style="yellow",
            box=box.ROUNDED,
            padding=(1, 2),
        )
    )
    console.print()


def display_matches(matched_df):
    """Display retrieved video chunks in a clean, non-wrapping table with previews."""
    table = Table(
        title="[bold magenta]📹 Top Matching Course Segments[/bold magenta]",
        title_justify="left",
        show_header=True,
        header_style="bold white on dark_blue",
        border_style="bright_blue",
        box=box.ROUNDED,
        expand=True,
    )
    table.add_column("#", style="dim", width=3, justify="center", no_wrap=True)
    table.add_column("Ep.", justify="center", style="bold yellow", width=4, no_wrap=True)
    table.add_column("Video Title", style="bold cyan", ratio=1, overflow="ellipsis", no_wrap=True)
    table.add_column("Timestamp", justify="center", style="green", width=17, no_wrap=True)
    table.add_column("Match", justify="right", width=6, no_wrap=True)

    for i, (_, row) in enumerate(matched_df.iterrows(), 1):
        pct = int(round(row["similarity"] * 100))
        score_style = "bold green" if pct >= 70 else "bold yellow"
        time_range = f"{format_time(row['start'])} – {format_time(row['end'])}"
        table.add_row(
            str(i),
            str(row["number"]),
            str(row["title"]),
            time_range,
            f"[{score_style}]{pct}%[/{score_style}]",
        )

    console.print(table)

    # Compact 1-line snippet previews below the table so borders never wrap/clip
    preview_lines = []
    max_snippet = max(45, console.width - 14)
    for i, (_, row) in enumerate(matched_df.iterrows(), 1):
        snippet = " ".join(str(row["text"]).split())
        if len(snippet) > max_snippet:
            snippet = snippet[: max_snippet - 1].rstrip() + "…"
        preview_lines.append(f"[dim][{i}][/dim] [italic white]{snippet}[/italic white]")

    console.print(
        Panel(
            "\n".join(preview_lines),
            title="[dim]Matched Excerpts[/dim]",
            title_align="left",
            border_style="dim blue",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )
    console.print()


def _make_answer_panel(content, border_style="green", title="[bold green]🤖 Answer[/bold green]"):
    return Panel(
        Markdown(content),
        title=title,
        title_align="left",
        border_style=border_style,
        box=box.ROUNDED,
        padding=(1, 2),
    )


def handle_query(query, df, norm_matrix):
    """Retrieve matching chunks, generate a formatted answer, and save outputs."""
    t_start = time.perf_counter()

    try:
        with console.status("[bold yellow]Searching course knowledge base...[/bold yellow]", spinner="dots"):
            matched_df = retrieve_chunks(query, df, norm_matrix)
    except requests.exceptions.ConnectionError:
        console.print(
            Panel(
                f"Could not connect to Ollama at [bold]{OLLAMA_BASE_URL}[/bold].\n"
                "Make sure Ollama is running (`ollama serve`).",
                title="[bold red]Connection Error[/bold red]",
                title_align="left",
                border_style="red",
            )
        )
        console.print()
        return
    except requests.exceptions.RequestException as exc:
        console.print(f"[bold red]Embedding request failed:[/bold red] {exc}\n")
        return

    if matched_df.empty:
        msg = (
            "I couldn't find relevant content for that question in the **Sigma Web Development Course** "
            "(videos 1–18 cover VS Code setup, HTML, and CSS).\n\n"
            "Try asking about HTML tags, forms, semantic HTML, CSS selectors, or the CSS box model — "
            "or type `videos` to see all covered topics."
        )
        with open("response.txt", "w", encoding="utf-8") as f:
            f.write(msg)
        console.print(
            _make_answer_panel(
                msg,
                border_style="yellow",
                title="[bold yellow]🤖 No Course Match Found[/bold yellow]",
            )
        )
        console.print()
        return

    display_matches(matched_df)

    prompt = build_prompt(query, matched_df, df)
    with open("prompt.txt", "w", encoding="utf-8") as f:
        f.write(prompt)

    response_parts = []
    try:
        if console.is_terminal:
            with Live(
                _make_answer_panel("_Generating response..._"),
                console=console,
                refresh_per_second=12,
                transient=False,
            ) as live:
                for token in stream_inference(prompt):
                    response_parts.append(token)
                    live.update(_make_answer_panel("".join(response_parts).strip() or "_Generating response..._"))
        else:
            with console.status("[bold yellow]Generating answer...[/bold yellow]", spinner="dots"):
                for token in stream_inference(prompt):
                    response_parts.append(token)
    except requests.exceptions.ConnectionError:
        console.print(f"[bold red]Error:[/bold red] Lost connection to Ollama at {OLLAMA_BASE_URL}.\n")
        return
    except requests.exceptions.RequestException as exc:
        console.print(f"[bold red]Generation request failed:[/bold red] {exc}\n")
        return

    response = "".join(response_parts).strip()
    if not console.is_terminal:
        console.print(_make_answer_panel(response))

    with open("response.txt", "w", encoding="utf-8") as f:
        f.write(response)

    elapsed = time.perf_counter() - t_start
    console.print(
        f"[dim]⏱ Answered in {elapsed:.1f}s  •  Saved to [underline]response.txt[/underline][/dim]"
    )
    console.print()


def main():
    try:
        df, norm_matrix = load_knowledge_base()
    except Exception as exc:
        console.print(f"[bold red]Failed to load knowledge base:[/bold red] {exc}")
        sys.exit(1)

    render_banner(df)

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:]).strip()
        if query:
            handle_query(query, df, norm_matrix)
        return

    while True:
        console.print(Rule(style="dim cyan"))
        try:
            incoming_query = console.input(
                "\n[bold bright_yellow]❓ Ask a question[/bold bright_yellow] [dim](or type 'help' / 'exit')[/dim]: "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]👋 Goodbye![/dim]\n")
            break

        console.print()
        if not incoming_query:
            console.print("[yellow]Please enter a question or command.[/yellow]\n")
            continue

        cmd = incoming_query.lower()
        if cmd in {"exit", "quit", "q"}:
            console.print("[dim]👋 Goodbye![/dim]\n")
            break
        if cmd in {"help", "?"}:
            display_help()
            continue
        if cmd in {"videos", "list"}:
            display_videos(df)
            continue
        if cmd in {"clear", "cls"}:
            console.clear()
            render_banner(df)
            continue

        handle_query(incoming_query, df, norm_matrix)


if __name__ == "__main__":
    main()
