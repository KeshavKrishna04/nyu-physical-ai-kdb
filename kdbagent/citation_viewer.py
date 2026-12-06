"""Resolve the course's row identifiers to a local browser and PDF navigation copies."""

from __future__ import annotations

import hashlib
import html
import io
import json
import re
import webbrowser
from contextlib import ExitStack, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from threading import Lock, Thread
from urllib.parse import parse_qs, urlencode, urlsplit

from kdb_tools import media
from kdb_tools.tools import KdbTools
from pypdf import PdfReader, PdfWriter
from pypdf.annotations import Link
from pypdf.generic import NameObject, TextStringObject

from . import lake
from .training_curation import retracted_training_row

BASE_URL = "http://127.0.0.1:8765"
STYLE = ("body{font:17px/1.6 system-ui;max-width:1000px;margin:36px auto;padding:0 24px;color:#172033}"
         "section{border-top:1px solid #cbd5e1;margin-top:24px}code,pre{overflow-wrap:anywhere;white-space:pre-wrap}"
         "code{font-size:13px}blockquote{border-left:4px solid #eab308;padding:10px 18px;background:#fefce8}"
         "a{color:#1d4ed8}dl{display:grid;grid-template-columns:130px 1fr;gap:8px}dd{margin:0}")


def row_url(iri: str, index: int | None = None, base: str = BASE_URL) -> str:
    fragment = f"#evidence-{index}" if index is not None else ""
    return base + "/row?" + urlencode({"iri": iri}) + fragment


def reader_pdf(source: Path, directory: Path, iri_base: str, base: str = BASE_URL) -> Path:
    """Keep registered bytes as the source and create a separate copy with local navigation links."""
    raw = source.read_bytes()
    key = hashlib.sha256(raw + f"local-navigation-v1|{iri_base}|{base}".encode()).hexdigest()
    target = directory / f"{key}.pdf"
    if target.is_file():
        return target
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(raw)))
    for page_number, page in enumerate(writer.pages):
        links = []
        for handle in page.get("/Annots", []):
            annotation = handle.get_object()
            if annotation.get("/Subtype") != "/Highlight":
                continue
            comment = str(annotation.get("/Contents", ""))
            iri, separator, index = comment.rpartition("#evidence/")
            if not separator or not iri.startswith(iri_base) or not index.isdigit():
                continue
            url = row_url(iri, int(index), base)
            annotation[NameObject("/Contents")] = TextStringObject("Open the database evidence in the local viewer\n" + url)
            quads = annotation.get("/QuadPoints", [])
            if quads and len(quads) % 8 == 0:
                for start in range(0, len(quads), 8):
                    quad = [float(value) for value in quads[start:start + 8]]
                    links.append((url, (min(quad[0::2]), min(quad[1::2]), max(quad[0::2]), max(quad[1::2]))))
            else:
                links.append((url, tuple(float(value) for value in annotation["/Rect"])))
        for url, rectangle in links:
            writer.add_annotation(page_number, Link(rect=rectangle, url=url, border=[0, 0, 0]))

    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, suffix=".pdf", delete=False) as output:
        staged = Path(output.name)
        writer.write(output)
    try:
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)
    return target


def page(title: str, body: str) -> bytes:
    text = ("<!doctype html><html lang='en'><meta charset='utf-8'><title>" + html.escape(title)
            + "</title><style>" + STYLE + "</style><main><h1>" + html.escape(title) + "</h1>" + body + "</main></html>")
    return text.encode("utf-8")


def get_row(ctx, iri: str) -> dict:
    if not iri.startswith(ctx.iri_base):
        raise ValueError("Choose a row from this team's lake.")
    tools = KdbTools(ctx.root, ctx=ctx)
    row = tools.get_object(iri)
    if row is None:
        raise KeyError("The requested database row does not exist.")
    tables = {item["iri"]: item["table"] for item in tools.list_classes()}
    return {**row, "table": tables.get(row["type"], "objects")}


def browser_citation(ctx, row: dict, index: int, base: str) -> dict:
    from .model_qa import citation

    ref = citation(ctx, row, index, ctx.root.parent / "reports" / "citation-media", viewer_base=base)
    filename = PurePosixPath(urlsplit(ref["highlight_url"]).path).name
    return {**ref, "highlight_url": f"{base}/media/{filename}#page={ref['page']}"}


def evidence_html(ref: dict) -> str:
    e = html.escape
    origin = ref.get("origin", "")
    publisher = (f" <a href='{e(origin, quote=True)}'>Open paper on arXiv or publisher site</a>"
                 if urlsplit(origin).scheme in {"http", "https"} else "")
    return (f"<p>{e(ref['paper'])}, PDF page {ref['page']}. Bounding box {e(str(ref['bbox']))}</p>"
            f"<blockquote>{e(ref['quote'])}</blockquote><p>"
            f"<a href='{e(ref['highlight_url'], quote=True)}'>Open highlighted PDF page</a> · "
            f"<a href='{e(ref['row_url'], quote=True)}'>Open database evidence</a>{publisher}</p>")


def display_row(ctx, iri: str) -> dict:
    try:
        return get_row(ctx, iri)
    except KeyError:
        row = retracted_training_row(ctx, iri)
        if row is None:
            raise
        return row


def render_row(ctx, iri: str, base: str) -> bytes:
    row = display_row(ctx, iri)
    title = row.get("title") or row.get("model") or row["table"]
    body = f"<p>Table <strong>{html.escape(row['table'])}</strong>. Lake snapshot {ctx.lake.snapshot()}.</p>"
    if retraction := row.get("_retraction"):
        body += ("<p><strong>RETRACTED relationship. This audit record is excluded from current database answers.</strong></p>"
                 f"<p>{html.escape(retraction['reason'])}</p><p>Logged action <code>{html.escape(retraction['action_id'])}</code></p>")
    body += f"<p>Row identifier <code>{html.escape(iri)}</code></p>"
    values = {key: value for key, value in row.items() if key not in {"evidence", "table", "_retraction"}}
    body += "<details><summary>Stored row fields</summary><pre>" + html.escape(json.dumps(values, indent=2, ensure_ascii=False, default=str)) + "</pre></details>"
    # Opening a row needs its stored evidence. Check the annotated PDF when its link is followed.
    originals = {}
    for index, evidence in enumerate(row.get("evidence") or []):
        sha = evidence["sha256"]
        if sha not in originals:
            originals[sha] = media.lookup(ctx.lake, sha)
        original = originals[sha]
        if original is None:
            raise ValueError("The cited original is not registered.")
        ref = {**evidence, "paper": original["name"], "origin": original["origin"],
               "quote": evidence.get("quote", str(evidence.get("value", ""))),
               "row_url": row_url(iri, index, base),
               "highlight_url": base + "/highlight?" + urlencode({"iri": iri, "evidence": index})}
        body += f"<section id='evidence-{index}'><h2>Evidence {index}</h2>" + evidence_html(ref) + "</section>"
    return page(str(title), body)


def render_answer(ctx, base: str) -> bytes:
    folder = ctx.root.parent / "reports" / "answers"
    reports = sorted(folder.glob("answer-*.json"), key=lambda path: path.name)
    if not reports:
        return page("Local citation viewer", "<p>Run a question with kdb ask to create a cited answer.</p>")
    record = json.loads(reports[-1].read_text(encoding="utf-8"))
    body = f"<p>Answer recorded at lake snapshot {record['lake_snapshot']}.</p>"
    if not record["answerable"]:
        body += f"<p>Insufficient stored evidence. {html.escape(record['note'])}</p>"
    for number, claim in enumerate(record["claims"], 1):
        body += f"<section><h2>{number}. {html.escape(claim['text'])}</h2>"
        for old in claim["citations"]:
            row = get_row(ctx, old["row_iri"])
            ref = browser_citation(ctx, row, old["evidence_index"], base)
            if any(ref[key] != old[key] for key in ("sha256", "page", "bbox", "quote")):
                raise ValueError("The stored evidence has changed since this answer. Inspect the row and rerun the question.")
            body += evidence_html(ref)
        body += "</section>"
    return page(record["question"], body)


def handler(toml: Path, root: Path):
    catalog_gate = Lock()

    class CitationHandler(BaseHTTPRequestHandler):
        timeout = 30  # Close unused browser connections after a period of inactivity.

        def do_GET(self):
            route = urlsplit(self.path)
            status, content_type = 200, "text/html; charset=utf-8"
            redirect = None
            try:
                if route.path == "/health":
                    data, content_type = b"kdb citation viewer\n", "text/plain; charset=utf-8"
                elif route.path.startswith("/media/"):
                    filename = route.path.removeprefix("/media/")
                    if not re.fullmatch(r"[0-9a-f]{64}\.pdf", filename):
                        raise KeyError("Unknown PDF path.")
                    source = root.parent / "reports" / "citation-viewer" / filename
                    if not source.resolve().is_relative_to((root.parent / "reports" / "citation-viewer").resolve()):
                        raise KeyError("Unknown PDF path.")
                    data, content_type = source.read_bytes(), "application/pdf"
                elif route.path in {"/", "/answer", "/row", "/highlight"}:
                    with ExitStack() as cleanup:
                        if not catalog_gate.acquire(timeout=2):
                            raise lake.CatalogBusy("Another viewer request is using the local catalog.")
                        cleanup.callback(catalog_gate.release)
                        ctx = lake.open_context(toml, root)
                        cleanup.callback(ctx.lake.close)
                        base = f"http://127.0.0.1:{self.server.server_address[1]}"
                        query = parse_qs(route.query)
                        iri = query.get("iri", [""])[0]
                        if route.path == "/highlight":
                            index = query.get("evidence", [""])[0]
                            row = display_row(ctx, iri)
                            if not re.fullmatch(r"[0-9]{1,9}", index) or int(index) >= len(row.get("evidence") or []):
                                raise KeyError("Unknown evidence index.")
                            redirect = browser_citation(ctx, row, int(index), base)["highlight_url"]
                            status, data = 303, b""
                        elif route.path == "/row":
                            data = render_row(ctx, iri, base)
                        else:
                            data = render_answer(ctx, base)
                else:
                    raise KeyError("Unknown viewer page.")
            except lake.CatalogBusy as problem:
                status, data = 503, page("Local database is busy",
                    f"<p>{html.escape(str(problem))} Refresh this page in a few seconds.</p>")
            except (KeyError, FileNotFoundError):
                status, data = 404, page("Citation unavailable", "<p>The requested row or file could not be found.</p>")
            except Exception as problem:
                status, data = 400, page("Citation could not be opened", "<p>" + html.escape(str(problem)) + "</p>")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if redirect is not None:
                self.send_header("Location", redirect)
            if status == 503:
                self.send_header("Retry-After", "3")
            with suppress(ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                self.end_headers()
                self.wfile.write(data)

        def log_message(self, format, *args):
            pass

    return CitationHandler


def create_server(toml: Path, root: Path, *, port: int = 8765) -> ThreadingHTTPServer:
    toml, root = toml.resolve(), root.resolve()
    lake.lake_config(toml)
    return ThreadingHTTPServer(("127.0.0.1", port), handler(toml, root))


def serve(toml: Path, root: Path, *, show: bool = False) -> None:
    with create_server(toml, root) as server:
        print("Local citation viewer:", BASE_URL + "/answer", flush=True)
        print("Leave this terminal running while opening database links. Press Ctrl+C to stop.", flush=True)
        if show:
            Thread(target=webbrowser.open, args=(BASE_URL + "/answer",), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Citation viewer stopped.")
