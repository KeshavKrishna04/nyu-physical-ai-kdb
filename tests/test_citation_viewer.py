"""Exercise local row navigation and PDF links using registered, grounded evidence."""

import hashlib
import http.client
import io
import json
import re
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event, Thread
from urllib.parse import urlencode, urlsplit

from pypdf import PdfReader

from kdb_tools.tools import KdbTools
from kdbagent import citation_viewer, ingest, lake
from kdbagent.citation_viewer import create_server, row_url
from kdbagent.model_qa import citation
from kdbagent.model_writer import write_rows
from test_starter import QUOTE, ctx, initialized, paper, project


def viewer_get(server, path, timeout=60):
    with closing(http.client.HTTPConnection(*server.server_address, timeout=timeout)) as client:
        client.request("GET", path)
        response = client.getresponse()
        return response.status, response.headers, response.read()


def test_reader_copy_has_local_links_and_retains_grounding(ctx, paper, tmp_path):
    raw = paper.read_bytes()
    written = write_rows(ctx, ingest.Paper(paper, hashlib.sha256(raw).hexdigest()), [
        ingest.Fact(entity="OpenVLA", kind="model", sentence=QUOTE, quote=QUOTE, page=1),
    ])
    row = KdbTools(ctx.root, ctx=ctx).get_object(ctx.iri_base + "models/openvla")
    row["table"] = "models"
    snapshot = ctx.lake.snapshot()
    ref = citation(ctx, row, 0, tmp_path / "cache")
    assert ref["row_url"] == row_url(row["iri"], 0)
    reader_path = next((ctx.root.parent / "reports" / "citation-viewer").glob("*.pdf"))
    reader = PdfReader(reader_path)
    annotations = [handle.get_object() for handle in reader.pages[0]["/Annots"]]
    notes = [str(item.get("/Contents", "")) for item in annotations if item["/Subtype"] == "/Highlight"]
    links = [str(item["/A"]["/URI"]) for item in annotations if item["/Subtype"] == "/Link"]
    assert links and ref["row_url"] in links
    assert all("https://data.aegean.ai" not in note for note in notes)
    assert paper.read_bytes() == raw and ctx.lake.snapshot() == snapshot
    assert not ingest.check(ctx, written).errors


def test_http_viewer_resolves_existing_answer_pdf_and_row_without_a_model(ctx, paper):
    write_rows(ctx, ingest.Paper(paper, hashlib.sha256(paper.read_bytes()).hexdigest()), [
        ingest.Fact(entity="OpenVLA", kind="model", sentence=QUOTE, quote=QUOTE, page=1),
    ])
    row = KdbTools(ctx.root, ctx=ctx).get_object(ctx.iri_base + "models/openvla")
    row["table"] = "models"
    ref = citation(ctx, row, 0, ctx.root.parent / "reports" / "citation-media")
    ref.pop("row_url")  # A report written before the navigation update.
    reports = ctx.root.parent / "reports" / "answers"
    reports.mkdir(parents=True)
    (reports / "answer-20261117T000000.json").write_text(json.dumps({
        "question": "What did the paper report?", "answerable": True, "lake_snapshot": ctx.lake.snapshot(),
        "claims": [{"text": QUOTE, "citations": [ref]}], "note": "",
    }), encoding="utf-8")
    snapshot = ctx.lake.snapshot()
    root, config = ctx.root, ctx.root.parent / "kdb.toml"
    ctx.lake.close()
    server = create_server(config, root, port=0)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def get(path):
        status, headers, data = viewer_get(server, path)
        return status, headers["Content-Type"], data

    try:
        with socket.create_connection(server.server_address):
            # A browser can leave one connection idle while fetching a row on another.
            assert viewer_get(server, "/health", timeout=4)[2] == b"kdb citation viewer\n"
            route = "/row?" + urlencode({"iri": row["iri"]})
            status, _, body = viewer_get(server, route)
            assert status == 200 and QUOTE.encode() in body
        status, kind, content = get("/answer")
        assert status == 200 and "text/html" in kind and QUOTE.encode() in content
        match = re.search(rb"href='([^']+/media/[0-9a-f]+\.pdf)#page=1'", content)
        assert match
        pdf_route = urlsplit(match[1].decode()).path
        status, kind, pdf_data = get(pdf_route)
        assert status == 200 and kind == "application/pdf" and pdf_data.startswith(b"%PDF")
        displayed = PdfReader(io.BytesIO(pdf_data))
        link = next(item.get_object()["/A"]["/URI"] for item in displayed.pages[0]["/Annots"]
                    if item.get_object()["/Subtype"] == "/Link")
        route = urlsplit(link)
        status, _, content = get(route.path + "?" + route.query)
        assert status == 200 and b"Evidence 0" in content and row["iri"].encode() in content
        assert get("/media/../kdb.toml")[0] == 404
        assert get("/row?" + urlencode({"iri": ctx.iri_base + "models/absent"}))[0] == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        ctx.lake = lake.open_context(config, root).lake
    assert ctx.lake.snapshot() == snapshot


def test_slow_answer_keeps_health_responsive_and_catalog_busy_is_retryable(initialized, monkeypatch):
    reading, release = Event(), Event()
    original = citation_viewer.render_answer

    def hold_answer(ctx, base):
        reading.set()
        assert release.wait(20)
        return original(ctx, base)

    monkeypatch.setattr(citation_viewer, "render_answer", hold_answer)
    with create_server(initialized / "kdb.toml", initialized / "kdb", port=0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                answer = pool.submit(viewer_get, server, "/answer")
                try:
                    assert reading.wait(10)
                    status, _, body = viewer_get(server, "/health", timeout=3)
                    assert status == 200 and body == b"kdb citation viewer\n"
                    status, headers, body = viewer_get(server, "/row", timeout=6)
                    assert status == 503 and headers["Retry-After"] == "3"
                    assert b"Another viewer request" in body
                finally:
                    release.set()
                assert answer.result(timeout=10)[0] == 200
            assert viewer_get(server, "/answer")[0] == 200
        finally:
            server.shutdown()
            thread.join(timeout=5)
