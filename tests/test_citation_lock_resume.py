"""Exercise the live citation server while a separate records command is extracting."""

import http.client
import json
import multiprocessing
import re
from html import unescape
from http.server import HTTPServer
from threading import Thread
from urllib.parse import urlencode, urlsplit

import duckdb
import pytest
from kdb_tools import media
from kdb_tools.agent import Chunk, evidence, problems_with
from pydantic import ValidationError
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from kdbagent import citation_viewer, cli, ingest, lake, model_writer, paper_ingest
from kdbagent.record_extraction import DatasetBatch, mapping_errors, term_catalog
from test_ingest_recovery import CFG
from test_paper_ingest import ctx, project
from test_record_extraction import TRAIN_QUOTE, data_payload


def _serve(config, root, pipe):
    with HTTPServer(("127.0.0.1", 0), citation_viewer.handler(config, root)) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            pipe.send(server.server_port)
            pipe.recv()
        finally:
            server.shutdown()
            thread.join()


def get(port, path):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def encoded_record():
    data = data_payload()
    link = data["training_links"][0]
    link["role"]["scope"] = link.pop("scope")
    data["training_links"] = json.dumps([link])
    return data


def test_browser_and_cli_share_catalog_between_model_calls_and_resume(ctx, monkeypatch, capsys):
    root = ctx.root
    config = root.parent / "kdb.toml"
    pdf = root / "papers" / "2406.09246.pdf"
    fact = ingest.Fact(entity="DemoVLA", kind="model", quote=TRAIN_QUOTE, sentence=TRAIN_QUOTE, page=1)
    model_writer.write_rows(ctx, ingest.Paper(pdf, media.sha256_of(pdf.read_bytes())), [fact])
    query = urlencode({"iri": ctx.iri_base + "models/demovla"})
    mp = multiprocessing.get_context("spawn")
    parent, child = mp.Pipe()
    server = mp.Process(target=_serve, args=(config, root, child))
    server.start()
    child.close()
    try:
        assert parent.poll(60), "The separate citation viewer failed to start."
        port = parent.recv()
        # A real owning process blocks even a reader. Only this failure is retryable.
        status, headers, content = get(port, "/row?" + query)
        assert status == 503 and headers["Retry-After"] == "3" and b"Local database is busy" in content
        ctx.lake.close()
        calls = []

        def respond(messages, info):
            tool = info.output_tools[0]
            if "facts" in tool.parameters_json_schema["properties"]:
                status, _, html = get(port, "/row?" + query)
                assert status == 200 and TRAIN_QUOTE.encode() in html and b"id='evidence-0'" in html
                url = unescape(re.search(rb"href='([^']+/highlight\?[^']+)'", html)[1].decode())
                route = urlsplit(url)
                status, headers, _ = get(port, route.path + "?" + route.query)
                assert status == 303 and headers["Location"].endswith("#page=1")
                status, _, body = get(port, urlsplit(headers["Location"]).path)
                assert status == 200 and body.startswith(b"%PDF")
                assert get(port, "/highlight?" + query + "&evidence=99")[0] == 404
                data = {"facts": [fact.model_dump()]}
            else:
                data = encoded_record()
            calls.append(tool.name)
            return ModelResponse([ToolCallPart(tool.name, data)])

        monkeypatch.setattr(cli.config, "load", lambda _: CFG)
        monkeypatch.setattr(cli.config, "model_from", lambda _: FunctionModel(respond))
        args = ["--config", str(config), "ingest", str(pdf), "--records", "--pages", "1", "--max-requests", "1"]
        assert cli.main(args) == 1 and "request budget" in capsys.readouterr().err
        folder = root.parent / "reports" / "paper-ingestion"
        assert len(calls) == 1 and not list(folder.rglob("receipt-*.json"))
        assert cli.main(args) == 0
        assert "models: cached" in capsys.readouterr().out and len(calls) == 2
        receipt, = folder.rglob("receipt-*.json")
        stored = json.loads(receipt.read_text(encoding="utf-8"))
        assert stored["requests_this_run"] == 1 and stored["checks"]["errors"] == []
        assert any(row.startswith("trained_on/") for row in stored["rows"])
        assert get(port, "/row?" + query)[0] == 200
    finally:
        try:
            if server.is_alive():
                parent.send("stop")
        finally:
            parent.close()
            server.join(10)
            if server.is_alive():
                server.terminate()
                server.join()


@pytest.mark.parametrize("message,is_busy", [
    ("The process cannot access the file because it is being used by another process.", True),
    ("Could not set lock on file: Resource temporarily unavailable", True),
    ("Could not set lock on file: Permission denied", False),
    ("Invalid database file", False),
])
def test_only_catalog_lock_errors_are_retryable(tmp_path, monkeypatch, message, is_busy):
    catalog = tmp_path / "catalog.ducklake"
    catalog.touch()
    cfg = lake.L.LakeConfig(catalog=catalog, data_path=str(tmp_path / "data"), team="test",
                            iri_base="https://data.example/test/")
    monkeypatch.setattr(lake, "lake_config", lambda _: cfg)

    def fail(cfg):
        raise duckdb.IOException(f'{message}: "{catalog}"')

    monkeypatch.setattr(lake.L.Lake, "open", fail)
    with pytest.raises(lake.CatalogBusy if is_busy else duckdb.IOException):
        with lake.catalog_session(tmp_path / "kdb.toml", tmp_path / "kdb", model="test", wait_seconds=0):
            pytest.fail("Should fail while opening the catalog")


def test_ambiguous_or_malformed_links_are_rejected():
    data = data_payload()
    link = data["training_links"][0]
    link["role"]["scope"] = "A different stage"
    with pytest.raises(ValidationError, match="Extra inputs"):
        DatasetBatch.model_validate(data)
    for malformed in ('{}', '[{}', '[{"model":"A","model":"B"}]', '["A"]'):
        with pytest.raises(ValidationError):
            DatasetBatch.model_validate({"training_links": malformed})


def test_recovered_training_links_still_require_real_quotes_and_allowed_terms(project):
    data = encoded_record()
    links = json.loads(data["training_links"])
    links[0]["role"]["term_iri"] = "https://example.invalid/invented"
    links[0]["evidence"][0]["quote"] = "This sentence was never printed in the paper."
    batch = DatasetBatch.model_validate({**data, "training_links": json.dumps(links)})
    root = project / "kdb"
    assert mapping_errors(batch, term_catalog(root))
    assert problems_with(Chunk(root / "papers" / "2406.09246.pdf", [1]), list(evidence(batch)))


def test_existing_accepted_cache_cannot_be_overwritten(tmp_path):
    cache = tmp_path / "batch.json"
    paper_ingest.write_json(cache, {"first": True})
    with pytest.raises(FileExistsError):
        paper_ingest.write_json(cache, {"later": True})
    assert json.loads(cache.read_text(encoding="utf-8")) == {"first": True}
