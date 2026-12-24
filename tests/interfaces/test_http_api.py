"""HTTP interface against LocalEngine: generated command routes, jobs, events, files and error shapes."""

import json
import time

import pytest
import test_http_commands as shared
from test_http_commands import PNG_1X1

# fixtures shared with the other interface test modules
app = shared.app
client = shared.client
engine = shared.engine
http_commands = shared.http_commands

# --------------------------------------------------------------------------- short commands


def test_short_command_returns_output(client):
    r = client.post("/api/commands/testhttp.echo", json={"length": "2 mm", "label": "x"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["length_m"] == pytest.approx(0.002, rel=1e-12) and body["label"] == "x"


def test_vector_quantity_converted(client):
    r = client.post("/api/commands/testhttp.echo", json={"length": 1.5, "force": ["1 kN", 0, "-2 N"]})
    assert r.status_code == 200, r.text
    assert r.json()["force_n"] == pytest.approx([1000.0, 0.0, -2.0], rel=1e-12)


def test_command_without_input_needs_no_body(client):
    assert client.post("/api/commands/testhttp.status").json() == {"ok": True, "note": "fine"}
    assert client.post("/api/commands/testhttp.status", json={}).status_code == 200


def test_unit_error_is_422_with_field_and_unit_hint(client):
    r = client.post("/api/commands/testhttp.echo", json={"length": "2 bananas"})
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "unit_error"
    assert err["details"]["errors"][0]["field"] == "length"
    assert err["details"]["errors"][0]["loc"] == ["body", "length"]
    assert "bananas" in err["message"]
    assert "in m (SI)" in err["hint"] and "'2 mm'" in err["hint"]


def test_wrong_dimension_is_unit_error(client):
    r = client.post("/api/commands/testhttp.echo", json={"length": "2 N"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "unit_error"


def test_unit_error_inside_a_vector_names_the_item(client):
    r = client.post("/api/commands/testhttp.echo", json={"length": 1, "force": [0, "3 parsecs", 0]})
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "unit_error" and err["details"]["errors"][0]["field"] == "force[1]"
    assert "in N (SI)" in err["hint"]


def test_missing_field_is_invalid_input(client):
    r = client.post("/api/commands/testhttp.echo", json={"label": "no length"})
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "invalid_input" and err["details"]["errors"][0]["field"] == "length"


def test_malformed_json_is_invalid_input(client):
    r = client.post("/api/commands/testhttp.echo", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_input"


def test_fea_error_keeps_code_status_and_hint(client):
    r = client.post("/api/commands/testhttp.fail")
    assert r.status_code == 422
    assert r.json() == {"error": {"code": "invalid_input", "message": "the widget is too small", "hint": "make it at least 2 mm"}}


def test_unexpected_error_is_short_500_without_trace(client, caplog):
    with caplog.at_level("ERROR"):
        r = client.post("/api/commands/testhttp.crash")
    assert r.status_code == 500
    err = r.json()["error"]
    assert err["code"] == "internal_error" and "incident" in err["message"]
    assert "secret" not in r.text and "Traceback" not in r.text and "RuntimeError" not in r.text
    assert any("secret internal detail" in str(rec.exc_info[1]) for rec in caplog.records if rec.exc_info)


def test_unknown_command_is_404(client):
    r = client.post("/api/commands/no.such.command", json={})
    assert r.status_code == 404
    err = r.json()["error"]
    assert err["code"] == "not_found" and "no.such.command" in err["message"]


def test_unknown_route_is_404_in_error_shape(client):
    r = client.get("/api/nothing-here")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


# --------------------------------------------------------------------------- long commands and jobs


def test_long_command_is_queued_then_completes(client):
    r = client.post("/api/commands/testhttp.sleep", json={"seconds": 0.3, "steps": 3})
    assert r.status_code == 202, r.text
    job = r.json()
    assert r.headers["location"] == f"/api/jobs/{job['id']}"
    assert job["command"] == "testhttp.sleep" and job["state"] in ("queued", "running")
    done = client.get(f"/api/jobs/{job['id']}", params={"wait": 10}).json()
    assert done["state"] == "succeeded"
    assert done["result"] == {"slept": 0.3, "steps_done": 3}


def test_wait_returns_finished_job_with_200(client):
    r = client.post("/api/commands/testhttp.sleep", params={"wait": 10}, json={"seconds": 0.1, "steps": 2})
    assert r.status_code == 200
    assert r.json()["state"] == "succeeded" and r.json()["result"]["steps_done"] == 2


def test_wait_that_runs_out_returns_202(client):
    t0 = time.monotonic()
    r = client.post("/api/commands/testhttp.sleep", params={"wait": 0.3}, json={"seconds": 3, "steps": 30})
    elapsed = time.monotonic() - t0
    assert r.status_code == 202 and r.json()["state"] in ("queued", "running")
    assert 0.25 < elapsed < 2.0
    client.post(f"/api/jobs/{r.json()['id']}/cancel")


def test_idempotency_key_returns_same_job(client):
    headers = {"Idempotency-Key": "same-key-123"}
    a = client.post("/api/commands/testhttp.sleep", json={"seconds": 0.05}, headers=headers).json()
    b = client.post("/api/commands/testhttp.sleep", json={"seconds": 0.05}, headers=headers).json()
    c = client.post("/api/commands/testhttp.sleep", json={"seconds": 0.05}).json()
    assert a["id"] == b["id"] != c["id"]
    assert a["idempotency_key"] == "same-key-123"


def test_status_code_does_not_depend_on_how_fast_the_job_is(client):
    """Without ?wait the answer is 202 even for a job that is already done; with it, 200 once finished."""
    url, body, headers = "/api/commands/testhttp.sleep", {"seconds": 0, "steps": 1}, {"Idempotency-Key": "fast"}
    first = client.post(url, params={"wait": 10}, json=body, headers=headers)
    assert first.status_code == 200 and first.json()["state"] == "succeeded"
    replay = client.post(url, json=body, headers=headers)
    assert replay.status_code == 202 and replay.json()["id"] == first.json()["id"]
    assert replay.json()["state"] == "succeeded" and replay.headers["location"] == first.headers["location"]


def test_cancel_stops_a_running_job(client):
    job = client.post("/api/commands/testhttp.sleep", json={"seconds": 20, "steps": 100}).json()
    time.sleep(0.3)
    r = client.post(f"/api/jobs/{job['id']}/cancel")
    assert r.status_code == 200 and r.json()["id"] == job["id"]
    final = client.get(f"/api/jobs/{job['id']}", params={"wait": 10}).json()
    assert final["state"] == "cancelled"


def test_job_list_and_events(client):
    job = client.post("/api/commands/testhttp.sleep", params={"wait": 10}, json={"seconds": 0.1, "steps": 4}).json()
    listed = client.get("/api/jobs", params={"limit": 500}).json()
    assert job["id"] in [j["id"] for j in listed]
    assert all(j["state"] == "succeeded" for j in client.get("/api/jobs", params={"state": "succeeded"}).json())
    events = client.get(f"/api/jobs/{job['id']}/events").json()
    kinds = [e["kind"] for e in events]
    assert kinds.count("progress") == 4 and kinds[-1] == "state" and events[-1]["message"] == "succeeded"
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    later = client.get(f"/api/jobs/{job['id']}/events", params={"after": 3}).json()
    assert [e["seq"] for e in later] == list(range(4, len(events) + 1))
    with_events = client.get(f"/api/jobs/{job['id']}", params={"events": "true"}).json()
    assert len(with_events["events"]) == len(events)
    assert client.get(f"/api/jobs/{job['id']}").json()["events"] == []


def test_job_without_output_model(client):
    r = client.post("/api/commands/testhttp.nooutput", params={"wait": 10}, json={"seconds": 0.05, "steps": 1})
    assert r.status_code == 200 and r.json()["result"] == {"slept": 0.05, "steps_done": 1}


def test_unknown_job_is_404(client):
    for r in (client.get("/api/jobs/job_nope"), client.post("/api/jobs/job_nope/cancel"),
              client.get("/api/jobs/job_nope/events"), client.get("/api/jobs/job_nope/stream")):
        assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


def test_bad_job_query_is_422(client):
    assert client.get("/api/jobs", params={"state": "dancing"}).status_code == 422
    assert client.get("/api/jobs", params={"limit": 0}).status_code == 422
    r = client.post("/api/commands/testhttp.sleep", params={"wait": -1}, json={})
    assert r.status_code == 422 and r.json()["error"]["details"]["errors"][0]["loc"] == ["query", "wait"]


def _read_sse(response) -> list[tuple[str, dict]]:
    events, kind, data = [], None, None
    for line in response.iter_lines():
        if line.startswith("event:"):
            kind = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data = json.loads(line.split(":", 1)[1])
        elif line == "" and kind is not None:
            events.append((kind, data))
            kind, data = None, None
    return events


def test_event_stream_ends_when_job_ends(client):
    job = client.post("/api/commands/testhttp.sleep", json={"seconds": 0.6, "steps": 6}).json()
    t0 = time.monotonic()
    with client.stream("GET", f"/api/jobs/{job['id']}/stream") as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        events = _read_sse(r)
    assert time.monotonic() - t0 < 10
    kinds = [k for k, _ in events]
    assert kinds.count("progress") == 6
    assert kinds[-1] == "end" and events[-1][1]["state"] == "succeeded"
    seqs = [d["seq"] for k, d in events if k != "end"]
    assert seqs == sorted(seqs) and len(seqs) == len(set(seqs))


def test_event_stream_resumes_after_seq_and_ends_for_finished_job(client):
    job = client.post("/api/commands/testhttp.sleep", params={"wait": 10}, json={"seconds": 0.05, "steps": 2}).json()
    total = len(client.get(f"/api/jobs/{job['id']}/events").json())
    with client.stream("GET", f"/api/jobs/{job['id']}/stream", params={"after": 2}) as r:
        events = _read_sse(r)
    assert [d["seq"] for k, d in events if k != "end"] == list(range(3, total + 1))
    with client.stream("GET", f"/api/jobs/{job['id']}/stream", headers={"Last-Event-ID": str(total)}) as r:
        assert [k for k, _ in _read_sse(r)] == ["end"]


def test_event_stream_of_cancelled_job_ends(client):
    job = client.post("/api/commands/testhttp.sleep", json={"seconds": 20, "steps": 100}).json()
    time.sleep(0.2)
    client.post(f"/api/jobs/{job['id']}/cancel")
    with client.stream("GET", f"/api/jobs/{job['id']}/stream") as r:
        events = _read_sse(r)
    assert events[-1][0] == "end" and events[-1][1]["state"] == "cancelled"


# --------------------------------------------------------------------------- listing, health, OpenAPI


def _title(components: dict, ref: str) -> str:
    """The title of a component; FastAPI qualifies component names when two models share a name."""
    return components[ref.rsplit("/", 1)[-1]]["title"]


def test_command_listing(client, http_commands):
    listed = {c["name"]: c for c in client.get("/api/commands").json()}
    assert set(http_commands) <= set(listed)
    echo, sleep = listed["testhttp.echo"], listed["testhttp.sleep"]
    assert echo["tool_name"] == "testhttp_echo" and echo["long_running"] is False and echo["read_only"] is True
    components = client.get("/openapi.json").json()["components"]["schemas"]
    assert _title(components, echo["input_schema_ref"]) == "EchoIn"
    assert _title(components, echo["output_schema_ref"]) == "EchoOut"
    assert sleep["long_running"] is True and _title(components, sleep["output_schema_ref"]) == "SleepOut"
    assert listed["testhttp.nooutput"]["output_schema_ref"] is None
    assert len(echo["fingerprint"]) == 16
    detail = client.get("/api/commands/testhttp.echo").json()
    assert detail["input_schema"]["required"] == ["length"] and detail["output_schema"]["title"] == "EchoOut"
    assert client.get("/api/commands/nope").status_code == 404


def test_openapi_carries_exact_schemas(client):
    doc = client.get("/openapi.json").json()
    op = doc["paths"]["/api/commands/testhttp.echo"]["post"]
    assert op["operationId"] == "testhttp_echo" and op["x-fea-command"]["name"] == "testhttp.echo"
    components = doc["components"]["schemas"]
    assert _title(components, op["requestBody"]["content"]["application/json"]["schema"]["$ref"]) == "EchoIn"
    assert op["requestBody"]["required"] is True
    assert _title(components, op["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]) == "EchoOut"
    assert _title(components, op["responses"]["422"]["content"]["application/json"]["schema"]["$ref"]) == "ErrorResponse"
    long_op = doc["paths"]["/api/commands/testhttp.sleep"]["post"]
    assert set(long_op["responses"]) >= {"200", "202"}
    job_schema = components["TesthttpSleepJob"]
    result_refs = [s["$ref"] for s in job_schema["properties"]["result"]["anyOf"] if "$ref" in s]
    assert [_title(components, r) for r in result_refs] == ["SleepOut"]
    params = {p["name"]: p for p in long_op["parameters"]}
    assert params["wait"]["in"] == "query" and params["Idempotency-Key"]["in"] == "header"
    assert "requestBody" in doc["paths"]["/api/commands/testhttp.status"]["post"]


def test_health_reports_no_secrets(client, app):
    r = client.get("/api/health", headers={"Authorization": ""})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["commands"] == len(app.state.commands) and body["mcp"] is False
    text = r.text.lower()
    assert "token" not in text and "workspace" not in text and str(app.state.engine.workspace.root).lower() not in text


def test_docs_pages_are_off(client):
    assert client.get("/docs").status_code == 404 and client.get("/redoc").status_code == 404


# --------------------------------------------------------------------------- files


def test_rendered_picture_is_served(client):
    out = client.post("/api/commands/testhttp.render").json()
    for path in (out["image"]["path"], out["relative"], out["relative"].replace("/", "\\")):
        r = client.get("/api/files", params={"path": path})
        assert r.status_code == 200, (path, r.text)
        assert r.content == PNG_1X1 and r.headers["content-type"] == "image/png"
        assert r.headers["x-content-type-options"] == "nosniff" and "sandbox" in r.headers["content-security-policy"]


@pytest.mark.parametrize("path", [
    "../outside.png", "results/../../outside.png", "..\\outside.png", "results/res_test/renders/../../../x.png",
    "C:/Windows/win.ini", "C:\\Windows\\System32\\drivers\\etc\\hosts", "C:outside.png", "\\\\server\\share\\x.png",
    "//server/share/x.png", "\\\\?\\C:\\Windows\\win.ini", "results/res_test/renders/view.png:stream",
    "results/CON", "NUL.png",
])
def test_file_serving_refuses_escapes(client, path):
    client.post("/api/commands/testhttp.render")
    r = client.get("/api/files", params={"path": path})
    assert r.status_code == 403, (path, r.status_code, r.text)
    assert r.json()["error"]["code"] == "access_denied"


def test_file_serving_refuses_absolute_path_outside_workspace(client, engine, tmp_path):
    secret = tmp_path / "secret.png"
    secret.write_bytes(PNG_1X1)
    r = client.get("/api/files", params={"path": str(secret)})
    assert r.status_code == 403 and r.json()["error"]["code"] == "access_denied"
    sibling = engine.workspace.root.parent / (engine.workspace.root.name + "-evil") / "x.png"
    sibling.parent.mkdir(exist_ok=True)
    sibling.write_bytes(PNG_1X1)
    assert client.get("/api/files", params={"path": str(sibling)}).status_code == 403


def test_file_serving_refuses_other_types_and_missing_files(client, engine):
    (engine.workspace.root / "catalog.sqlite").write_bytes(b"SQLite format 3\x00")
    r = client.get("/api/files", params={"path": "catalog.sqlite"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "access_denied"
    r = client.get("/api/files", params={"path": "results/missing.png"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    assert client.get("/api/files", params={"path": "results"}).status_code in (403, 404)
    assert client.get("/api/files").status_code == 422


def test_rich_command_round_trip_and_nested_unit_error(client):
    body = {"name": "plate", "kind": "aluminium", "loads": [
        {"type": "pressure", "faces": [1], "value": "2 MPa"}, {"type": "force", "faces": [2], "vector": [0, 0, "-5 kN"]}]}
    r = client.post("/api/commands/testhttp.rich", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["summary"] == "plate:2" and out["nested"]["loads"][0]["value"] == pytest.approx(2e6, rel=1e-12)
    assert out["nested"]["loads"][1]["vector"] == pytest.approx([0.0, 0.0, -5000.0], rel=1e-12)
    bad = {"name": "plate", "loads": [{"type": "pressure", "faces": [1], "value": "2 furlongs"}]}
    r = client.post("/api/commands/testhttp.rich", json=bad)
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "unit_error" and err["details"]["errors"][0]["field"] == "loads[0].pressure.value"
    assert "in Pa (SI)" in err["hint"]
    r = client.post("/api/commands/testhttp.rich", json={"name": "plate", "surprise": 1})
    assert r.status_code == 422 and r.json()["error"]["details"]["errors"][0]["type"] == "extra_forbidden"
