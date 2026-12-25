"""The local website: the JSON interface, the server's safety checks, and the shown code."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

import ketforge as kf
from ketforge.errors import ValidationError
from ketforge.web import api, create_server

BELL = [{"name": "h", "targets": [0]}, {"name": "x", "targets": [1], "controls": [0]}]


@pytest.fixture(scope="module")
def site():
    server = create_server(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def post(site, data, **headers):
    body = data if isinstance(data, bytes) else json.dumps(data).encode()
    request = urllib.request.Request(site + "/api/run", data=body, headers={"Content-Type": "application/json"} | headers)
    try:
        with urllib.request.urlopen(request) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_the_page_is_served_and_needs_nothing_from_outside(site):
    with urllib.request.urlopen(site) as r:
        page = r.read().decode()
    assert r.headers["Content-Type"].startswith("text/html") and "ketforge" in page
    assert 'src="http' not in page and 'href="http' not in page and "@import" not in page


def test_bell_pair(site):
    status, r = post(site, {"qubits": 2, "operations": BELL, "shots": 500, "observable": "zz"})
    assert status == 200 and r["exact_probabilities"]
    assert {o["bits"]: round(o["probability"], 12) for o in r["outcomes"]} == {"00": 0.5, "11": 0.5}
    assert sum(o["count"] for o in r["outcomes"]) == 500
    assert r["observable"] == {"label": "ZZ", "value": pytest.approx(1), "error": 0.0}
    np.testing.assert_allclose(r["bloch"], np.zeros((2, 3)), atol=1e-12)


@pytest.mark.parametrize("angle,axis,expected", [("rx", 0, [0, -1, 0]), ("ry", 0, [1, 0, 0]), ("x", 1, [0, 0, -1])])
def test_bloch_vectors(angle, axis, expected):
    op = {"name": angle, "targets": [1], "params": [] if angle == "x" else [np.pi / 2]}
    r = api.run({"qubits": 2, "operations": [op]})
    np.testing.assert_allclose(r["bloch"], [[0, 0, 1], expected], atol=1e-12)


def test_methods_agree_and_say_when_they_only_sample():
    noise = {"kind": "amplitude_damping", "strength": 0.1, "readout": 0.02}
    exact = api.run({"qubits": 2, "operations": BELL, "noise": noise, "backend": "density_matrix"})
    p = {o["bits"]: o["probability"] for o in exact["outcomes"]}
    assert exact["exact_probabilities"] and sum(p.values()) == pytest.approx(1)
    for backend in ("trajectories", "mps"):
        r = api.run({"qubits": 2, "operations": BELL, "noise": noise, "backend": backend, "shots": 20000})
        assert not r["exact_probabilities"] and "approximate" in r["accuracy"]
        assert all(o["probability"] is None for o in r["outcomes"])
        for o in r["outcomes"]:
            assert abs(o["count"] / 20000 - p[o["bits"]]) < 5 * np.sqrt(0.25 / 20000)


def test_small_noisy_circuits_are_solved_exactly():
    r = api.run({"qubits": 3, "operations": BELL, "noise": {"kind": "depolarizing", "strength": 0.02}})
    assert r["backend"] == "density_matrix" and r["exact_probabilities"]


def test_shown_code_repeats_the_result():
    request = {"qubits": 3, "shots": 400, "seed": 5, "backend": "density_matrix",
               "noise": {"kind": "phase_flip", "strength": 0.05, "readout": 0.01},
               "operations": [*BELL, {"name": "z", "targets": [2], "controls": [0, 1]},
                              {"name": "rx", "targets": [2], "params": [np.pi / 3]},
                              {"name": "p", "targets": [1], "controls": [0], "params": [0.123]},
                              {"name": "swap", "targets": [0, 2]}]}
    shown = api.run(request)
    names: dict = {}
    exec(shown["code"], names)
    assert names["r"].counts == {o["bits"]: o["count"] for o in shown["outcomes"] if o["count"]}
    kf.Circuit(1)  # the package stays usable afterwards


@pytest.mark.parametrize("change", [
    {"qubits": 0}, {"qubits": 11}, {"qubits": "2"}, {"shots": 0}, {"shots": 10**9}, {"backend": "magic"},
    {"operations": [{"name": "nope", "targets": [0]}]}, {"operations": [{"name": "h", "targets": [7]}]},
    {"operations": [{"name": "x", "targets": [0], "controls": [0]}]}, {"operations": [{"name": "h", "targets": [0]}] * 401},
    {"operations": [{"name": "rx", "targets": [0], "params": [float("nan")]}]}, {"noise": {"kind": "gremlins"}},
    {"noise": {"kind": "bit_flip", "strength": 2}}, {"observable": "Z"}, {"observable": "QQ"}, {"seed": -1},
])
def test_bad_requests_get_a_message(site, change):
    status, r = post(site, {"qubits": 2, "operations": BELL} | change)
    assert status == 400 and r["error"]


def test_only_the_local_page_is_answered(site):
    good = {"qubits": 1, "operations": []}
    assert post(site, good)[0] == 200
    assert post(site, good, **{"Content-Type": "text/plain"})[0] == 403  # what a foreign page can send unasked
    assert post(site, good, Host="evil.example")[0] == 403
    assert post(site, b"not json")[0] == 400
    assert post(site, b" " * 1_000_001)[0] == 413
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(site + "/../pyproject.toml")


def test_a_taken_port_is_skipped():
    first = create_server(0)
    port = first.server_address[1]
    second = create_server(port)
    try:
        assert port < second.server_address[1] <= port + 20
        assert second.server_address[0] == "127.0.0.1"
    finally:
        first.server_close()
        second.server_close()


def test_more_than_ten_qubits_is_a_page_limit_only():
    with pytest.raises(ValidationError):
        api.build_circuit({"qubits": 12, "operations": []})
