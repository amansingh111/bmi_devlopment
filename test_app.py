import json

import pytest
from app import app, metrics

client = app.test_client()


def test_home():
    assert client.get("/").status_code == 200
    assert client.get("/health").json == {"status": "ok"}
    assert not app.debug


@pytest.mark.parametrize("payload", ["{", "[]", "null", "{}", '{"foo":1}'])
def test_invalid_json(payload):
    assert (
        client.post(
            "/predict_api", data=payload, content_type="application/json"
        ).status_code
        == 400
    )


def test_content():
    assert client.post("/predict_api", data="x").status_code == 415
    assert client.post("/predict_api", json={"a": "x" * 17000}).status_code == 413


def test_form():
    assert client.post("/predict", data={}).status_code == 400
    assert b"Prediction:" in client.post("/predict", data=valid).data


def call(data):
    return client.post(
        "/predict_api", data=json.dumps(data), content_type="application/json"
    )


def test_order():
    a = call(valid)
    assert a.status_code == 200 and a.json["prediction"]
    assert a.json == call(dict(reversed(list(valid.items())))).json


valid = {"Gender": "Male", "Height": 174, "Weight": 96}


@pytest.mark.parametrize(
    "field,value",
    [
        ("Gender", True),
        ("Gender", "bad"),
        ("Weight", -2),
        ("Height", "nan"),
        ("Height", None),
        ("Weight", []),
        ("Weight", 999),
    ],
)
def test_invalid(field, value):
    assert call({**valid, field: value}).status_code == 400


def test_split():
    assert metrics["train"] + metrics["test"] == 489
    assert metrics["accuracy"] > metrics["baseline"]
    assert call({**valid, "Height": 175.5}).json["index"] in range(6)
