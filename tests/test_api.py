from fastapi.testclient import TestClient

from src.api import create_app
from src.db import connect
from src.detect import PRIMARY


def test_queue_review_and_csv(tmp_path):
    db = tmp_path / "test.sqlite"
    image = tmp_path / "images" / "val" / "test.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"test image")
    with TestClient(create_app(db, tmp_path, tmp_path)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/reports").status_code == 200
        assert client.get("/api/report/drift").status_code == 404
        assert client.get("/api/queue").json()["item"] is None
        with connect(db) as connection:
            connection.execute("INSERT INTO images VALUES (1, 'val/test.jpg','val',100,100,50,4)")
            connection.execute(
                "INSERT INTO detections VALUES (1,1,?,0,.4,10,10,30,30,2,?)",
                (PRIMARY, '["low confidence"]'),
            )
            connection.execute(
                "INSERT INTO detections VALUES (2,1,?,3,.6,10,10,30,30,1,?)",
                (PRIMARY, '["tiny box"]'),
            )
        assert client.get("/api/queue").json()["item"]["reasons"] == ["low confidence"]
        assert client.get("/api/image/1").content == b"test image"
        assert client.put("/api/review/1", json={"decision": "relabel"}).status_code == 422
        assert client.put("/api/review/1", json={"decision": "relabel", "replacement": 0}).status_code == 422
        assert client.put("/api/review/1", json={"decision": "relabel", "replacement": 2}).status_code == 200
        assert client.get("/api/queue").json() == {"flagged": 1, "reviewed": 1, "item": None}
        remaining = client.get("/api/queue", params={"scope": "flagged"}).json()
        assert remaining["flagged"] == 2
        assert remaining["item"]["id"] == 2
        assert ",relabel,D20," in client.get("/api/reviews.csv").text
    with TestClient(create_app(db, tmp_path, tmp_path)) as client:
        assert client.get("/api/queue").json()["reviewed"] == 1
