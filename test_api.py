import io
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from api.main import app


class DummyModel:
    def predict(self, x, verbose=0):
        return np.array([[0.85, 0.10, 0.05]], dtype=np.float32)


def make_test_image_bytes() -> bytes:
    img = Image.new("RGB", (224, 224), color=(120, 180, 220))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def get_client() -> TestClient:
    app.state.model = DummyModel()
    app.state.labels = ["Watches", "Sunglasses", "Backpacks"]
    return TestClient(app)


def test_predict_valid_image():
    client = get_client()
    response = client.post(
        "/api/v1/predict",
        files={"file": ("watch.jpg", make_test_image_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_category"] == "Watches"
    assert body["needs_manual_review"] is False
    assert len(body["top_3_predictions"]) == 3


def test_predict_invalid_file_type():
    client = get_client()
    response = client.post(
        "/api/v1/predict",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400


def test_predict_corrupted_image():
    client = get_client()
    response = client.post(
        "/api/v1/predict",
        files={"file": ("broken.jpg", b"corrupted-bytes", "image/jpeg")},
    )
    assert response.status_code == 422


def test_predict_oversized_file():
    client = get_client()
    oversized = b"0" * (6 * 1024 * 1024)  # 6 MB
    response = client.post(
        "/api/v1/predict",
        files={"file": ("huge.jpg", oversized, "image/jpeg")},
    )
    assert response.status_code == 413