import asyncio
import base64
import io
import os
import socket
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from torchvision import models

from src import main


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SOURCE", "local")
    monkeypatch.setenv("UPLOAD", "false")
    monkeypatch.delenv("MODEL_PRECISION", raising=False)
    images = tmp_path / "data/images"
    images.mkdir(parents=True)
    (tmp_path / "data/embeddings_resnet50").mkdir()
    Image.new("RGB", (32, 24), "orange").save(images / "sample.jpg")

    # Exercise all service cache and API paths without external model downloads.
    def tiny_model(self):
        return torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool2d((1, 1)),
            torch.nn.Flatten(),
            torch.nn.Linear(3, 2048),
        ).eval()

    monkeypatch.setattr(main.ImageSimilarityModel, "_get_model", tiny_model)
    return tmp_path


def test_existing_tensor_cache_is_preserved(dataset):
    original = dataset / "data/embeddings_resnet50/sample.pt"
    torch.save(torch.ones(2048), original)
    original_bytes = original.read_bytes()
    model = main.ImageSimilarityModel()
    asyncio.run(model.load_dataset_local())
    assert model.features.shape == (1, 2048)
    assert torch.allclose(model.features.norm(dim=1), torch.ones(1))
    assert original.read_bytes() == original_bytes
    cache = torch.load(
        dataset / "data/embeddings_resnet50_v2/sample.pt", weights_only=True
    )
    assert torch.equal(cache, torch.ones(2048))


@pytest.mark.parametrize("legacy", [None, "numpy", "corrupt", "nan", "wrong_shape"])
def test_missing_or_invalid_cache_is_rebuilt_as_tensor(dataset, legacy):
    original = dataset / "data/embeddings_resnet50/sample.pt"
    if legacy == "numpy":
        torch.save(np.ones(2048, dtype=np.float32), original)
    elif legacy == "corrupt":
        original.write_bytes(b"invalid cache")
    elif legacy == "nan":
        torch.save(torch.full((2048,), float("nan")), original)
    elif legacy == "wrong_shape":
        torch.save(torch.ones(3), original)
    original_bytes = original.read_bytes() if original.exists() else None
    model = main.ImageSimilarityModel()
    asyncio.run(model.load_dataset_local())
    cached = torch.load(
        dataset / "data/embeddings_resnet50_v2/sample.pt", weights_only=True
    )
    assert isinstance(cached, torch.Tensor)
    assert cached.shape == (2048,)
    assert cached.dtype == torch.float32
    assert torch.isfinite(cached).all()
    assert cached.requires_grad is False
    if original_bytes is not None:
        assert original.read_bytes() == original_bytes
    # A restart uses exactly the generated tensor rather than recomputing it.
    second = main.ImageSimilarityModel()
    asyncio.run(second.load_dataset_local())
    assert torch.equal(second.features, model.features)


def test_bad_v2_falls_back_to_valid_legacy(dataset):
    current = dataset / "data/embeddings_resnet50_v2"
    current.mkdir()
    (current / "sample.pt").write_bytes(b"invalid cache")
    torch.save(torch.ones(2048), dataset / "data/embeddings_resnet50/sample.pt")
    asyncio.run(main.ImageSimilarityModel().load_dataset_local())
    assert torch.equal(
        torch.load(current / "sample.pt", weights_only=True), torch.ones(2048)
    )


def test_atomic_write_preserves_existing_entry_on_failure(dataset, monkeypatch):
    destination = dataset / "data/embeddings_resnet50/sample.pt"
    destination.write_bytes(b"previous cache")

    def fail_replace(*args):
        raise OSError("disk failure")

    monkeypatch.setattr(main.os, "replace", fail_replace)
    with pytest.raises(OSError, match="disk failure"):
        main.ImageSimilarityModel.save_embedding(torch.ones(2048), str(destination))
    assert destination.read_bytes() == b"previous cache"
    assert not list(destination.parent.glob("*.tmp"))


def test_unrecoverable_image_fails_startup(dataset):
    (dataset / "data/images/sample.jpg").write_bytes(b"invalid image")
    with pytest.raises(RuntimeError, match="Cannot load or regenerate"):
        with TestClient(main.app):
            pass
    assert main.image_similarity_model is None


def test_empty_dataset_fails_startup(dataset):
    (dataset / "data/images/sample.jpg").unlink()
    with pytest.raises(ValueError, match="no usable images"):
        with TestClient(main.app):
            pass
    assert main.image_similarity_model is None


def test_readiness_and_multipart_contract_including_single_image(dataset):
    with TestClient(main.app) as client:
        assert client.get("/healthz").json() == {"status": "ready"}
        assert client.get("/healthz").status_code == 200
        contents = (dataset / "data/images/sample.jpg").read_bytes()
        response = client.post(
            "/predict", files={"image": ("query.jpg", contents, "image/jpeg")}
        )
        assert response.status_code == 200
        results = response.json()["similar_images"]
        assert len(results) == 1
        assert results[0]["rank"] == 1
        assert results[0]["filename"] == "sample.jpg"
        assert isinstance(results[0]["similarity_percentage"], float)
        with Image.open(
            io.BytesIO(base64.b64decode(results[0]["image_base64"], validate=True))
        ) as image:
            image.verify()
        assert (
            client.post(
                "/predict", files={"wrong": ("query.jpg", contents)}
            ).status_code
            == 422
        )
    assert main.image_similarity_model is None
    # Without entering lifespan, readiness and prediction must reject requests.
    client = TestClient(main.app)
    assert client.get("/healthz").status_code == 503
    assert (
        client.post("/predict", files={"image": ("query.jpg", contents)}).status_code
        == 503
    )


def test_real_resnet_state_dict_loads_strictly(tmp_path, monkeypatch):
    source = os.getenv("TEST_MODEL_WEIGHTS")
    weights = (
        Path(source)
        if source
        else Path(__file__).resolve().parents[1] / "resnet50_model.pth"
    )
    # Docker tests use the real V1 checkpoint built into the image. Local unit
    # tests can validate the state-dictionary contract without a network request.
    state = (
        torch.load(weights, weights_only=True, map_location="cpu")
        if weights.exists()
        else models.resnet50(weights=None).state_dict()
    )
    torch.save(state, tmp_path / "resnet50_model.pth")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MODEL_PRECISION", raising=False)
    model = main.ImageSimilarityModel()
    assert next(model.model.parameters()).dtype == torch.float32
    with torch.inference_mode():
        assert model.model(torch.ones(1, 3, 224, 224)).shape == (1, 2048, 1, 1)
    (tmp_path / "data/images").mkdir(parents=True)
    Image.new("RGB", (32, 24), "orange").save(tmp_path / "data/images/sample.jpg")
    asyncio.run(model.load_dataset_local())
    cached = torch.load(
        tmp_path / "data/embeddings_resnet50_v2/sample.pt", weights_only=True
    )
    assert cached.shape == (2048,)
    assert torch.isfinite(cached).all()
    restarted = main.ImageSimilarityModel()
    asyncio.run(restarted.load_dataset_local())
    assert torch.equal(model.features, restarted.features)


def test_s3_download_failure_is_not_silently_ignored():
    class BrokenClient:
        def download_file(self, *args):
            raise OSError("download failed")

    model = main.ImageSimilarityModel.__new__(main.ImageSimilarityModel)
    with pytest.raises(RuntimeError, match="download failed"):
        model.download_file(
            (BrokenClient(), "bucket", "images/sample.jpg", "local.jpg")
        )


def test_temporary_s3_credentials_include_session_token(monkeypatch):
    monkeypatch.setenv("AWS_SESSION_TOKEN", "temporary-test-token")
    captured = {}

    def client(service, **kwargs):
        captured.update(kwargs)
        return service

    monkeypatch.setattr(main.boto3, "client", client)
    assert (
        main.get_client(
            "eu-west-1",
            aws_access_key_id="test-key",
            aws_secret_access_key="test-secret",
        )
        == "s3"
    )
    assert captured["aws_session_token"] == "temporary-test-token"


@pytest.mark.skipif(
    not socket.has_dualstack_ipv6(), reason="Dual-stack IPv6 unavailable"
)
def test_listener_accepts_private_ipv6_and_public_ipv4():
    with main.create_listener("::", 0) as listener:
        port = listener.getsockname()[1]
        assert listener.getsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY) == 0
        for host in ("127.0.0.1", "::1"):
            with socket.create_connection((host, port), timeout=2):
                connection, _ = listener.accept()
                connection.close()
