import asyncio
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src import main


class FakeModel:
    def encode_image(self, image_tensor):
        # Return a predictable per-image embedding without loading model weights.
        value = float(image_tensor.mean().item())
        return torch.full((2,), value)


def write_image(path: Path, colour: tuple[int, int, int] = (255, 0, 0)) -> None:
    Image.new("RGB", (8, 8), colour).save(path)


def test_get_embedding_filename_uses_stem_and_pt_extension() -> None:
    assert main.get_embedding_filename("/tmp/photo.JPEG") == "photo.pt"


def test_load_and_process_image_reuses_cached_tensor(tmp_path: Path) -> None:
    image_path = tmp_path / "photo.jpg"
    write_image(image_path)
    embeddings_dir = tmp_path / "embeddings"
    embeddings_dir.mkdir()
    cached_path = embeddings_dir / "photo.pt"
    torch.save(torch.tensor([1.0, 2.0]), cached_path)

    original_load = torch.load
    calls = 0

    def counting_load(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_load(*args, **kwargs)

    main.torch.load = counting_load
    try:
        result = asyncio.run(
            main.load_and_process_image(
                FakeModel(),
                lambda path: torch.ones(1, 2),
                lambda embedding: embedding,
                str(image_path),
                str(embeddings_dir),
            )
        )
    finally:
        main.torch.load = original_load

    assert calls == 1
    assert result.tolist() == [1.0, 2.0]


def test_load_and_process_image_saves_generated_embedding(tmp_path: Path) -> None:
    image_path = tmp_path / "photo.jpg"
    write_image(image_path)
    embeddings_dir = tmp_path / "embeddings"
    embeddings_dir.mkdir()

    result = asyncio.run(
        main.load_and_process_image(
            FakeModel(),
            lambda path: torch.ones(1, 2),
            lambda embedding: embedding,
            str(image_path),
            str(embeddings_dir),
        )
    )

    assert result.tolist() == [1.0, 1.0]
    assert torch.equal(torch.load(embeddings_dir / "photo.pt", weights_only=True), result)


def test_load_dataset_filters_non_images_and_combines_embeddings(tmp_path: Path) -> None:
    data_dir = tmp_path / "data" / "images"
    data_dir.mkdir(parents=True)
    write_image(data_dir / "first.jpg", (10, 10, 10))
    write_image(data_dir / "second.jpeg", (20, 20, 20))
    (data_dir / "notes.txt").write_text("not an image")
    embeddings_dir = tmp_path / "embeddings"

    def preprocess(path: str) -> torch.Tensor:
        with Image.open(path) as image:
            mean = image.convert("RGB").getpixel((0, 0))[0] / 255
        return torch.full((1, 2), mean)

    def postprocess(embedding: torch.Tensor) -> torch.Tensor:
        return embedding

    def combine(features: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack(features)

    original_get_model = main.get_model
    main.get_model = lambda model: (FakeModel(), preprocess, postprocess, combine)
    try:
        features, valid_files = asyncio.run(
            main.load_dataset(
                main.Model.ResNet50,
                str(data_dir),
                str(embeddings_dir),
            )
        )
    finally:
        main.get_model = original_get_model

    assert set(valid_files) == {"first.jpg", "second.jpeg"}
    assert features.shape == (2, 2)
    assert len(list(embeddings_dir.glob("*.pt"))) == 2
    assert np.isfinite(features.numpy()).all()


def test_analyse_dataset_reports_deterministic_similarity_pairs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    features = torch.tensor([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])

    result = main.analyse_dataset(features, ["a.jpg", "b.jpg", "c.jpg"], "test")

    assert result["most_similar_pair"][:2] == ("a.jpg", "b.jpg")
    assert result["least_similar_pair"][2] <= result["most_similar_pair"][2]
    assert result["avg_similarity"] == pytest.approx(0.7, rel=1e-4)
    assert (tmp_path / "similarity_distribution_test.png").exists()
