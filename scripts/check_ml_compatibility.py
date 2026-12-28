"""Read-only compatibility probe; run with each candidate ML environment.

Uses the committed service class, avoiding app startup and remote storage.
Writes results only to --output; input weights, images and caches are untouched.
"""

import argparse
import ast
import asyncio
import hashlib
import io
import json
import logging
import os
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
import torchvision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Dataset root containing images/ and embeddings_resnet50/",
    )
    parser.add_argument("--queries", type=int, default=5)
    parser.add_argument(
        "--source-ref",
        default="13105c59c7adce4757cde2a29f86a074ddf5bd07",
        help="Historical service revision used as the baseline",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data_dir = (args.data_dir or root / "service/data").resolve()
    source = subprocess.check_output(
        ["git", "show", args.source_ref + ":service/src/main.py"], cwd=root, text=True
    )
    tree = ast.parse(source)
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "ImageSimilarityModel"
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            cls,
        ],
        type_ignores=[],
    )
    namespace = dict(
        globals(),
        TOP_K=5,
        base64=__import__("base64"),
        logger=logging.getLogger(__name__),
    )
    exec(
        compile(ast.fix_missing_locations(module), "committed-service-class", "exec"),
        namespace,
    )
    service = namespace["ImageSimilarityModel"].__new__(
        namespace["ImageSimilarityModel"]
    )
    torch.set_num_threads(2)
    result = {
        "versions": {
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "pillow": Image.__version__,
        },
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", args.source_ref], cwd=root, text=True
        ).strip(),
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "cache_failures": [],
        "data_dir": str(data_dir),
    }
    model = models.resnet50(weights=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        state = torch.load(args.weights, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    service.model = torch.nn.Sequential(*list(model.children())[:-1])
    service.preprocess = service._get_preprocess()
    service.postprocess = service._get_postprocess()
    service.combine = service._get_combine()
    result["weights_strict_load"] = True
    features, files = [], []
    for path in sorted((data_dir / "embeddings_resnet50").glob("*.pt")):
        try:
            tensor = torch.load(path, map_location="cpu", weights_only=True)
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.numel() != 2048
                or not torch.isfinite(tensor).all()
            ):
                raise ValueError("Expected finite tensor with 2048 elements")
            features.append(tensor)
            files.append(path.stem)
        except Exception as exc:
            result["cache_failures"].append({"file": path.name, "error": str(exc)})
    result["cache_loaded"] = len(features)
    if not features:
        raise RuntimeError("No usable cache entries")
    service.features = service.combine(features)
    result["combined_shape"] = list(service.features.shape)
    queries = []
    for stem in files:
        for suffix in (".jpg", ".jpeg"):
            path = data_dir / "images" / (stem + suffix)
            if path.exists():
                queries.append(path)
                break
        if len(queries) == args.queries:
            break
    result["predictions"] = []
    for path in queries:
        with Image.open(path) as image, torch.no_grad():
            embedding = service.postprocess(
                service.model(service.preprocess(image.convert("RGB")).unsqueeze(0))
            )
        scores = (
            torch.mm(torch.from_numpy(embedding).unsqueeze(0), service.features.t())
            .squeeze()
            .numpy()
        )
        indices = np.argsort(scores)[::-1][:5]
        result["predictions"].append(
            {
                "query": path.name,
                "top5": [files[i] for i in indices],
                "scores": [float(scores[i]) for i in indices],
            }
        )
    if not queries:
        raise RuntimeError("No matching images available for inference")
    # Exercise actual dataset startup and prediction with only the local copy.
    # Require a complete warm cache so this stage cannot regenerate source files.
    image_files = [
        p
        for p in (data_dir / "images").iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg")
    ]
    if any(
        not (data_dir / "embeddings_resnet50" / (p.stem + ".pt")).exists()
        for p in image_files
    ):
        raise RuntimeError("Startup probe requires a complete warm cache")
    previous_cwd = Path.cwd()
    try:
        with tempfile.TemporaryDirectory(prefix="instagram-startup-") as working:
            (Path(working) / "data").symlink_to(data_dir, target_is_directory=True)
            os.chdir(working)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                asyncio.run(service.load_dataset_local())
            result["actual_dataset_startup"] = {
                "images": len(service.valid_files),
                "shape": list(service.features.shape),
            }
            predictions = []
            for path in queries:
                with Image.open(path) as image:
                    matches = asyncio.run(
                        service.compare_new_image(image.convert("RGB"))
                    )
                for match in matches:
                    image_bytes = namespace["base64"].b64decode(
                        match["image_base64"], validate=True
                    )
                    with Image.open(io.BytesIO(image_bytes)) as decoded:
                        decoded.verify()
                predictions.append(
                    {
                        "query": path.name,
                        "results": len(matches),
                        "top5": [m["filename"] for m in matches],
                        "base64_images_valid": True,
                    }
                )
            result["actual_predictions"] = predictions
    finally:
        os.chdir(previous_cwd)
    # Exercise the actual committed generation path. It does not save files.
    generated = asyncio.run(service.get_image_embeddings(str(queries[0])))
    result["generated_type"] = type(generated).__name__
    buf = io.BytesIO()
    torch.save(generated, buf)
    buf.seek(0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            torch.load(buf)
        result["generated_default_reload"] = "passed"
    except Exception as exc:
        result["generated_default_reload"] = {
            "error": type(exc).__name__,
            "message": str(exc),
        }
    try:
        service.combine([generated])
        result["generated_combine"] = "passed"
    except Exception as exc:
        result["generated_combine"] = {"error": type(exc).__name__, "message": str(exc)}
    # Prove the proposed tensor format fixes both operations without unsafe load.
    tensor = torch.as_tensor(generated).detach().cpu().float().contiguous()
    buf = io.BytesIO()
    torch.save(tensor, buf)
    buf.seek(0)
    reloaded = torch.load(buf, weights_only=True, map_location="cpu")
    assert torch.equal(tensor, reloaded)
    assert service.combine([reloaded]).shape == (1, 2048)
    result["tensor_format_roundtrip_and_combine"] = "passed"
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("predictions", "actual_predictions")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
