from PIL import Image

from kyrgyz_anpr.benchmark import benchmark


class IdentityModel:
    def __call__(self, images):
        raise AssertionError("benchmark test should use a patched inference path")


def test_benchmark_reports_throughput(monkeypatch, tmp_path):
    image_path = tmp_path / "plate.png"
    Image.new("RGB", (16, 8)).save(image_path)

    monkeypatch.setattr(
        "kyrgyz_anpr.benchmark.predict_paths",
        lambda model, paths: [{"text": "01"} for _ in paths],
    )
    result = benchmark(IdentityModel(), [image_path], iterations=2)

    assert result["samples"] == 2
    assert result["samples_per_second"] > 0
    assert result["milliseconds_per_sample"] > 0
