from pathlib import Path

from brain_tumor.config import CLASSES, IMAGE_SIZE, NUM_CLASSES, default_config, load_config


def test_classes_are_the_four_expected():
    assert CLASSES == ["glioma", "meningioma", "pituitary", "notumor"]
    assert NUM_CLASSES == 4
    assert IMAGE_SIZE == 224


def test_default_config_has_all_sections():
    cfg = default_config()
    assert cfg["model"]["name"] == "efficientnet_b0"
    assert cfg["model"]["dropout"] == 0.3
    assert cfg["data"]["batch_size"] == 32
    assert cfg["training"]["epochs"] == 20
    assert cfg["training"]["lr"] == 3e-4
    assert cfg["data"]["classes"] == CLASSES


def test_load_config_reads_yaml(tmp_path):
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(
        "model:\n  dropout: 0.5\ntraining:\n  epochs: 3\n", encoding="utf-8"
    )
    cfg = load_config(yaml_path)
    assert cfg["model"]["dropout"] == 0.5
    assert cfg["training"]["epochs"] == 3
    # Unspecified keys keep their defaults.
    assert cfg["model"]["name"] == "efficientnet_b0"


def test_load_config_falls_back_to_defaults_for_missing_file():
    cfg = load_config(Path("/nonexistent/config.yaml"))
    assert cfg["training"]["epochs"] == 20
