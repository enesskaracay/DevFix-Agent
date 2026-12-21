from pathlib import Path


def test_yaml_package_is_declared():
    requirements = Path("requirements.txt").read_text(encoding="utf-8")
    assert "PyYAML" in requirements
