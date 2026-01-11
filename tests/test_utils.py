import pytest
from pathlib import Path
import json
from src.utils import save_json_metadata, load_json_metadata

# Mock config for testing
class MockConfig:
    def __init__(self):
        self.json_dir = Path("test_artifacts/json")

@pytest.fixture
def mock_config():
    config = MockConfig()
    config.json_dir.mkdir(parents=True, exist_ok=True)
    yield config
    import shutil
    shutil.rmtree(config.json_dir.parent)

def test_save_and_load_json_metadata(mock_config):
    metadata = {"test_key": "test_value", "number": 123}
    test_path = mock_config.json_dir / "test_metadata.json"

    save_json_metadata(test_path, metadata)

    assert test_path.exists()
    loaded_metadata = load_json_metadata(test_path)
    assert loaded_metadata == metadata


# No specific name normalization function yet, but we can add a placeholder test
# if we implement one later.
# For now, we assume file.stem handles basic normalization for output names.
