
import yaml
from pathlib import Path
from typing import Literal, Dict, Any

class Config:
    def __init__(self, config_path: Path = None):
        self.input_dir = Path("input")
        self.output_dir = Path("output")
        self.error_dir = Path("error")
        self.artifacts_dir = Path("artifacts")
        self.json_dir = self.artifacts_dir / "json"
        self.logs_dir = self.artifacts_dir / "logs"

        self.output_size = [600, 800]  # Default 3:4 aspect ratio, stored as list for YAML compatibility
        self.aspect_ratio: Literal["3:4", "4:5"] = "3:4"
        self.output_format = "jpg"
        self.output_quality = 95

        self.face_detection_model = "mediapipe"
        self.segmentation_model = "rembg"

        # Cropping parameters
        self.expand_top_ratio = 0.35  # % of face height
        self.expand_bottom_ratio = 0.45 # % of face height
        self.expand_sides_ratio = 0.30  # % of face width
        self.min_headroom_ratio = 0.10 # % of output height

        # Error handling thresholds
        self.min_face_confidence = 0.7
        self.max_blur_score = 100.0 # Placeholder, needs proper implementation
        self.max_halo_score = 50.0 # Placeholder

        # CLI parameters will override these
        if config_path:
            self.load_from_yaml(config_path)

    def load_from_yaml(self, config_path: Path):
        with open(config_path, 'r') as f:
            yaml_config = yaml.safe_load(f)
            for key, value in yaml_config.items():
                if hasattr(self, key):
                    if key == "output_size":
                        setattr(self, key, tuple(value))
                    else:
                        setattr(self, key, value)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "error_dir": str(self.error_dir),
            "artifacts_dir": str(self.artifacts_dir),
            "json_dir": str(self.json_dir),
            "logs_dir": str(self.logs_dir),
            "output_size": list(self.output_size),
            "aspect_ratio": self.aspect_ratio,
            "output_format": self.output_format,
            "output_quality": self.output_quality,
            "face_detection_model": self.face_detection_model,
            "segmentation_model": self.segmentation_model,
            "expand_top_ratio": self.expand_top_ratio,
            "expand_bottom_ratio": self.expand_bottom_ratio,
            "expand_sides_ratio": self.expand_sides_ratio,
            "min_headroom_ratio": self.min_headroom_ratio,
            "min_face_confidence": self.min_face_confidence,
            "max_blur_score": self.max_blur_score,
            "max_halo_score": self.max_halo_score,
        }


if __name__ == "__main__":
    # Example usage and saving a default config.yaml
    default_config = Config()
    config_dict = default_config.to_dict()

    config_file_path = Path("config.yaml")
    with open(config_file_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False)

    print(f"Default config saved to {config_file_path}")

    # Example of loading config
    loaded_config = Config(config_file_path)
    print(f"Loaded output_size: {loaded_config.output_size}")
