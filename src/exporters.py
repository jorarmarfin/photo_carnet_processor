import cv2
import json
from pathlib import Path
from typing import Dict, Any

from src.utils import save_json_metadata

class ImageExporter:
    def __init__(self, config: Any):
        self.config = config

    def export_image(self, image: cv2.Mat, original_filename: str, metadata: Dict[str, Any], output_dir: Path) -> Path:
        stem = Path(original_filename).stem
        output_filename = f"{stem}_id.{self.config.output_format}"
        output_path = output_dir / output_filename

        # Ensure output directory exists
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save image
        if self.config.output_format.lower() == "jpg" or self.config.output_format.lower() == "jpeg":
            cv2.imwrite(str(output_path), image, [int(cv2.IMWRITE_JPEG_QUALITY), self.config.output_quality])
        elif self.config.output_format.lower() == "png":
            cv2.imwrite(str(output_path), image)
        else:
            # Default to JPG if format is unknown
            cv2.imwrite(str(output_path), image, [int(cv2.IMWRITE_JPEG_QUALITY), self.config.output_quality])

        # Update metadata with output path and status
        metadata["output_path"] = str(output_path)
        metadata["status"] = "ok"

        # Save metadata JSON
        json_filename = f"{stem}.json"
        json_path = self.config.json_dir / json_filename
        save_json_metadata(json_path, metadata)

        return output_path

    def export_error(self, original_image_path: Path, metadata: Dict[str, Any], error_reason: str):
        stem = original_image_path.stem
        error_filename = original_image_path.name
        error_path = self.config.error_dir / error_filename

        # Ensure error directory exists
        self.config.error_dir.mkdir(parents=True, exist_ok=True)

        # Copy original image to error folder
        import shutil
        shutil.copy(original_image_path, error_path)

        # Update metadata with error info
        metadata["input_path"] = str(original_image_path)
        metadata["status"] = "error"
        metadata["error_reason"] = error_reason

        # Save metadata JSON in artifacts/json
        json_filename = f"{stem}.json"
        json_path = self.config.json_dir / json_filename
        save_json_metadata(json_path, metadata)


if __name__ == "__main__":
    from src.config import Config
    from src.utils import create_dirs
    import numpy as np

    # Setup config and directories
    cfg = Config()
    create_dirs(cfg)

    exporter = ImageExporter(cfg)

    # Create a dummy image
    dummy_image = np.full((cfg.output_size[1], cfg.output_size[0], 3), (0, 255, 0), dtype=np.uint8) # Green image
    original_filename = "test_image.jpg"
    metadata = {"detector_used": "mediapipe", "confidence": 0.95}

    # Test export_image
    output_path = exporter.export_image(dummy_image, original_filename, metadata, cfg.output_dir)
    print(f"Image exported to: {output_path}")
    print(f"Metadata saved for {original_filename}")

    # Test export_error
    dummy_error_image_path = Path("dummy_error.jpg")
    cv2.imwrite(str(dummy_error_image_path), np.zeros((100, 100, 3), dtype=np.uint8)) # Create a dummy error image
    error_metadata = {"detector_used": "mediapipe", "confidence": 0.1}
    exporter.export_error(dummy_error_image_path, error_metadata, "No se detectó cara con suficiente confianza.")
    print(f"Error image and metadata exported for {dummy_error_image_path.name}")
    dummy_error_image_path.unlink() # Clean up dummy error image
