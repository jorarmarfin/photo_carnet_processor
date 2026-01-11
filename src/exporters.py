import json
import shutil
from pathlib import Path
from typing import Dict, Any, Union
from PIL import Image
import numpy as np

from src.utils import save_json_metadata

class ImageExporter:
    def __init__(self, config: Any):
        self.config = config

    def export_image(self, image: Union[Image.Image, np.ndarray], original_filename: str, metadata: Dict[str, Any], output_dir: Path) -> Path:
        stem = Path(original_filename).stem
        output_filename = f"{stem}_id.{self.config.output_format}"
        output_path = output_dir / output_filename

        # Ensure output directory exists
        output_dir.mkdir(parents=True, exist_ok=True)

        # Convert numpy array to PIL Image if needed
        if isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image)
        else:
            pil_image = image

        # Ensure RGB mode for saving as JPEG
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')

        # Save image using PIL
        if self.config.output_format.lower() in ("jpg", "jpeg"):
            pil_image.save(str(output_path), "JPEG", quality=self.config.output_quality)
        elif self.config.output_format.lower() == "png":
            pil_image.save(str(output_path), "PNG")
        else:
            # Default to JPG if format is unknown
            pil_image.save(str(output_path), "JPEG", quality=self.config.output_quality)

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

    # Setup config and directories
    cfg = Config()
    create_dirs(cfg)

    exporter = ImageExporter(cfg)

    # Create a dummy image using PIL
    dummy_image = Image.new('RGB', (cfg.output_size[0], cfg.output_size[1]), (0, 255, 0))  # Green image
    original_filename = "test_image.jpg"
    metadata = {"detector_used": "mediapipe", "confidence": 0.95}

    # Test export_image
    output_path = exporter.export_image(dummy_image, original_filename, metadata, cfg.output_dir)
    print(f"Image exported to: {output_path}")
    print(f"Metadata saved for {original_filename}")

    # Test export_error
    dummy_error_image_path = Path("dummy_error.jpg")
    dummy_error = Image.new('RGB', (100, 100), (0, 0, 0))
    dummy_error.save(str(dummy_error_image_path))
    error_metadata = {"detector_used": "mediapipe", "confidence": 0.1}
    exporter.export_error(dummy_error_image_path, error_metadata, "No se detectó cara con suficiente confianza.")
    print(f"Error image and metadata exported for {dummy_error_image_path.name}")
    dummy_error_image_path.unlink()  # Clean up dummy error image
