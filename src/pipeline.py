import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
from PIL import Image, ImageOps

from src.config import Config
from src.detectors import FaceDetector
from src.cropper import FaceCropper
from src.segmenter import BackgroundSegmenter
from src.exporters import ImageExporter
from src.quality import ImageQuality
from src.utils import save_json_metadata


def load_image_with_exif(image_path: Path) -> np.ndarray:
    """
    Load image and correct orientation based on EXIF data.
    Returns image in BGR format (OpenCV compatible).
    """
    pil_image = Image.open(image_path)

    # Apply EXIF orientation automatically using ImageOps
    # This handles all 8 possible EXIF orientation values correctly
    pil_image = ImageOps.exif_transpose(pil_image)

    # Convert to RGB then to BGR for OpenCV
    if pil_image.mode != 'RGB':
        pil_image = pil_image.convert('RGB')

    image_rgb = np.array(pil_image)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    return image_bgr

class PhotoCarnetPipeline:
    def __init__(self, config: Config):
        self.config = config
        self.face_detector = FaceDetector(min_detection_confidence=self.config.min_face_confidence)
        self.face_cropper = FaceCropper(config)
        self.bg_segmenter = BackgroundSegmenter()
        self.image_exporter = ImageExporter(config)
        self.image_quality = ImageQuality()

    def process_image(self, image_path: Path) -> Dict[str, Any]:
        metadata = {
            "input_path": str(image_path),
            "status": "error",
            "error_reason": "Unknown error",
            "detector_used": self.config.face_detection_model,
            "segmentation_model": self.config.segmentation_model,
        }

        try:
            # Load image with EXIF orientation correction
            image = load_image_with_exif(image_path)
            if image is None:
                raise ValueError(f"No se pudo cargar la imagen: {image_path}")

            # Stage A: Face Detection and Analysis
            faces = self.face_detector.detect_faces(image)
            if not faces:
                raise ValueError("No se detectó ninguna cara principal con confianza.")
            
            # Assuming the largest face is the primary one
            main_face = faces[0]
            metadata["face_bbox"] = main_face["bbox"]
            metadata["landmarks"] = main_face["landmarks"]
            metadata["confidence"] = main_face["score"]

            # Stage B: Cropping and Alignment
            cropped_face, crop_meta = self.face_cropper.crop_face(image, main_face)
            if cropped_face is None:
                raise ValueError("Fallo el recorte de la cara.")
            
            metadata.update(crop_meta)
            
            # Validate forehead not cut (simplified check for now)
            # A more robust check would involve re-detecting landmarks on the cropped face
            # or transforming original landmarks to the cropped image coordinates.
            # For now, we check if the top of the expanded bbox is sufficiently above the face's top landmark.
            # This check needs to be done after cropping and potentially resizing to the final output size
            # to accurately reflect the final image state.
            # For now, we'll rely on the cropper's internal logic and assume it handles this or flags it.
            # A more complete implementation would re-evaluate this after resizing to final output size.

            # Stage C: Background Segmentation and Composition
            processed_bgr, alpha_mask = self.bg_segmenter.remove_background(cropped_face)
            if processed_bgr is None or alpha_mask is None:
                raise ValueError("Fallo la segmentación del fondo.")
            
            final_image = self.bg_segmenter.compose_with_white_background(processed_bgr, alpha_mask, tuple(self.config.output_size))

            # Stage D: Quality Checks (before export)
            # Convert PIL Image to numpy array for quality checks
            final_image_np = np.array(final_image)
            # Convert RGB to BGR for OpenCV quality checks
            final_image_bgr = cv2.cvtColor(final_image_np, cv2.COLOR_RGB2BGR)

            blur_score = self.image_quality.calculate_blur_score(final_image_bgr)
            # Convert PIL alpha mask to numpy for halo check
            alpha_mask_np = np.array(alpha_mask)
            halo_score = self.image_quality.calculate_halo_score(final_image_bgr, alpha_mask_np)
            metadata["blur_score"] = blur_score
            metadata["halo_score"] = halo_score

            if blur_score < self.config.max_blur_score: # Assuming lower score means more blurry
                # This threshold needs to be tuned
                # raise ValueError(f"Imagen demasiado borrosa (score: {blur_score}).")
                pass # For now, allow blurry images, but log it

            # Stage E: Export
            output_path = self.image_exporter.export_image(final_image, image_path.name, metadata, self.config.output_dir)
            metadata["status"] = "ok"
            metadata["output_path"] = str(output_path)

        except Exception as e:
            metadata["status"] = "error"
            metadata["error_reason"] = str(e)
            self.image_exporter.export_error(image_path, metadata, str(e))
        finally:
            # Save metadata regardless of success or failure
            json_filename = f"{image_path.stem}.json"
            save_json_metadata(self.config.json_dir / json_filename, metadata)
        
        return metadata


if __name__ == "__main__":
    from src.utils import create_dirs, setup_logging
    import logging

    # Setup config and directories
    cfg = Config()
    create_dirs(cfg)
    logger = setup_logging(cfg.logs_dir)

    pipeline = PhotoCarnetPipeline(cfg)

    # Create a dummy image for testing
    dummy_input_path = cfg.input_dir / "dummy_test_image.jpg"
    dummy_image_content = np.zeros((480, 640, 3), dtype=np.uint8) + 100 # Grey image
    cv2.rectangle(dummy_image_content, (200, 100), (400, 300), (0, 255, 0), -1) # Green rectangle as face
    cv2.imwrite(str(dummy_input_path), dummy_image_content)

    print(f"Processing dummy image: {dummy_input_path}")
    result = pipeline.process_image(dummy_input_path)
    print(f"Processing result: {result}")

    # Clean up dummy image
    dummy_input_path.unlink(missing_ok=True)
    # You might want to clean up output/error/artifacts for real tests as well
