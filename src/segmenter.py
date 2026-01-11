import cv2
import numpy as np
from rembg import remove, new_session
from typing import Tuple, Optional

class BackgroundSegmenter:
    def __init__(self):
        # Initialize rembg session. This can be resource intensive.
        # Consider lazy loading or managing session lifecycle.
        self.session = new_session()

    def remove_background(self, image: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        # rembg expects RGBA output, so we need to convert back to BGR for OpenCV
        # and extract the alpha channel as mask.
        try:
            # Convert BGR to RGBA for rembg
            image_rgba = cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)
            output_rgba = remove(image_rgba, session=self.session)
            
            # Split into BGR and Alpha channels
            output_bgr = output_rgba[:, :, :3]  # BGR channels
            alpha_mask = output_rgba[:, :, 3]   # Alpha channel as mask

            # Refine mask (feathering, morphological operations)
            # Simple feathering: apply Gaussian blur to the mask
            alpha_mask_blurred = cv2.GaussianBlur(alpha_mask, (5, 5), 0) # Adjust kernel size as needed

            return output_bgr, alpha_mask_blurred
        except Exception as e:
            print(f"Error during background removal: {e}")
            return None, None

    def compose_with_white_background(self, image: np.ndarray, alpha_mask: np.ndarray, output_size: Tuple[int, int]) -> np.ndarray:
        # Create a white background image of the desired output size
        white_background = np.full((output_size[1], output_size[0], 3), 255, dtype=np.uint8)

        # Resize image and mask to output_size
        # Ensure image and mask are the same size before composing
        resized_image = cv2.resize(image, output_size, interpolation=cv2.INTER_AREA)
        resized_mask = cv2.resize(alpha_mask, output_size, interpolation=cv2.INTER_AREA)
        
        # Normalize mask to 0-1 range for blending
        alpha_normalized = resized_mask.astype(float) / 255.0
        alpha_normalized = cv2.cvtColor(alpha_normalized, cv2.COLOR_GRAY2BGR)

        # Compose: out = subject * mask + white * (1-mask)
        composed_image = (resized_image * alpha_normalized + white_background * (1 - alpha_normalized)).astype(np.uint8)

        return composed_image


if __name__ == "__main__":
    # Example Usage
    segmenter = BackgroundSegmenter()

    # Create a dummy image with a subject (e.g., a colored circle)
    dummy_image = np.full((400, 300, 3), (0, 0, 255), dtype=np.uint8) # Blue background
    cv2.circle(dummy_image, (150, 200), 100, (0, 255, 0), -1) # Green circle

    # For a real test, load an image:
    # image_path = "path/to/your/image.jpg"
    # image = cv2.imread(image_path)
    # if image is None:
    #     print("Error: Could not load image.")
    # else:
    #     processed_bgr, mask = segmenter.remove_background(image)
    #     if processed_bgr is not None:
    #         final_image = segmenter.compose_with_white_background(processed_bgr, mask, (300, 400))
    #         cv2.imwrite("segmented_dummy.jpg", final_image)
    #         print("Segmented image saved.")

    processed_bgr, mask = segmenter.remove_background(dummy_image)
    if processed_bgr is not None and mask is not None:
        final_image = segmenter.compose_with_white_background(processed_bgr, mask, (300, 400))
        cv2.imwrite("segmented_dummy.jpg", final_image)
        print("Segmented dummy image saved to segmented_dummy.jpg")
    else:
        print("Failed to segment dummy image.")
