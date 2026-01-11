import numpy as np
from PIL import Image
from rembg import remove, new_session
from typing import Tuple, Optional

class BackgroundSegmenter:
    def __init__(self):
        # Initialize rembg session. This can be resource intensive.
        # Consider lazy loading or managing session lifecycle.
        self.session = new_session()

    def remove_background(self, image: np.ndarray) -> Tuple[Optional[Image.Image], Optional[Image.Image]]:
        """
        Remove background from image using rembg.

        Args:
            image: numpy array in BGR format (from OpenCV) or RGB format

        Returns:
            Tuple of (PIL Image with transparent background, PIL Image alpha mask)
        """
        try:
            # Convert BGR (OpenCV) to RGB for PIL/rembg
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = image[:, :, ::-1]  # BGR to RGB
            else:
                image_rgb = image

            # Convert to PIL Image
            pil_image = Image.fromarray(image_rgb)

            # Remove background - rembg returns RGBA PIL Image
            output_rgba = remove(pil_image, session=self.session)

            # Ensure we have RGBA
            if output_rgba.mode != 'RGBA':
                output_rgba = output_rgba.convert('RGBA')

            # Extract alpha channel as mask
            alpha_mask = output_rgba.split()[3]

            return output_rgba, alpha_mask
        except Exception as e:
            print(f"Error during background removal: {e}")
            return None, None

    def compose_with_white_background(self, image_rgba: Image.Image, alpha_mask: Image.Image, output_size: Tuple[int, int]) -> Image.Image:
        """
        Compose the image with a white background.

        Args:
            image_rgba: PIL Image in RGBA format
            alpha_mask: PIL Image with alpha channel
            output_size: Tuple of (width, height)

        Returns:
            PIL Image with white background
        """
        # Create a white background image of the desired output size
        white_background = Image.new('RGB', output_size, (255, 255, 255))

        # Resize image and mask to output_size using high-quality resampling
        resized_image = image_rgba.resize(output_size, Image.Resampling.LANCZOS)

        # Ensure we have RGBA for compositing
        if resized_image.mode != 'RGBA':
            resized_image = resized_image.convert('RGBA')

        # Composite: paste the subject onto white background using alpha as mask
        white_background.paste(resized_image, (0, 0), resized_image)

        return white_background


if __name__ == "__main__":
    # Example Usage
    segmenter = BackgroundSegmenter()

    # Create a dummy image with a subject (e.g., a colored circle)
    dummy_image = np.full((400, 300, 3), (255, 0, 0), dtype=np.uint8)  # Blue background (BGR)

    # For a real test, load an image:
    # from PIL import Image
    # pil_img = Image.open("path/to/your/image.jpg")
    # image = np.array(pil_img)
    # processed_rgba, mask = segmenter.remove_background(image)
    # if processed_rgba is not None:
    #     final_image = segmenter.compose_with_white_background(processed_rgba, mask, (300, 400))
    #     final_image.save("segmented_output.jpg")
    #     print("Segmented image saved.")

    processed_rgba, mask = segmenter.remove_background(dummy_image)
    if processed_rgba is not None and mask is not None:
        final_image = segmenter.compose_with_white_background(processed_rgba, mask, (300, 400))
        final_image.save("segmented_dummy.jpg")
        print("Segmented dummy image saved to segmented_dummy.jpg")
    else:
        print("Failed to segment dummy image.")
