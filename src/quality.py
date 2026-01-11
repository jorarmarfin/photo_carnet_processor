import cv2
import numpy as np

class ImageQuality:
    @staticmethod
    def calculate_blur_score(image: np.ndarray) -> float:
        # Convert the image to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Compute the Laplacian of the image and then return the variance
        # The higher the variance, the less blurry the image
        return cv2.Laplacian(gray, cv2.CV_64F).var()

    # Placeholder for halo detection. This is a complex task and would require more advanced techniques.
    # For now, it returns a dummy value.
    @staticmethod
    def calculate_halo_score(image: np.ndarray, mask: np.ndarray) -> float:
        # A more robust implementation would analyze the transition region between subject and background
        # For example, by checking color differences or alpha gradient in a narrow band around the mask edge.
        return 0.0 # Dummy score


if __name__ == "__main__":
    # Example Usage
    # Create a sharp image
    sharp_image = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.putText(sharp_image, "Sharp", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Create a blurry image
    blurry_image = cv2.GaussianBlur(sharp_image, (25, 25), 0)

    quality_analyzer = ImageQuality()

    sharp_score = quality_analyzer.calculate_blur_score(sharp_image)
    blurry_score = quality_analyzer.calculate_blur_score(blurry_image)

    print(f"Sharp image blur score: {sharp_score}")
    print(f"Blurry image blur score: {blurry_score}")

    # Dummy halo score test
    dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
    dummy_mask = np.zeros((100, 100), dtype=np.uint8)
    halo_score = quality_analyzer.calculate_halo_score(dummy_image, dummy_mask)
    print(f"Dummy halo score: {halo_score}")
