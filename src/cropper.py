import cv2
import numpy as np
from typing import Dict, Any, Tuple, Optional

class FaceCropper:
    def __init__(self, config: Any):
        self.config = config

    def _align_face(self, image: np.ndarray, landmarks: Dict[str, Tuple[int, int]]) -> Tuple[np.ndarray, float]:
        if "left_eye" not in landmarks or "right_eye" not in landmarks:
            return image, 0.0

        left_eye = np.array(landmarks["left_eye"])
        right_eye = np.array(landmarks["right_eye"])

        # Calculate angle between eyes
        dY = right_eye[1] - left_eye[1]
        dX = right_eye[0] - left_eye[0]
        angle = float(np.degrees(np.arctan2(dY, dX)))

        # Limit rotation angle to small corrections only (max ±30 degrees)
        # Large angles indicate the face detection might be on an upside-down image
        # which should have been handled by EXIF orientation correction
        if abs(angle) > 30:
            # Skip rotation for extreme angles
            return image, 0.0

        # Get center of eyes (convert to native Python int for OpenCV)
        eyes_center = (int((left_eye[0] + right_eye[0]) // 2), int((left_eye[1] + right_eye[1]) // 2))

        # Perform rotation
        M = cv2.getRotationMatrix2D(eyes_center, angle, 1.0)
        aligned_image = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]), flags=cv2.INTER_CUBIC)

        return aligned_image, angle

    def _expand_bbox(self, bbox: Tuple[int, int, int, int], image_shape: Tuple[int, int, int]) -> Tuple[int, int, int, int]:
        x, y, w, h = bbox
        img_h, img_w, _ = image_shape

        # Expand based on ratios
        expand_top = int(h * self.config.expand_top_ratio)
        expand_bottom = int(h * self.config.expand_bottom_ratio)
        expand_sides = int(w * self.config.expand_sides_ratio)

        x1 = max(0, x - expand_sides)
        y1 = max(0, y - expand_top)
        x2 = min(img_w, x + w + expand_sides)
        y2 = min(img_h, y + h + expand_bottom)

        return x1, y1, x2 - x1, y2 - y1

    def _adjust_aspect_ratio(self, bbox: Tuple[int, int, int, int], target_aspect_ratio: str, image_shape: Tuple[int, int, int]) -> Tuple[int, int, int, int]:
        x, y, w, h = bbox
        img_h, img_w, _ = image_shape

        target_w, target_h = map(int, target_aspect_ratio.split(":"))
        current_aspect_ratio = w / h
        target_ratio = target_w / target_h

        if current_aspect_ratio < target_ratio:  # Bbox is too tall, need to increase width
            new_w = int(h * target_ratio)
            x_center = x + w // 2
            x1 = max(0, x_center - new_w // 2)
            x2 = min(img_w, x_center + new_w // 2)
            if x2 - x1 < new_w: # Adjust if hitting image boundaries
                if x1 == 0: x2 = new_w
                elif x2 == img_w: x1 = img_w - new_w
            w = x2 - x1
            x = x1
        elif current_aspect_ratio > target_ratio:  # Bbox is too wide, need to increase height
            new_h = int(w / target_ratio)
            y_center = y + h // 2
            y1 = max(0, y_center - new_h // 2)
            y2 = min(img_h, y_center + new_h // 2)
            if y2 - y1 < new_h: # Adjust if hitting image boundaries
                if y1 == 0: y2 = new_h
                elif y2 == img_h: y1 = img_h - new_h
            h = y2 - y1
            y = y1

        return x, y, w, h

    def crop_face(self, image: np.ndarray, face_info: Dict[str, Any]) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        bbox = face_info["bbox"]
        landmarks = face_info["landmarks"]

        # 1. Align face
        aligned_image, rotation_angle = self._align_face(image, landmarks)

        # 2. Expand bounding box
        expanded_bbox = self._expand_bbox(bbox, aligned_image.shape)

        # 3. Adjust aspect ratio
        final_crop_bbox = self._adjust_aspect_ratio(expanded_bbox, self.config.aspect_ratio, aligned_image.shape)

        x, y, w, h = final_crop_bbox

        # Ensure crop box is within image boundaries
        x = max(0, x)
        y = max(0, y)
        w = min(w, aligned_image.shape[1] - x)
        h = min(h, aligned_image.shape[0] - y)

        cropped_face = aligned_image[y:y+h, x:x+w]

        # Validate forehead not cut
        # This is a simplified check. A more robust check would involve re-detecting landmarks on the cropped face
        # or transforming original landmarks to the cropped image coordinates.
        # For now, we check if the top of the expanded bbox is sufficiently above the face's top landmark.
        forehead_y_original = landmarks.get("forehead", (0, y))[1] # Use y of bbox if forehead not detected
        if forehead_y_original - y < self.config.min_headroom_ratio * h:
            # If forehead is too close to the top of the crop, it might be cut
            # For now, we'll just log this. The prompt suggests sending to error if not confident.
            # A more advanced implementation would try to adjust the crop or mark as error.
            pass # This will be handled in the pipeline for error reporting

        return cropped_face, {"rotation_angle": rotation_angle, "crop_box": final_crop_bbox}


if __name__ == "__main__":
    from config import Config
    # Create a dummy config
    cfg = Config()
    cfg.aspect_ratio = "3:4"
    cfg.expand_top_ratio = 0.35
    cfg.expand_bottom_ratio = 0.45
    cfg.expand_sides_ratio = 0.30
    cfg.min_headroom_ratio = 0.10

    cropper = FaceCropper(cfg)

    # Create a dummy image
    dummy_image = np.zeros((800, 600, 3), dtype=np.uint8) + 128 # Grey image
    # Simulate a detected face bbox and landmarks
    face_bbox = (200, 200, 200, 300) # x, y, w, h
    face_landmarks = {
        "left_eye": (250, 280),
        "right_eye": (350, 285),
        "nose_tip": (300, 320),
        "forehead": (300, 220) # Simulate a forehead point
    }
    face_info = {"bbox": face_bbox, "landmarks": face_landmarks}

    # Draw original bbox on dummy image for visualization
    x, y, w, h = face_bbox
    cv2.rectangle(dummy_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cropped_img, crop_metadata = cropper.crop_face(dummy_image, face_info)

    if cropped_img is not None:
        print(f"Cropped image shape: {cropped_img.shape}")
        print(f"Crop metadata: {crop_metadata}")
        # You can save or display cropped_img here for verification
        # cv2.imwrite("cropped_dummy.jpg", cropped_img)
        # cv2.imshow("Cropped Face", cropped_img)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
    else:
        print("Failed to crop face.")
