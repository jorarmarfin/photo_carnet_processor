import cv2
import mediapipe as mp
import numpy as np
from typing import List, Dict, Any, Optional

class FaceDetector:
    def __init__(self, min_detection_confidence: float = 0.7):
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_detection = self.mp_face_detection.FaceDetection(min_detection_confidence=min_detection_confidence)
        self.face_mesh = self.mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=min_detection_confidence)

    def detect_faces(self, image: np.ndarray) -> List[Dict[str, Any]]:
        h, w, _ = image.shape
        results_detection = self.face_detection.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        faces_info = []

        if results_detection.detections:
            for detection in results_detection.detections:
                bboxC = detection.location_data.relative_bounding_box
                bbox = (
                    int(bboxC.xmin * w),
                    int(bboxC.ymin * h),
                    int(bboxC.width * w),
                    int(bboxC.height * h)
                )
                score = detection.score[0]

                # For landmarks, we use FaceMesh on the detected face region
                # Convert the image to RGB for MediaPipe Face Mesh
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results_mesh = self.face_mesh.process(rgb_image)
                
                landmarks = {}
                if results_mesh.multi_face_landmarks:
                    for face_landmarks in results_mesh.multi_face_landmarks:
                        # Extract key landmarks using specific indices from MediaPipe FaceMesh
                        # Landmark indices reference: https://github.com/google/mediapipe/blob/master/mediapipe/python/solutions/face_mesh_connections.py
                        # Right eye outer corner: 33, inner corner: 133
                        # Left eye outer corner: 362, inner corner: 263
                        # Nose tip: 1
                        # Forehead (top of face): 10
                        # Chin: 152

                        # Right eye center (approximate using outer corner index 33)
                        landmarks["right_eye"] = (int(face_landmarks.landmark[33].x * w),
                                                 int(face_landmarks.landmark[33].y * h))
                        # Left eye center (approximate using outer corner index 263)
                        landmarks["left_eye"] = (int(face_landmarks.landmark[263].x * w),
                                                int(face_landmarks.landmark[263].y * h))
                        # Nose tip
                        landmarks["nose_tip"] = (int(face_landmarks.landmark[1].x * w),
                                                int(face_landmarks.landmark[1].y * h))
                        # Forehead point (top of face)
                        landmarks["forehead"] = (int(face_landmarks.landmark[10].x * w),
                                                int(face_landmarks.landmark[10].y * h))
                        # Chin
                        landmarks["chin"] = (int(face_landmarks.landmark[152].x * w),
                                            int(face_landmarks.landmark[152].y * h))

                faces_info.append({"bbox": bbox, "score": score, "landmarks": landmarks})
        
        # Sort by size of bounding box to get the largest face first
        faces_info.sort(key=lambda x: x["bbox"][2] * x["bbox"][3], reverse=True)

        return faces_info


if __name__ == "__main__":
    # Example Usage
    detector = FaceDetector()
    # Create a dummy image (replace with a real image path for testing)
    dummy_image = np.zeros((480, 640, 3), dtype=np.uint8)
    # Draw a simple rectangle to simulate a face
    cv2.rectangle(dummy_image, (200, 100), (400, 300), (0, 255, 0), 2)

    # For a real test, load an image:
    # image_path = "path/to/your/image.jpg"
    # image = cv2.imread(image_path)
    # if image is None:
    #     print("Error: Could not load image.")
    # else:
    #     faces = detector.detect_faces(image)
    #     print(f"Detected faces: {faces}")

    # Using the dummy image for now
    faces = detector.detect_faces(dummy_image)
    print(f"Detected faces: {faces}")

    # To visualize, you'd typically draw on the image
    # For example, drawing bounding boxes and landmarks
    # for face in faces:
    #     x, y, w, h = face["bbox"]
    #     cv2.rectangle(dummy_image, (x, y), (x + w, y + h), (255, 0, 0), 2)
    #     for landmark_name, (lx, ly) in face["landmarks"].items():
    #         cv2.circle(dummy_image, (lx, ly), 2, (0, 0, 255), -1)
    # cv2.imshow("Detected Faces", dummy_image)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
