import cv2
import mediapipe as mp
import numpy as np
mp_selfie_segmentation = mp.solutions.selfie_segmentation
segment = mp_selfie_segmentation.SelfieSegmentation(model_selection=1)
cap = cv2.VideoCapture(0)
bg_image_path = r"C:\Users\Shivaram\Downloads\download.jpeg"  # <-- change this to your image file
background = cv2.imread(bg_image_path)
print("Press 'q' to quit...")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    bg_resized = cv2.resize(background, (w, h))
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = segment.process(rgb_frame)
    mask = results.segmentation_mask
    condition = np.stack((mask,) * 3, axis=-1) > 0.5
    output = np.where(condition, frame, bg_resized)
    cv2.imshow("Virtual Background", output)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()