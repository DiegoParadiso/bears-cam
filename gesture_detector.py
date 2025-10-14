import cv2
import mediapipe as mp
import numpy as np
from datetime import datetime, timedelta

class GestureDetector:
    def __init__(self):
        # setup mediapipe stuff
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils

        # init detectors with decent confidence
        self.face_detection = self.mp_face_detection.FaceDetection(min_detection_confidence=0.5)
        self.face_mesh = self.mp_face_mesh.FaceMesh(min_detection_confidence=0.5,
                                                      min_tracking_confidence=0.5)
        self.hands = self.mp_hands.Hands(min_detection_confidence=0.5,
                                          min_tracking_confidence=0.5)

        # load bear images
        self.images = {
            'face_visible': cv2.imread('images/bear_face.jpeg'),
            'face_covered': cv2.imread('images/no_bear.jpeg'),
            'tongue_out': cv2.imread('images/bear_face.jpeg'),  # just use bear_face for now
            'waving': cv2.imread('images/hello_bear.jpg')
        }

        # check if images actually loaded
        for key, img in self.images.items():
            if img is None:
                print(f"Warning: couldn't load {key}")
                self.images[key] = self.create_placeholder_image(f'{key}', (100, 100, 100))

        # keep track of current gesture to avoid flickering
        self.current_gesture = 'none'
        self.gesture_start_time = datetime.now()
        self.gesture_cooldown = timedelta(seconds=5.0)  # wait 5 sec before changing gestures

    def create_placeholder_image(self, text, color, size=(300, 300)):
        """Create a colored placeholder image with text"""
        img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        img[:] = color

        # Add text
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(text, font, 1, 2)[0]
        text_x = (size[0] - text_size[0]) // 2
        text_y = (size[1] + text_size[1]) // 2
        cv2.putText(img, text, (text_x, text_y), font, 1, (255, 255, 255), 2)

        return img

    def detect_tongue(self, face_landmarks, image_shape):
        # not using this right now but keeping it for later
        h, w = image_shape[:2]

        upper_lip = face_landmarks.landmark[13]
        lower_lip = face_landmarks.landmark[14]

        upper_y = upper_lip.y * h
        lower_y = lower_lip.y * h
        mouth_opening = abs(lower_y - upper_y)

        # mouth needs to be pretty open
        return mouth_opening > h * 0.03

    def detect_waving(self, hand_landmarks, face_landmarks, image_shape):
        h, w = image_shape[:2]

        wrist = hand_landmarks.landmark[self.mp_hands.HandLandmark.WRIST]
        middle_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP]

        # get face position
        nose = face_landmarks.landmark[1]
        nose_x, nose_y = nose.x * w, nose.y * h

        # get hand position
        hand_x = middle_tip.x * w
        hand_y = middle_tip.y * h

        # calculate how far hand is from face
        distance_to_face = np.sqrt((hand_x - nose_x)**2 + (hand_y - nose_y)**2)

        wrist_y = wrist.y * h
        finger_y = middle_tip.y * h

        # hand needs to be raised up
        is_raised = (wrist_y - finger_y) > h * 0.12

        # and in upper part of screen
        in_upper_half = middle_tip.y < 0.65

        # important: hand can't be too close to face or it thinks you're covering it
        far_from_face = distance_to_face > w * 0.22

        return is_raised and in_upper_half and far_from_face

    def detect_face_covered(self, face_landmarks, hand_landmarks_list, image_shape):
        if not hand_landmarks_list:
            return False

        h, w = image_shape[:2]

        nose = face_landmarks.landmark[1]
        nose_x, nose_y = nose.x * w, nose.y * h

        # get average face center for better accuracy
        x_coords = [landmark.x * w for landmark in face_landmarks.landmark]
        y_coords = [landmark.y * h for landmark in face_landmarks.landmark]
        face_center_x = sum(x_coords) / len(x_coords)
        face_center_y = sum(y_coords) / len(y_coords)

        # check each detected hand
        for hand_landmarks in hand_landmarks_list:
            # look at multiple hand points - palm, wrist, fingers
            hand_points = [
                hand_landmarks.landmark[self.mp_hands.HandLandmark.MIDDLE_FINGER_MCP],
                hand_landmarks.landmark[self.mp_hands.HandLandmark.WRIST],
                hand_landmarks.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP],
                hand_landmarks.landmark[self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP],
                hand_landmarks.landmark[self.mp_hands.HandLandmark.RING_FINGER_TIP],
            ]

            close_points = 0
            for point in hand_points:
                point_x, point_y = point.x * w, point.y * h
                distance = np.sqrt((point_x - face_center_x)**2 + (point_y - face_center_y)**2)

                # needs to be really close to count
                if distance < w * 0.15:
                    close_points += 1

            # at least 3 hand parts need to be near face
            if close_points >= 3:
                return True

        return False

    def draw_face_box(self, frame, face_landmarks):
        h, w = frame.shape[:2]

        # find face boundaries
        x_coords = [landmark.x * w for landmark in face_landmarks.landmark]
        y_coords = [landmark.y * h for landmark in face_landmarks.landmark]

        # add some padding
        x_min = int(min(x_coords)) - 20
        y_min = int(min(y_coords)) - 20
        x_max = int(max(x_coords)) + 20
        y_max = int(max(y_coords)) + 20

        # make sure we don't go outside the frame
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(w, x_max)
        y_max = min(h, y_max)

        # draw corner brackets (looks cooler than full box)
        bracket_len = 30
        thick = 3
        color = (0, 255, 0)

        # top left
        cv2.line(frame, (x_min, y_min), (x_min + bracket_len, y_min), color, thick)
        cv2.line(frame, (x_min, y_min), (x_min, y_min + bracket_len), color, thick)

        # top right
        cv2.line(frame, (x_max, y_min), (x_max - bracket_len, y_min), color, thick)
        cv2.line(frame, (x_max, y_min), (x_max, y_min + bracket_len), color, thick)

        # bottom left
        cv2.line(frame, (x_min, y_max), (x_min + bracket_len, y_max), color, thick)
        cv2.line(frame, (x_min, y_max), (x_min, y_max - bracket_len), color, thick)

        # bottom right
        cv2.line(frame, (x_max, y_max), (x_max - bracket_len, y_max), color, thick)
        cv2.line(frame, (x_max, y_max), (x_max, y_max - bracket_len), color, thick)

    def draw_hand_landmarks(self, frame, hand_landmarks):
        h, w = frame.shape[:2]

        # draw lines connecting hand points
        connections = self.mp_hands.HAND_CONNECTIONS
        for connection in connections:
            start_idx = connection[0]
            end_idx = connection[1]

            start_landmark = hand_landmarks.landmark[start_idx]
            end_landmark = hand_landmarks.landmark[end_idx]

            start_point = (int(start_landmark.x * w), int(start_landmark.y * h))
            end_point = (int(end_landmark.x * w), int(end_landmark.y * h))

            cv2.line(frame, start_point, end_point, (255, 0, 0), 2)

        # draw dots on each hand point
        for landmark in hand_landmarks.landmark:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(frame, (x, y), 5, (0, 255, 255), -1)

    def process_frame(self, frame):
        # mediapipe needs RGB instead of BGR
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # run all the detectors
        face_results = self.face_detection.process(rgb_frame)
        face_mesh_results = self.face_mesh.process(rgb_frame)
        hand_results = self.hands.process(rgb_frame)

        gesture = 'none'
        # store some technical data for display
        tech_data = {
            'face_detected': False,
            'face_center': (0, 0),
            'hands_detected': 0,
            'hand_distance': 0.0,
            'mouth_opening': 0.0,
            'hand_height': 0.0,
            'confidence': 0.0
        }

        h, w = frame.shape[:2]

        # check if we found a face
        if face_mesh_results.multi_face_landmarks:
            face_landmarks = face_mesh_results.multi_face_landmarks[0]
            tech_data['face_detected'] = True

            # calc face center from all landmarks
            x_coords = [landmark.x * w for landmark in face_landmarks.landmark]
            y_coords = [landmark.y * h for landmark in face_landmarks.landmark]
            face_center_x = int(sum(x_coords) / len(x_coords))
            face_center_y = int(sum(y_coords) / len(y_coords))
            tech_data['face_center'] = (face_center_x, face_center_y)

            # get mouth opening distance
            upper_lip = face_landmarks.landmark[13]
            lower_lip = face_landmarks.landmark[14]
            mouth_opening = abs((lower_lip.y - upper_lip.y) * h)
            tech_data['mouth_opening'] = mouth_opening

            # draw the brackets around face
            self.draw_face_box(frame, face_landmarks)

            # see if hands are detected
            hand_landmarks_list = hand_results.multi_hand_landmarks if hand_results.multi_hand_landmarks else []
            tech_data['hands_detected'] = len(hand_landmarks_list)

            # draw hand skeleton if we see hands
            if hand_landmarks_list:
                for hand_landmarks in hand_landmarks_list:
                    self.draw_hand_landmarks(frame, hand_landmarks)

                    # calc distance from hand to face
                    middle_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
                    hand_x = middle_tip.x * w
                    hand_y = middle_tip.y * h
                    distance = np.sqrt((hand_x - face_center_x)**2 + (hand_y - face_center_y)**2)
                    tech_data['hand_distance'] = distance

                    # how high is the hand raised
                    wrist = hand_landmarks.landmark[self.mp_hands.HandLandmark.WRIST]
                    hand_height = abs((wrist.y - middle_tip.y) * h)
                    tech_data['hand_height'] = hand_height

            # check gestures in order of priority
            # first check if covering face (most important)
            if self.detect_face_covered(face_landmarks, hand_landmarks_list, frame.shape):
                gesture = 'face_covered'
                tech_data['confidence'] = 0.95
            # then check if waving
            elif hand_landmarks_list:
                for hand_landmarks in hand_landmarks_list:
                    if self.detect_waving(hand_landmarks, face_landmarks, frame.shape):
                        gesture = 'waving'
                        tech_data['confidence'] = 0.88
                        break
                # if hand visible but not waving or covering, just normal face
                if gesture == 'none':
                    gesture = 'face_visible'
                    tech_data['confidence'] = 0.75
            # otherwise just show normal face
            else:
                gesture = 'face_visible'
                tech_data['confidence'] = 0.92

        # only update gesture if cooldown passed (prevents flickering)
        if gesture != self.current_gesture:
            now = datetime.now()
            if now - self.gesture_start_time > self.gesture_cooldown:
                self.current_gesture = gesture
                self.gesture_start_time = now

        return gesture, frame, tech_data

    def run(self):
        cap = cv2.VideoCapture(0)

        print("Starting gesture detector...")
        print("Gestures:")
        print("- Show your face = bear_face")
        print("- Cover face = no_bear")
        print("- Wave = hello_bear")
        print("\nPress 'q' to quit")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)

            # Process frame
            gesture, processed_frame, tech_data = self.process_frame(frame)

            # Get dimensions for vertical layout
            h, w = processed_frame.shape[:2]

            # Create vertical layout canvas (camera on top, gesture image below)
            split_screen = np.zeros((h * 2, w, 3), dtype=np.uint8)

            # Top: processed camera feed with face box and hand landmarks
            split_screen[:h, :] = processed_frame

            # Draw technical information overlay (LEFT SIDE)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.3
            thickness = 3
            line_height = 50
            y_offset = 90

            # Technical data overlay
            cv2.putText(split_screen, f"[FACE] Detected: {tech_data['face_detected']}",
                       (10, y_offset), font, font_scale, (0, 255, 0), thickness)
            y_offset += line_height

            if tech_data['face_detected']:
                cv2.putText(split_screen, f"[FACE] Center: {tech_data['face_center']}",
                           (10, y_offset), font, font_scale, (0, 255, 0), thickness)
                y_offset += line_height

                cv2.putText(split_screen, f"[FACE] Mouth: {tech_data['mouth_opening']:.2f}px",
                           (10, y_offset), font, font_scale, (0, 255, 0), thickness)
                y_offset += line_height

            cv2.putText(split_screen, f"[HAND] Count: {tech_data['hands_detected']}",
                       (10, y_offset), font, font_scale, (0, 255, 255), thickness)
            y_offset += line_height

            if tech_data['hands_detected'] > 0:
                cv2.putText(split_screen, f"[HAND] Distance: {tech_data['hand_distance']:.2f}px",
                           (10, y_offset), font, font_scale, (0, 255, 255), thickness)
                y_offset += line_height

                cv2.putText(split_screen, f"[HAND] Height: {tech_data['hand_height']:.2f}px",
                           (10, y_offset), font, font_scale, (0, 255, 255), thickness)
                y_offset += line_height

            cv2.putText(split_screen, f"[GEST] Type: {gesture.upper()}",
                       (10, y_offset), font, font_scale, (255, 0, 255), thickness)
            y_offset += line_height

            cv2.putText(split_screen, f"[GEST] Confidence: {tech_data['confidence']:.2%}",
                       (10, y_offset), font, font_scale, (255, 0, 255), thickness)

            # BIG "DETECTED" text on RIGHT SIDE
            detected_font_scale = 3.2
            detected_thickness = 6
            detected_text = gesture.upper().replace('_', ' ')

            # Calculate text size to position it on the right
            text_size = cv2.getTextSize(detected_text, font, detected_font_scale, detected_thickness)[0]
            text_x = w - text_size[0] - 20
            text_y = 100

            # Determine color based on gesture
            if gesture == 'waving':
                detected_color = (0, 255, 255)  # Yellow
            elif gesture == 'face_covered':
                detected_color = (0, 0, 255)    # Red
            elif gesture == 'face_visible':
                detected_color = (0, 255, 0)    # Green
            elif gesture == 'tongue_out':
                detected_color = (255, 0, 255)  # Magenta
            else:
                detected_color = (128, 128, 128)  # Gray

            cv2.putText(split_screen, detected_text, (text_x, text_y),
                       font, detected_font_scale, detected_color, detected_thickness)

            # Bottom: gesture image (resized to match camera width)
            if gesture in self.images:
                gesture_img = self.images[gesture]
                # Resize gesture image to match camera width
                gesture_img_resized = cv2.resize(gesture_img, (w, h))
                split_screen[h:, :] = gesture_img_resized
            else:
                # No gesture detected - show no_bear image
                if self.images['face_covered'] is not None:
                    no_gesture_img = cv2.resize(self.images['face_covered'], (w, h))
                    split_screen[h:, :] = no_gesture_img
                else:
                    # Fallback to black screen with text if image not loaded
                    no_gesture_img = np.zeros((h, w, 3), dtype=np.uint8)
                    text = "No Face Detected"
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    text_size = cv2.getTextSize(text, font, 1, 2)[0]
                    text_x = (w - text_size[0]) // 2
                    text_y = (h + text_size[1]) // 2
                    cv2.putText(no_gesture_img, text, (text_x, text_y), font, 1, (255, 255, 255), 2)
                    split_screen[h:, :] = no_gesture_img

            # Add labels
            cv2.putText(split_screen, "Camera Feed", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(split_screen, "Detected Gesture", (10, h + 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Display vertical split screen
            cv2.imshow('Gesture Detector - Vertical View', split_screen)

            # Break on 'q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = GestureDetector()
    detector.run()
