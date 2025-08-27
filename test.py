import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import math

class VirtualMouse:
    def __init__(self):
        
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,

            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        
        self.screen_width, self.screen_height = pyautogui.size()
        
        
        self.cam_width = 640
        self.cam_height = 480
        
        
        self.smoothening = 7
        self.prev_x, self.prev_y = 0, 0
        self.curr_x, self.curr_y = 0, 0
        
        
        self.click_threshold = 40
        self.click_cooldown = 0.3
        self.last_click_time = 0
        
        
        self.clicking = False
        self.dragging = False
        
        
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0
        
    def get_distance(self, p1, p2):
        """Calculate Euclidean distance between two points"""
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    
    def is_finger_up(self, landmarks, finger_tips, finger_pips):
        """Check if specific fingers are up"""
        fingers_up = []
        
        
        if landmarks[finger_tips[0]][0] > landmarks[finger_tips[0] - 1][0]:
            fingers_up.append(1)
        else:
            fingers_up.append(0)
            
        
        for i in range(1, 5):
            if landmarks[finger_tips[i]][1] < landmarks[finger_pips[i]][1]:
                fingers_up.append(1)
            else:
                fingers_up.append(0)
                
        return fingers_up
    
    def detect_gesture(self, landmarks):
        """Detect hand gestures based on landmark positions"""
        
        finger_tips = [4, 8, 12, 16, 20]
        finger_pips = [3, 6, 10, 14, 18]
        
        fingers_up = self.is_finger_up(landmarks, finger_tips, finger_pips)
        
        
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_tip = landmarks[12]
        
        
        thumb_index_dist = self.get_distance(thumb_tip, index_tip)
        index_middle_dist = self.get_distance(index_tip, middle_tip)
        
        gesture = "unknown"
        
        
        if fingers_up == [0, 1, 0, 0, 0]:
            gesture = "move"
        elif fingers_up == [1, 1, 0, 0, 0] and thumb_index_dist < self.click_threshold:
            gesture = "click"
        elif fingers_up == [0, 1, 1, 0, 0]:
            gesture = "scroll"
        elif fingers_up == [1, 1, 1, 0, 0]:
            gesture = "drag"
        elif sum(fingers_up) >= 4:
            gesture = "stop"
            
        return gesture, thumb_index_dist, index_middle_dist
    
    def smooth_coordinates(self, x, y):
        """Apply smoothing to cursor movement"""
        self.curr_x = self.prev_x + (x - self.prev_x) / self.smoothening
        self.curr_y = self.prev_y + (y - self.prev_y) / self.smoothening
        
        self.prev_x, self.prev_y = self.curr_x, self.curr_y
        
        return int(self.curr_x), int(self.curr_y)
    
    def convert_coordinates(self, x, y):
        """Convert camera coordinates to screen coordinates"""
        
        screen_x = np.interp(x, [100, self.cam_width - 100], [0, self.screen_width])
        screen_y = np.interp(y, [100, self.cam_height - 100], [0, self.screen_height])
        
        return int(screen_x), int(screen_y)
    
    def draw_landmarks_and_info(self, img, landmarks, gesture, distances):
        """Draw hand landmarks and gesture information on the image"""
        
        if landmarks:
            
            h, w, c = img.shape
            landmarks_px = []
            for lm in landmarks:
                x, y = int(lm[0] * w), int(lm[1] * h)
                landmarks_px.append([x, y])
                cv2.circle(img, (x, y), 5, (255, 0, 255), -1)
            
            
            connections = self.mp_hands.HAND_CONNECTIONS
            for connection in connections:
                start_idx, end_idx = connection
                start_pos = landmarks_px[start_idx]
                end_pos = landmarks_px[end_idx]
                cv2.line(img, tuple(start_pos), tuple(end_pos), (0, 255, 0), 2)
            
            
            index_tip = landmarks_px[8]
            cv2.circle(img, tuple(index_tip), 10, (0, 255, 255), -1)
            
            
            cv2.putText(img, f"Gesture: {gesture}", (10, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            if distances:
                thumb_index_dist, index_middle_dist = distances
                cv2.putText(img, f"Thumb-Index: {int(thumb_index_dist)}", (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(img, f"Index-Middle: {int(index_middle_dist)}", (10, 120), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    def run(self):
        """Main execution loop"""
        cap = cv2.VideoCapture(0)
        cap.set(3, self.cam_width)
        cap.set(4, self.cam_height)
        
        print("Virtual Mouse Started!")
        print("Gestures:")
        print("- Index finger up: Move cursor")
        print("- Thumb + Index close: Left click")
        print("- Index + Middle up: Scroll mode")
        print("- Thumb + Index + Middle: Drag mode")
        print("- All fingers up: Stop/Pause")
        
        
        prev_scroll_y = 0
        
        while True:
            success, img = cap.read()
            if not success:
                print("Failed to read from camera")
                break
                
            
            img = cv2.flip(img, 1)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            
            results = self.hands.process(img_rgb)
            
            gesture = "none"
            distances = None
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    
                    landmarks = []
                    for lm in hand_landmarks.landmark:
                        landmarks.append([lm.x, lm.y])
                    
                    
                    gesture, thumb_index_dist, index_middle_dist = self.detect_gesture(landmarks)
                    distances = (thumb_index_dist, index_middle_dist)
                    
                    
                    index_tip = landmarks[8]
                    x = int(index_tip[0] * self.cam_width)
                    y = int(index_tip[1] * self.cam_height)
                    
                    
                    screen_x, screen_y = self.convert_coordinates(x, y)
                    
                    
                    current_time = time.time()
                    
                    if gesture == "move":
                        
                        smooth_x, smooth_y = self.smooth_coordinates(screen_x, screen_y)
                        pyautogui.moveTo(smooth_x, smooth_y)
                        self.clicking = False
                        self.dragging = False
                        
                    elif gesture == "click" and not self.clicking:
                        
                        if current_time - self.last_click_time > self.click_cooldown:
                            pyautogui.click()
                            self.last_click_time = current_time
                            self.clicking = True
                            print("Left Click!")
                    
                    elif gesture == "scroll":
                        
                        smooth_x, smooth_y = self.smooth_coordinates(screen_x, screen_y)
                        if prev_scroll_y != 0:
                            scroll_delta = (prev_scroll_y - smooth_y) // 10
                            if abs(scroll_delta) > 0:
                                pyautogui.scroll(scroll_delta)
                        prev_scroll_y = smooth_y
                        self.clicking = False
                        
                    elif gesture == "drag":
                        
                        smooth_x, smooth_y = self.smooth_coordinates(screen_x, screen_y)
                        if not self.dragging:
                            pyautogui.mouseDown()
                            self.dragging = True
                            print("Drag Start!")
                        pyautogui.moveTo(smooth_x, smooth_y)
                        
                    elif gesture == "stop":
                        
                        if self.dragging:
                            pyautogui.mouseUp()
                            self.dragging = False
                            print("Drag End!")
                        self.clicking = False
                        prev_scroll_y = 0
                    
                    
                    self.draw_landmarks_and_info(img, landmarks, gesture, distances)
            
            else:
                
                if self.dragging:
                    pyautogui.mouseUp()
                    self.dragging = False
                    print("Drag End - Hand Lost!")
                
                cv2.putText(img, "No Hand Detected", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            
            cv2.imshow("Virtual Mouse", img)
            
            
            if cv2.waitKey(1) & 0xFF == ord('a'):
                break
        
        
        if self.dragging:
            pyautogui.mouseUp()
        cap.release()
        cv2.destroyAllWindows()
        print("Virtual Mouse Stopped!")

if __name__ == "__main__":
    try:
        virtual_mouse = VirtualMouse()
        virtual_mouse.run()
    except KeyboardInterrupt:
        print("\nProgram interrupted by user")
    except Exception as e:
        print(f"An error occurred: {e}")