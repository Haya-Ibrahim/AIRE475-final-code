import time
import numpy as np
import cv2
from dataclasses import dataclass
from ultralytics import YOLO
from gpiozero import Motor
from picamera2 import Picamera2

# =========================================================
# SECTION 0: GLOBAL PARAMETERS & CONFIGURATION
# =========================================================

# --- Hardware Pins ---
MOTOR_L_FWD, MOTOR_L_BWD = 4, 14
MOTOR_R_FWD, MOTOR_R_BWD = 17, 27

# --- Camera & ROI ---
FRAME_W, FRAME_H = 640, 480
ROI_TOP = int(FRAME_H * 0.55)  # Focus on bottom 45% of image

# --- Lane Detection (HSV) ---
YELLOW_LO, YELLOW_HI = (15, 80, 80), (40, 255, 255)
WHITE_LO, WHITE_HI   = (0, 0, 180),  (179, 60, 255) 

# --- Control & PID Gains ---
LANE_WIDTH_PX = 260
BASE_SPEED    = 0.35
MAX_TURN      = 0.40

# Lane Keeping PID
KP_LANE, KD_LANE = 0.0040, 0.0015
# Obstacle Avoidance PID
KP_AVOID, KD_AVOID = 0.0060, 0.0020

# --- MIO & Object Logic ---
STOP_BOTTOMY     = int(FRAME_H * 0.88)
OBSTACLE_CLASSES = {"person", "bottle", "chair", "stop sign", "traffic cone", "cup"}


# =========================================================
# SECTION 1: HARDWARE & CONTROL CLASSES
# =========================================================

motor_left  = Motor(forward=MOTOR_L_FWD, backward=MOTOR_L_BWD)
motor_right = Motor(forward=MOTOR_R_FWD, backward=MOTOR_R_BWD)

def set_motor_speeds(left: float, right: float):
    """Safely sets speeds between -1 and 1."""
    left  = np.clip(left, -1.0, 1.0)
    right = np.clip(right, -1.0, 1.0)
    
    if left >= 0: motor_left.forward(left)
    else: motor_left.backward(-left)
        
    if right >= 0: motor_right.forward(right)
    else: motor_right.backward(-right)

class PDController:
    """Calculates motor adjustments based on error."""
    def __init__(self, kp, kd, out_clip): 
        self.kp, self.kd, self.out_clip = kp, kd, out_clip
        self.last_err, self.last_t = 0.0, time.time()

    def step(self, err):
        t = time.time()
        dt = max(t - self.last_t, 1e-3)
        derivative = (err - self.last_err) / dt
        output = self.kp * err + self.kd * derivative
        
        self.last_err, self.last_t = err, t
        return np.clip(output, -self.out_clip, self.out_clip)


# =========================================================
# SECTION 2: VISION PROCESSING (Lanes & Objects)
# =========================================================

def process_lanes(frame_bgr):
    """Filters image for yellow and white lane markings."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask_y = cv2.inRange(hsv, YELLOW_LO, YELLOW_HI)
    mask_w = cv2.inRange(hsv, WHITE_LO, WHITE_HI)
    
    mask_y[:ROI_TOP, :] = 0  # Apply ROI
    mask_w[:ROI_TOP, :] = 0
    
    lines_y = cv2.HoughLinesP(cv2.Canny(mask_y, 30, 100), 1, np.pi/180, 10, 10, 30)
    lines_w = cv2.HoughLinesP(cv2.Canny(mask_w, 30, 100), 1, np.pi/180, 10, 10, 30)
    return lines_y, lines_w

def get_right_lane_center(lines_y, lines_w, cx):
    """Calculates the center point of the lane based on visible lines."""
    # ... (Keep your logic here, just ensure it's indented under the function)
    # Returns (lane_center, x_left_boundary, x_right_boundary)
    pass 

def get_mio_in_lane(detections, xL, xR):
    """Identifies the closest object strictly between lane lines."""
    if not detections: return None
    
    in_lane = []
    for d in detections:
        obj_x = (d['bbox'][0] + d['bbox'][2]) / 2
        if xL < obj_x < xR:
            in_lane.append(d)
            
    return max(in_lane, key=lambda x: x['bbox'][3]) if in_lane else None


# =========================================================
# SECTION 3: THE MAIN BRAIN (Application Logic)
# =========================================================

def main():
    # --- Startup ---
    print("Initializing RPi System...")
    picam2 = Picamera2()
    picam2.start()
    model = YOLO("yolo11n.pt")
    
    lane_pd  = PDController(KP_LANE, KD_LANE, MAX_TURN)
    avoid_pd = PDController(KP_AVOID, KD_AVOID, MAX_TURN)
    
    print("ROBOT READY.")

    try:
        while True:
            # 1. Capture & Process Vision
            frame = picam2.capture_array()
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            # 2. Find Lanes
            lines_y, lines_w = process_lanes(frame_bgr)
            lane_center, xL, xR = get_right_lane_center(lines_y, lines_w, FRAME_W/2)

            # 3. Detect Objects
            results = model.predict(frame_bgr, verbose=False, conf=0.4)[0]
            
            # 4. Control Logic (The Decision Maker)
            speed, turn = 0.0, 0.0

            if lane_center is not None:
                # Calculate Steering
                error = (FRAME_W/2) - lane_center
                turn  = lane_pd.step(error)
                speed = BASE_SPEED
                
                # Check for MIO (Obstacle in Lane)
                # (Logic for stopping goes here)

            # 5. Actuate Motors
            set_motor_speeds(speed - turn, speed + turn)

            # 6. Show Video
            cv2.imshow("RPi Lane Assist", frame_bgr)
            if cv2.waitKey(1) == ord('q'): break

    except KeyboardInterrupt:
        print("Manual Stop.")
    finally:
        motor_left.stop(); motor_right.stop(); picam2.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
