# Libraries
import os
import sys
import socket
import numpy as np
import torch
import cv2
from PIL import Image
from torchvision import transforms
import time
import signal
from torchvision.models import ResNet50_Weights

# PointingNet
from PointingNet.EranModel_6.RealTime_6 import retrieve_models, pde
from PointingNet.EranModel_6.Seg_model_Lisa import FPN
import PointingNet.EranModel_6.Seg_util_Lisa
from PointingNet.EranModel_6.Model import CNN

# URGR
from LongRange_Eden.New_RealTime_Class import retrieve_SR_models, retrieve_class_models, zoom_in, realtime_gesture_class
from LongRange_Eden.Hourglass.Hourglass_SR import Hourglass

# Logging
from pager_logger import PaGeRLogger

# MAVLink
sys.path.insert(0, '/home/the77lab/jen_meng_2025/Model/joystick_exc_MAV')
from joystick_teleop_mavlink import create_excavator_command
try:
    from pymavlink.dialects.v20 import excavator as mavlink_module
except ImportError:
    from pymavlink.dialects.v20 import common as mavlink_module



# ==================================
# PERCEPTION: PAGER
# ==================================

def pager(device, frame, p_models, u_SR_models, u_class_models):
    '''
    PERCEPTION: Runs PaGeR.
    '''
    # Set up models for PointingNet
    main_model, main_model_transform, midas_model, mask_model, seg_transforms, midas_transform = p_models

    # Set up models for URGR
    net, output_layers, SR_transform, SR_model = u_SR_models
    model_class, transform_class = u_class_models

    # PointingNet
    p_result, p_frame = pde(frame, main_model, main_model_transform,
                            midas_model, mask_model, seg_transforms,
                            midas_transform, device)
    
    # Super Resolution - crop current frame for long distances
    frame_sr, bbox = zoom_in(net, output_layers, SR_transform, SR_model, frame, device)

    # URGR
    u_frame = cv2.cvtColor(np.array(frame_sr), cv2.COLOR_RGB2BGR)
    gesture_name, gesture_conf = realtime_gesture_class(device, frame_sr, model_class, transform_class)

    return [p_result, gesture_name, gesture_conf, p_frame, u_frame, np.array(frame_sr), bbox]


# ==================================
# COMMAND: PAGER -> ROBOT CONTROLS
# ==================================

def build_A_rc(cam_offset, cam_pitch_deg=0.0, cam_yaw_deg=0.0):
    """
    Build the homogeneous transform A_{r,c} that maps points from
    camera frame C into robot frame R.

    Camera frame convention (standard RGB/OpenCV camera):
        Z  forward (into scene)
        X  right
        Y  down

    Robot frame convention:
        X  forward
        Y  left
        Z  up
    """
    # Axis-alignment: PointingNet frame: xc=forward(depth), yc=right, zc=up
    # → Robot frame: X=forward, Y=left, Z=up
    # NOTE: PN's position output p_x has an inverted sign (p_x ≈ −depth), but the
    # direction formula x̂^C = [cos(γ)cos(β), sin(γ)cos(β), −sin(β)] is sign-correct.
    # The p_x sign flip is handled explicitly in pager_to_command, not here.
    R_align = np.array([
        [ 1,  0,  0],   # PN xc (fwd) → Robot X (fwd)
        [ 0, -1,  0],   # PN yc (right) → Robot -Y (= left)
        [ 0,  0,  -1],   # maps PN zc → −Z_robot
    ])

    # Camera pitch (rotation about robot Y-axis, positive = looking down)
    p = np.radians(cam_pitch_deg)
    R_pitch = np.array([
        [ np.cos(p), 0, np.sin(p)],
        [ 0,         1, 0        ],
        [-np.sin(p), 0, np.cos(p)],
    ])

    # Camera yaw (rotation about robot Z-axis)
    y = np.radians(cam_yaw_deg)
    R_yaw = np.array([
        [ np.cos(y), -np.sin(y), 0],
        [ np.sin(y),  np.cos(y), 0],
        [ 0,          0,         1],
    ])

    A = np.eye(4)
    A[:3, :3] = R_yaw @ R_pitch @ R_align
    A[:3,  3] = cam_offset
    return A


def pager_to_command(p_result, A_rc, ground_z=0.0, wCab=0.0, min_distance=0.05):
    """
    CONTROL: Rotates the cab to face the ground point the user is pointing at.
    The robot itself stays stationary — only the cab yaws.

    Tread convention: stick = left tread, bucket = right tread, values in [-1, 1].
    Cab convention: positive = rotate right, negative = rotate left, values in [-1, 1].
    """
    cab, boom, stick, bucket, pump = 0.0, 0.0, 0.0, 0.0, 1.0
    p_x, p_y, p_z, p_pitch, p_yaw = p_result

    # Unit pointing vector x̂^C from PointingNet pitch (β) and yaw (γ)
    # p_pitch is negative when pointing below horizontal (sign already correct).
    beta  = np.radians(p_pitch)
    gamma = np.radians(p_yaw)
    x_hat_C = np.array([
        -np.cos(gamma) * np.cos(beta),   # toward camera ✓
        np.sin(gamma) * np.cos(beta),   # yaw: + = user's left ✓
        -np.sin(beta)                 # pitch: - = downward ✓
    ])


    # Transform p^C and x̂^C into robot frame R
    # PN outputs p_x with an inverted sign (negative depth), so negate it here.
    R_mat  = A_rc[:3, :3]
    t      = A_rc[:3,  3]
    p_R    = R_mat @ np.array([-p_x, p_y, p_z]) + t
    xhat_R = R_mat @ x_hat_C

    # Ray-cast to ground plane: p_R[2] + s * xhat_R[2] = ground_z
    print(f"DEBUG ray: xhat_R={xhat_R.round(3)}  p_R[2]={p_R[2]:.3f}", end="")
    if abs(xhat_R[2]) < 1e-6:
        print("  → horiz, skip")
        return cab, boom, stick, bucket, pump, None
    
    if p_pitch > -3.0:
        print(f"  pitch={p_pitch:.1f}° → too horizontal, skip")
        return cab, boom, stick, bucket, pump, None
    
    s = (ground_z - p_R[2]) / xhat_R[2]

    if s < 0:
        print(f"  s={s:.2f} → pointing up, skip")
        return cab, boom, stick, bucket, pump, None

    g = p_R + s * xhat_R # Ground target in robot frame [x_fwd, y_left, z_up]
    if g[0] < 0:
        print(f"  g_x={g[0]:.2f} → target behind camera, skip")
        return cab, boom, stick, bucket, pump, None
    print(f"  s={s:.2f}  g={( p_R + s * xhat_R).round(2)}")

    # Cab rotation toward target — heading_err is the angle to the target in the
    # horizontal plane. Positive = target is to the left, so cab rotates left.
    heading_err = np.arctan2(g[1], g[0])   # radians, in [-π, π]

    K_cab = 0.6
    cab = K_cab * np.clip(heading_err / np.pi, -1.0, 1.0)

    # Optional IMU feedback: if the cab is already rotating, correct for it
    K_yaw = 0.3
    MAX_YAW_RATE = 1.5
    wCab_norm = np.clip(wCab / MAX_YAW_RATE, -1.0, 1.0)
    cab = np.clip(cab - K_yaw * wCab_norm, -1.0, 1.0)

    return cab, boom, stick, bucket, pump, g


def poll_wCab(state_sock, mav_parser, wCab_prev, alpha=0.3):
    '''
    Read pending MAVLink state packets from the ESP32 (port 1235).
    Returns the latest cab yaw rate (rad/s) from the body IMU (component_id=1),
    low-pass filtered with the given alpha.
    '''
    wCab = wCab_prev
    try:
        while True:
            data, _ = state_sock.recvfrom(2048)
            for byte in data:
                msg = mav_parser.parse_char(bytes([byte]))
                if msg and msg.get_type() == 'ATTITUDE' and msg.get_srcComponent() == 1:
                    wCab = alpha * msg.yawspeed + (1.0 - alpha) * wCab_prev
    except BlockingIOError:
        pass
    return wCab

# ==================================
# COMMUNICATION: CONNECT TO ROBOT
# ==================================

def initialize_excavator(sock, dest, sequence):
    '''
    Initialize excavator - arm ESCs and turn on pump
    '''
    print("\n" + "="*70)
    print("INITIALIZING EXCAVATOR")
    print("="*70)
    
    print("Arming ESCs (pump off, all neutral)...")
    for i in range(10):
        send_command(0.0, 0.0, 0.0, 0.0, 0.0, sock, dest, sequence)
        time.sleep(0.1)
    time.sleep(1.0)
    
    # print("Turning on pump...")
    # for i in range(10):
    #     send_command(0.0, 0.0, 0.0, 0.0, 1.0, sock, dest, sequence)
    #     time.sleep(0.1)
    # time.sleep(1.0)
    
    print("✓ Excavator initialized and ready!")
    print("="*70 + "\n")


def send_command(cab, boom, stick, bucket, pump, sock, dest, sequence):
    '''
    Send excavator command over MAVLink
    '''
    # Create MAVLink message
    packet = create_excavator_command(cab, boom, stick, bucket, pump, sequence)
    
    # Send over UDP
    try:
        sock.sendto(packet, dest)
        return sequence + 1
    except Exception as e:
        print(f"Error sending command: {e}")
        return sequence


def shutdown_excavator(sock, dest, sequence):
    '''
    Shutdown excavator - stop all motion and turn off pump
    '''
    print("\n" + "="*70)
    print("SHUTTING DOWN EXCAVATOR")
    print("="*70)
    
    print("Stopping all motion...")
    for _ in range(5):
        send_command(0.0, 0.0, 0.0, 0.0, 0.0, sock, dest, sequence)
        time.sleep(0.1)
    
    print("✓ Excavator shut down")
    print("="*70 + "\n")



# ==================================
# MAIN LOOP
# ==================================

if __name__ == "__main__":

    # ========================
    # SET-UP: Weights & Models
    # ========================

    # Device5
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Home Directory
    home_dir = '/home/the77lab/jen_meng_2025/Model/'

    # PointingNet Weights & Models
    p_weights_path = home_dir + 'PointingNet/weights/net_Sat_Feb__4_14_28_51_2023.pt'
    path_to_lisas_weights = home_dir + 'PointingNet/checkpoint27.pt'
    p_models = retrieve_models(p_weights_path, path_to_lisas_weights)

    # URGR Weights & Models
    yolo_conf = home_dir + 'LongRange_Eden/yolo_weights/yolov3.cfg'
    yolo_weights = home_dir + 'LongRange_Eden/yolo_weights/yolov3.weights'
    weights_SR_path = home_dir + 'LongRange_Eden/Hourglass/checkpoint/4_net_Thu_Jul__6_17_08_42_2023.pt'
    u_weights_class_root = home_dir + 'LongRange_Eden/checkpoint/DenseNet/7_net_Wed_Feb_28_15_32_41_2024.pt'
    u_SR_models = retrieve_SR_models(device, yolo_conf, yolo_weights, weights_SR_path)
    u_class_models = retrieve_class_models(device, u_weights_class_root)

    # =========================
    # EXPERIMENT SPECIFICATIONS
    # =========================

    # True: Test PaGeR with excavator.
    # False: Test PaGeR only.
    ROBOT_ENABLED = False

    # [x, y, z] of the camera origin in the robot's coordinate frame.
    # x = forward from robot center, y = left, z = up
    # CAM_OFFSET = np.array([0.1524, 0.1016, 0.3048])   # 6in fwd, 4in left (+Y), 1ft up
    CAM_OFFSET = np.array([0.0, 0.0, 0.508])   # camera on chair: no robot offset, 20in above ground
    GROUND_Z_R = 0.0  # If the robot's sitting on the ground, then this is 0.0.
    A_rc = build_A_rc(CAM_OFFSET)

    # ==================
    # EXPERIMENT LOGGING
    # ==================

    # Description of session. (e.g. "2m_pointing", "1m_gestures", "3m_mixed")
    SESSION_NOTE = "MiDaS_check"

    # Trial number for a session.
    TRIAL_ID = 1

    # =====================
    # REMOTE LAPTOP VIEWING
    # =====================

    # Required for the OpenCV window to show up on your laptop. Changes based on WiFi network.
    LAPTOP_IP = "192.168.0.77"  # "the77lab" wifi
    # LAPTOP_IP = "10.29.233.235"  # "MIT_SECURE" wifi
    LAPTOP_PORT = 5001

    # ====================
    # Program starts here!
    # ====================

    print("\n" + "="*100)
    if ROBOT_ENABLED:
        print("Testing PaGeR AND the excavator. \n")
        print("If you would like to only test PaGeR, quit the program and set ROBOT_ENABLED = False.")
    elif not ROBOT_ENABLED:
        print("Testing PaGeR only. \n")
        print("If you would also like to test the excavator, quit the program and set ROBOT_ENABLED = True.")
    print("="*100 + "\n")

    # Connect to robot.
    if ROBOT_ENABLED:
        ESP32_IP = "192.168.0.142"
        ESP32_PORT = 1234
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        dest = (ESP32_IP, ESP32_PORT)
        sequence = 0

        # Listen for MAVLink state packets sent back from ESP32 (wCab, joint angles, etc.)
        STATE_PORT = 1235
        state_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        state_sock.bind(("0.0.0.0", STATE_PORT))
        state_sock.setblocking(False)
        mav_parser = mavlink_module.MAVLink(None)

    stream_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    # Control socket: listens for a remote stop signal sent from the laptop (press 'q' in receiver.py)
    CTRL_PORT = 5002
    ctrl_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ctrl_sock.bind(("0.0.0.0", CTRL_PORT))
    ctrl_sock.setblocking(False)
    
    def open_camera(retries=10, delay=2.0):
        '''
        If camera fails to open, retry.
        '''
        for attempt in range(retries):
            cam_path = os.path.realpath("/dev/v4l/by-id/usb-USB_FHD_Webcam_USB_FHD_Webcam_SN0001-video-index0")
            video_idx = int(cam_path.replace("/dev/video", ""))
            c = cv2.VideoCapture(video_idx, cv2.CAP_V4L2)
            c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            c.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Avoid stale buffered frames
            c.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            c.set(cv2.CAP_PROP_FPS, 30)
            if c.isOpened():
                print(f"Camera opened on attempt {attempt + 1}")
                return c
            c.release()
            print(f"Camera open failed (attempt {attempt + 1}/{retries}), retrying in {delay}s...")
            time.sleep(delay)
        raise RuntimeError("Could not open camera after multiple attempts")
    cap = open_camera()

    # Initialize status
    idle_status = 1

    # Initialize excavator
    if ROBOT_ENABLED:
        initialize_excavator(sock, dest, sequence)

    prev = time.time()
    display_fps = 0

    frame_count = 0
    bbox = None
    wCab = 0.0
    cab, boom, stick, bucket, pump = 0.0, 0.0, 0.0, 0.0, 0.0
    g = None

    # Logger
    logger = PaGeRLogger(session_note=SESSION_NOTE, trial_id=TRIAL_ID)

    # Gesture stabilization
    GESTURE_CONF_THRESHOLD_T_UP  = 0.85  # Tighter — harder to accidentally activate
    GESTURE_CONF_THRESHOLD_STOP  = 0.65  # Looser  — easier to stop the robot
    GESTURE_CONFIRM_FRAMES = 4    # Consecutive frames required to confirm a gesture
    GESTURE_MISS_FRAMES    = 5    # Consecutive low-confidence frames before resetting candidate
    gesture_candidate = None
    gesture_candidate_count = 0
    gesture_miss_count = 0

    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    # =========
    # MAIN LOOP
    # =========
    try:
        while True:
            success, frame = cap.read()
            now = time.time()
            display_fps = 1 / (now - prev)
            prev = now

            if not success:
                print("Frame read failed, attempting to reopen camera...")
                cap.release()
                cap = open_camera()
                frame_count = 0
                continue

            frame_count += 1

            # 10-frame warm-up in the beginning. Robot won't be responsive.
            if frame_count < 10:
                continue

            # Poll cab yaw rate from ESP32
            if ROBOT_ENABLED:
                wCab = poll_wCab(state_sock, mav_parser, wCab)

            # Main state machine
            if frame_count % 2 == 0:

                # Run PaGeR
                p_result, gesture_name, gesture_conf, p_frame, u_frame, frame_sr, bbox = pager(device, frame, p_models, u_SR_models, u_class_models)
                p_x, p_y, p_z, p_pitch, p_yaw = p_result

                # Set up gesture stabilization
                threshold = {"T-Up": GESTURE_CONF_THRESHOLD_T_UP, "Stop": GESTURE_CONF_THRESHOLD_STOP}.get(gesture_name, 1.0)
                conf_passed = float(gesture_conf) >= threshold
                prev_idle = idle_status

                # Accumulate or reset the candidate
                if conf_passed:
                    gesture_miss_count = 0
                    if gesture_name != gesture_candidate:
                        gesture_candidate = gesture_name
                        gesture_candidate_count = 0
                    gesture_candidate_count += 1
                else:
                    gesture_miss_count += 1
                    if gesture_miss_count >= GESTURE_MISS_FRAMES:
                        gesture_candidate = None
                        gesture_candidate_count = 0
                        gesture_miss_count = 0

                # Act on confirmed gesture (fires once, on the frame count hits the threshold)
                if gesture_candidate_count == GESTURE_CONFIRM_FRAMES:
                    if gesture_candidate == "Stop":
                        idle_status = 1
                        if ROBOT_ENABLED:
                            send_command(0.0, 0.0, 0.0, 0.0, 0.0, sock, dest, sequence)
                    elif gesture_candidate == "T-Up":
                        idle_status = 0

                state_changed = int(idle_status != prev_idle)

                if idle_status == 0:
                    # Freeze motion immediately if Stop is being held, even before confirmed
                    stop_pending = (gesture_candidate == "Stop")

                    if stop_pending:
                        cab, boom, stick, bucket, pump, g = 0.0, 0.0, 0.0, 0.0, 0.0, None
                    elif bbox is None:
                        # PointingNet outputs are unreliable without a detected operator
                        cab, boom, stick, bucket, pump, g = 0.0, 0.0, 0.0, 0.0, 0.0, None
                    else:
                        cab, boom, stick, bucket, pump, g = pager_to_command(p_result, A_rc, GROUND_Z_R, wCab)
                else:
                    g = None

                logger.log(
                    TRIAL_ID,
                    frame_count, display_fps,
                    gesture_name, gesture_conf, conf_passed,
                    gesture_candidate, gesture_candidate_count,
                    state_changed, idle_status,
                    p_result, bbox,
                    g=g,
                )

                if idle_status == 0:
                    print(f"CMD: cab={cab:.2f} boom={boom:.2f} stick={stick:.2f} bucket={bucket:.2f} pump={pump:.2f}")

                    if ROBOT_ENABLED:
                        sequence = send_command(cab, boom, stick, bucket, pump, sock, dest, sequence)


            # CV2 WINDOW DISPLAY
            font = cv2.FONT_HERSHEY_SIMPLEX
            display_frame = cv2.resize(frame, (1280, 720))

            if bbox is not None:
                x_scale, y_scale = 1280 / frame.shape[1], 720 / frame.shape[0]
                bx, by, bw, bh = bbox
                bx1 = int(bx * x_scale)
                by1 = int(by * y_scale)
                bx2 = int((bx + bw) * x_scale)
                by2 = int((by + bh) * y_scale)
                cv2.rectangle(display_frame, (bx1, by1), (bx2, by2), (0, 255, 0), 2)

            # Black info panel beneath the camera feed
            PANEL_H = 200
            panel = np.zeros((PANEL_H, 1280, 3), dtype=np.uint8)

            # Row 1: status + trial counter + FPS
            idle_text  = "ACTIVE" if idle_status == 0 else "IDLE"
            idle_color = (0, 200, 0) if idle_status == 1 else (0, 80, 255)
            cv2.putText(panel, idle_text, (20, 58), font, 2.0, idle_color, 3, cv2.LINE_AA)
            cv2.putText(panel, f"Trial {TRIAL_ID}", (400, 58), font, 1.8, (200, 200, 0), 2, cv2.LINE_AA)
            cv2.putText(panel, f"{display_fps:.1f} fps", (1100, 50), font, 1.2, (180, 180, 180), 2, cv2.LINE_AA)

            # Row 2: gesture + confidence
            cv2.putText(panel,
                f"Gesture: {gesture_name}  ({float(gesture_conf)*100:.1f}%)",
                (20, 120), font, 1.5, (255, 255, 255), 2, cv2.LINE_AA)

            # Row 3: ground target (active) or idle message
            if idle_status == 1:
                coord_text = "[Idle: Robot will not move]"
            elif g is not None:
                coord_text = f"Target:  x={g[0]:.2f}  y={g[1]:.2f}  z={g[2]:.2f}"
            else:
                coord_text = "[Active: No target]"
            cv2.putText(panel, coord_text, (20, 180), font, 1.2, (255, 255, 255), 2, cv2.LINE_AA)

            # Embed PointingNet p_frame as a thumbnail in the top-right corner
            if p_frame is not None:
                pf = np.array(p_frame)
                if pf.ndim == 3 and pf.shape[2] == 3:
                    pf = cv2.cvtColor(pf, cv2.COLOR_RGB2BGR)
                pf_h, pf_w = 180, 320
                pf_thumb = cv2.resize(pf, (pf_w, pf_h))
                display_frame[0:pf_h, 1280-pf_w:1280] = pf_thumb

            combined = np.vstack([display_frame, panel])
            cv2.imshow('PaGeR', combined)

            # Send combined frame to laptop
            small_frame = cv2.resize(combined, (640, 460))
            _, encoded = cv2.imencode('.jpg', small_frame, [cv2.IMWRITE_JPEG_QUALITY, 50])
            stream_sock.sendto(encoded.tobytes(), (LAPTOP_IP, LAPTOP_PORT))

            # Check for remote stop signal from laptop
            try:
                data, _ = ctrl_sock.recvfrom(64)
                if data == b"STOP":
                    print("Remote stop received from laptop.")
                    break
            except BlockingIOError:
                pass

            key = cv2.waitKey(5) & 0xFF
            if key == 27:
                break
            elif key == ord('n'):
                TRIAL_ID += 1
                print(f"--- Trial {TRIAL_ID} ---")

    except KeyboardInterrupt:
        pass

    finally:
        logger.close()
        if ROBOT_ENABLED:
            shutdown_excavator(sock, dest, sequence)
            sock.close()
            state_sock.close()
        cap.release()
        stream_sock.close()
        ctrl_sock.close()
        cv2.destroyAllWindows()
    