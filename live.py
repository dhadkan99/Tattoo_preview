import cv2
import numpy as np
import mediapipe as mp
import math
import sys
import os
import argparse
import json
import threading
import time

# Optional Flask imports for web UI
try:
    from flask import Flask, request, jsonify, send_from_directory
    from flask_cors import CORS
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False
    print("Warning: Flask not available. Web UI will be disabled.")
    print("Install with: pip install flask flask-cors")

# ========= CONFIG =========
# Default tattoo path (can be overridden via command line)
DEFAULT_TATTOO_PATH = "tattoo.png"
# Tattoo scale relative to forearm length (elbow->wrist distance in pixels)
TATTOO_SCALE = 0.5  # Reduced default size - can be adjusted with +/- keys
# Opacity multiplier (0.0–1.0). Final opacity also depends on PNG alpha
GLOBAL_OPACITY = 0.9
# Choose which arm to prefer when both visible: "right", "left", or "auto"
PREFERRED_ARM = "auto"
# Minimum forearm length to display tattoo (in pixels)
MIN_FOREARM_LENGTH = 30
# Smoothing factor for position (0.0 = no smoothing, 1.0 = full smoothing)
SMOOTHING_FACTOR = 0.85  # Increased for more stable rotation
# Angle offset in degrees to align tattoo with forearm (adjust if tattoo orientation is wrong)
ANGLE_OFFSET = 0  # Adjust based on your tattoo image orientation
# Flask server port
SERVER_PORT = 5000
# =========================

# Global state for API communication
app_state = {
    'selected_tattoo': DEFAULT_TATTOO_PATH,
    'available_tattoos': [],
    'camera_running': False,
    'camera_cap': None,
    'camera_thread': None,
    'camera_lock': threading.Lock()
}

# Global frame for video streaming
current_frame = None
frame_lock = threading.Lock()

# Global pose detector (initialized once)
pose = None

# Flask app setup (only if Flask is available)
if FLASK_AVAILABLE:
    app = Flask(__name__, static_folder='ui/dist', static_url_path='')
    CORS(app)
else:
    app = None

def load_tattoo_rgba(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not load tattoo image at {path}")
    if img.shape[2] == 3:
        # If no alpha channel, add one (fully opaque)
        b, g, r = cv2.split(img)
        alpha = np.full(b.shape, 255, dtype=np.uint8)
        img = cv2.merge([b, g, r, alpha])
    return img

def rotate_image_rgba(img_rgba, angle_deg, scale=1.0):
    """Rotate RGBA image while preserving alpha channel."""
    (h, w) = img_rgba.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle_deg, scale)
    
    # Split channels and apply rotation to each separately to preserve alpha
    b, g, r, a = cv2.split(img_rgba)
    b = cv2.warpAffine(b, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    g = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    r = cv2.warpAffine(r, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    a = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    return cv2.merge([b, g, r, a])

def overlay_rgba(base_bgr, overlay_rgba, center_xy, global_opacity=1.0):
    """
    Overlay overlay_rgba (BGRA) on base_bgr (BGR) at the given center (x, y).
    Handles bounds and alpha blending.
    """
    h, w = base_bgr.shape[:2]
    oh, ow = overlay_rgba.shape[:2]
    cx, cy = int(center_xy[0]), int(center_xy[1])

    # Compute top-left corner
    x1 = cx - ow // 2
    y1 = cy - oh // 2
    x2 = x1 + ow
    y2 = y1 + oh

    # Clip to base image bounds
    if x1 >= w or y1 >= h or x2 <= 0 or y2 <= 0:
        return base_bgr  # completely off-screen

    x1_c = max(0, x1)
    y1_c = max(0, y1)
    x2_c = min(w, x2)
    y2_c = min(h, y2)

    # Corresponding region on overlay
    ox1 = x1_c - x1
    oy1 = y1_c - y1
    ox2 = ox1 + (x2_c - x1_c)
    oy2 = oy1 + (y2_c - y1_c)

    overlay_crop = overlay_rgba[oy1:oy2, ox1:ox2]
    if overlay_crop.size == 0:
        return base_bgr

    b, g, r, a = cv2.split(overlay_crop)
    alpha = (a.astype(float) / 255.0) * float(global_opacity)
    alpha = np.expand_dims(alpha, axis=2)  # shape (h, w, 1)

    roi = base_bgr[y1_c:y2_c, x1_c:x2_c].astype(float)

    overlay_bgr = cv2.merge([b, g, r]).astype(float)
    blended = alpha * overlay_bgr + (1 - alpha) * roi
    base_bgr[y1_c:y2_c, x1_c:x2_c] = blended.astype(np.uint8)
    return base_bgr

def landmark_xy(landmark, img_w, img_h):
    return np.array([landmark.x * img_w, landmark.y * img_h], dtype=np.float32)

def choose_arm(pose_landmarks, preferred_arm="auto"):
    """
    Returns indexes (elbow_idx, wrist_idx) for the arm to use, based on preferred_arm and visibility.
    MediaPipe Pose landmark indices:
      Left: 13 (elbow), 15 (wrist)
      Right: 14 (elbow), 16 (wrist)
    """
    left_elbow, left_wrist = 13, 15
    right_elbow, right_wrist = 14, 16

    vis = {i: pose_landmarks.landmark[i].visibility for i in [left_elbow, left_wrist, right_elbow, right_wrist]}

    def arm_visible(e, w):
        return vis[e] > 0.5 and vis[w] > 0.5

    if preferred_arm == "left" and arm_visible(left_elbow, left_wrist):
        return left_elbow, left_wrist
    if preferred_arm == "right" and arm_visible(right_elbow, right_wrist):
        return right_elbow, right_wrist

    # auto: pick the best visible arm
    left_score = (vis[left_elbow] + vis[left_wrist]) / 2.0
    right_score = (vis[right_elbow] + vis[right_wrist]) / 2.0
    if arm_visible(left_elbow, left_wrist) or arm_visible(right_elbow, right_wrist):
        return (left_elbow, left_wrist) if left_score >= right_score else (right_elbow, right_wrist)
    return None, None

def smooth_value(current, previous, factor):
    """Apply exponential smoothing to a value (works with scalars and numpy arrays)."""
    if previous is None:
        return current
    if isinstance(current, np.ndarray):
        return factor * previous + (1 - factor) * current
    else:
        return factor * previous + (1 - factor) * current

def smooth_angle(current_deg, previous_deg, factor):
    """Apply exponential smoothing to an angle, handling 360° wrap-around."""
    if previous_deg is None:
        return current_deg
    
    # Normalize angles to [-180, 180] range
    current_deg = ((current_deg + 180) % 360) - 180
    previous_deg = ((previous_deg + 180) % 360) - 180
    
    # Find shortest angular distance
    diff = current_deg - previous_deg
    if diff > 180:
        diff -= 360
    elif diff < -180:
        diff += 360
    
    # Apply smoothing
    smoothed = previous_deg + factor * diff
    return ((smoothed + 180) % 360) - 180

# Flask API Routes (only if Flask is available)
if FLASK_AVAILABLE:
    @app.route('/api/tattoos', methods=['GET'])
    def get_tattoos():
        """Get list of available tattoo images."""
        tattoos_dir = os.path.dirname(os.path.abspath(__file__))
        image_extensions = ['.png', '.jpg', '.jpeg', '.gif', '.bmp']
        tattoos = []
        
        for file in os.listdir(tattoos_dir):
            if any(file.lower().endswith(ext) for ext in image_extensions):
                tattoos.append(file)
        
        app_state['available_tattoos'] = tattoos
        return jsonify({'tattoos': tattoos})

    @app.route('/api/select-tattoo', methods=['POST'])
    def select_tattoo():
        """Select a tattoo design."""
        data = request.json
        tattoo_path = data.get('tattoo')
        
        if tattoo_path and os.path.exists(tattoo_path):
            app_state['selected_tattoo'] = tattoo_path
            return jsonify({'success': True, 'tattoo': tattoo_path})
        return jsonify({'success': False, 'error': 'Tattoo file not found'}), 400

    @app.route('/api/current-tattoo', methods=['GET'])
    def get_current_tattoo():
        """Get currently selected tattoo."""
        return jsonify({'tattoo': app_state['selected_tattoo']})

    @app.route('/api/control', methods=['POST'])
    def control():
        """Handle control commands from web UI."""
        data = request.json
        command = data.get('command')
        
        # Store command in app_state for main loop to process
        app_state['last_command'] = command
        app_state['command_time'] = threading.get_ident()
        
        return jsonify({'success': True, 'command': command})

    @app.route('/api/video_feed')
    def video_feed():
        """Video streaming route - MJPEG stream."""
        from flask import Response
        
        def generate():
            global current_frame
            while True:
                with frame_lock:
                    if current_frame is not None:
                        # Encode frame as JPEG
                        ret, buffer = cv2.imencode('.jpg', current_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if ret:
                            frame_bytes = buffer.tobytes()
                            yield (b'--frame\r\n'
                                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                    else:
                        # Send a blank frame if camera is not running
                        blank = np.zeros((480, 640, 3), dtype=np.uint8)
                        cv2.putText(blank, 'Camera is off', (200, 220), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                        cv2.putText(blank, 'Click "Start Camera" to begin', (120, 260), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
                        ret, buffer = cv2.imencode('.jpg', blank, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if ret:
                            frame_bytes = buffer.tobytes()
                            yield (b'--frame\r\n'
                                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                time.sleep(0.033)  # ~30 FPS
        
        response = Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        response.headers['X-Accel-Buffering'] = 'no'
        return response

    @app.route('/api/camera/status', methods=['GET'])
    def camera_status():
        """Get camera status."""
        return jsonify({'running': app_state.get('camera_running', False)})

    def camera_processing_loop():
        """Camera processing loop that runs in a thread."""
        global current_frame, pose
        cap = app_state.get('camera_cap')
        if cap is None:
            return
        
        args = app_state.get('args')
        tattoo_rgba_orig = app_state.get('tattoo_rgba_orig')
        current_scale = app_state.get('current_scale', TATTOO_SCALE)
        current_angle_offset = app_state.get('current_angle_offset', 0)
        show_debug = app_state.get('show_debug', False)
        prev_center = app_state.get('prev_center')
        prev_angle = app_state.get('prev_angle')
        prev_forearm_len = app_state.get('prev_forearm_len')
        last_tattoo_path = app_state.get('last_tattoo_path', DEFAULT_TATTOO_PATH)
        
        def load_current_tattoo():
            path = app_state['selected_tattoo']
            if not os.path.exists(path):
                return None
            try:
                return load_tattoo_rgba(path)
            except Exception as e:
                print(f"ERROR: Failed to load tattoo image: {e}")
                return None
        
        while app_state.get('camera_running', False):
            ok, frame = cap.read()
            if not ok:
                break
            
            # Check if tattoo was changed via UI
            if app_state['selected_tattoo'] != last_tattoo_path:
                new_tattoo = load_current_tattoo()
                if new_tattoo is not None:
                    tattoo_rgba_orig = new_tattoo
                    last_tattoo_path = app_state['selected_tattoo']
                    app_state['tattoo_rgba_orig'] = tattoo_rgba_orig
                    app_state['last_tattoo_path'] = last_tattoo_path
                    print(f"Switched to tattoo: {last_tattoo_path}")
            
            frame = cv2.flip(frame, 1)  # mirror for a more natural UX
            h, w = frame.shape[:2]
            
            # Run MediaPipe Pose
            if pose is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.process(rgb)
                
                if result.pose_landmarks:
                    elbow_idx, wrist_idx = choose_arm(result.pose_landmarks, args.arm)
                    if elbow_idx is not None and wrist_idx is not None:
                        elbow = result.pose_landmarks.landmark[elbow_idx]
                        wrist = result.pose_landmarks.landmark[wrist_idx]
                        p_elbow = landmark_xy(elbow, w, h)
                        p_wrist = landmark_xy(wrist, w, h)
                        
                        # Compute forearm vector, length, angle
                        v = p_wrist - p_elbow
                        forearm_len = np.linalg.norm(v)
                        
                        if forearm_len > MIN_FOREARM_LENGTH:
                            angle_rad = math.atan2(v[1], v[0])
                            angle_deg = math.degrees(angle_rad) + current_angle_offset
                            angle_deg_normalized = ((angle_deg + 180) % 360) - 180
                            
                            if SMOOTHING_FACTOR > 0:
                                angle_deg_normalized = smooth_angle(angle_deg_normalized, prev_angle, SMOOTHING_FACTOR)
                                forearm_len = smooth_value(forearm_len, prev_forearm_len, SMOOTHING_FACTOR)
                                prev_angle = angle_deg_normalized
                                prev_forearm_len = forearm_len
                            
                            angle_deg = angle_deg_normalized % 360
                            if angle_deg < 0:
                                angle_deg += 360
                            
                            target_width = max(20, int(forearm_len * current_scale))
                            th, tw = tattoo_rgba_orig.shape[:2]
                            aspect = th / tw
                            target_height = max(20, int(target_width * aspect))
                            
                            tattoo_resized = cv2.resize(tattoo_rgba_orig, (target_width, target_height), 
                                                       interpolation=cv2.INTER_AREA)
                            tattoo_rotated = rotate_image_rgba(tattoo_resized, angle_deg)
                            
                            mid_pt = (p_elbow + p_wrist) / 2.0
                            if SMOOTHING_FACTOR > 0 and prev_center is not None:
                                mid_pt = smooth_value(mid_pt, prev_center, SMOOTHING_FACTOR)
                            prev_center = mid_pt.copy()
                            center = mid_pt.astype(int)
                            
                            frame = overlay_rgba(frame, tattoo_rotated, center, args.opacity)
                            
                            if show_debug:
                                cv2.circle(frame, tuple(p_elbow.astype(int)), 6, (0, 255, 0), -1)
                                cv2.circle(frame, tuple(p_wrist.astype(int)), 6, (0, 255, 0), -1)
                                cv2.line(frame, tuple(p_elbow.astype(int)), tuple(p_wrist.astype(int)), (0, 255, 0), 2)
                                cv2.circle(frame, tuple(center), 5, (255, 0, 0), -1)
                                direction_end = center + (v / np.linalg.norm(v) * 30).astype(int)
                                cv2.arrowedLine(frame, tuple(center), tuple(direction_end), (255, 255, 0), 2)
                        else:
                            prev_center = None
                            prev_angle = None
                            prev_forearm_len = None
                    else:
                        prev_center = None
                        prev_angle = None
                        prev_forearm_len = None
            
            # Update global frame
            with frame_lock:
                current_frame = frame.copy()
            
            # Process UI commands
            if 'last_command' in app_state and app_state.get('last_command'):
                command = app_state['last_command']
                app_state['last_command'] = None
                
                if command == 'increase':
                    current_scale = min(3.0, current_scale + 0.1)
                    app_state['current_scale'] = current_scale
                elif command == 'decrease':
                    current_scale = max(0.1, current_scale - 0.1)
                    app_state['current_scale'] = current_scale
                elif command == 'rotate_ccw':
                    current_angle_offset -= 5
                    app_state['current_angle_offset'] = current_angle_offset
                elif command == 'rotate_cw':
                    current_angle_offset += 5
                    app_state['current_angle_offset'] = current_angle_offset
                elif command == 'toggle_debug':
                    show_debug = not show_debug
                    app_state['show_debug'] = show_debug
            
            # Store state
            app_state['prev_center'] = prev_center
            app_state['prev_angle'] = prev_angle
            app_state['prev_forearm_len'] = prev_forearm_len
            
            time.sleep(0.033)  # ~30 FPS
        
        # Cleanup
        cap.release()
        app_state['camera_cap'] = None
        with frame_lock:
            current_frame = None
        print("Camera processing loop stopped")

    @app.route('/api/camera/start', methods=['POST'])
    def camera_start():
        """Start camera."""
        with app_state['camera_lock']:
            if app_state.get('camera_running', False):
                return jsonify({'success': False, 'error': 'Camera is already running'})
            
            # Get camera index from request or use default
            data = request.json or {}
            camera_index = data.get('camera', 0)
            
            # Initialize camera
            cap = cv2.VideoCapture(camera_index)
            if not cap.isOpened():
                return jsonify({'success': False, 'error': f'Could not open camera {camera_index}'}), 400
            
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            
            app_state['camera_cap'] = cap
            app_state['camera_running'] = True
            
            # Start camera processing thread
            thread = threading.Thread(target=camera_processing_loop, daemon=True)
            thread.start()
            app_state['camera_thread'] = thread
            
            print(f"Camera {camera_index} started via web UI")
            return jsonify({'success': True, 'message': 'Camera started'})

    @app.route('/api/camera/stop', methods=['POST'])
    def camera_stop():
        """Stop camera."""
        with app_state['camera_lock']:
            if not app_state.get('camera_running', False):
                return jsonify({'success': False, 'error': 'Camera is not running'})
            
            app_state['camera_running'] = False
            
            # Wait for thread to finish (with timeout)
            thread = app_state.get('camera_thread')
            if thread is not None:
                thread.join(timeout=2.0)
            
            print("Camera stopped via web UI")
            return jsonify({'success': True, 'message': 'Camera stopped'})

    @app.route('/', defaults={'path': ''})
    @app.route('/<path:path>')
    def serve_react(path):
        """Serve React app or tattoo images."""
        tattoos_dir = os.path.dirname(os.path.abspath(__file__))
        image_extensions = ['.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp']
        
        # First, check if it's an image file in root directory
        if path:
            # Handle paths with or without leading slash
            filename = path.split('/')[-1] if '/' in path else path
            if any(filename.lower().endswith(ext) for ext in image_extensions):
                image_path = os.path.join(tattoos_dir, filename)
                if os.path.exists(image_path) and os.path.isfile(image_path):
                    return send_from_directory(tattoos_dir, filename)
        
        # Then try to serve from React static folder
        if os.path.exists(app.static_folder):
            if path != "":
                static_path = os.path.join(app.static_folder, path)
                if os.path.exists(static_path) and os.path.isfile(static_path):
                    return send_from_directory(app.static_folder, path)
            return send_from_directory(app.static_folder, 'index.html')
        return jsonify({'error': 'React app not built. Run: cd ui && npm install && npm run build'}), 404

    def run_server():
        """Run Flask server in a separate thread."""
        app.run(host='127.0.0.1', port=SERVER_PORT, debug=False, use_reloader=False)
else:
    def run_server():
        """Dummy function when Flask is not available."""
        pass

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='AR Tattoo Forearm Tracker')
    parser.add_argument('--tattoo', '-t', type=str, default=DEFAULT_TATTOO_PATH,
                        help=f'Path to tattoo image file (default: {DEFAULT_TATTOO_PATH})')
    parser.add_argument('--scale', '-s', type=float, default=TATTOO_SCALE,
                        help=f'Tattoo scale factor (default: {TATTOO_SCALE})')
    parser.add_argument('--opacity', '-o', type=float, default=GLOBAL_OPACITY,
                        help=f'Global opacity (0.0-1.0) (default: {GLOBAL_OPACITY})')
    parser.add_argument('--arm', '-a', type=str, default=PREFERRED_ARM,
                        choices=['left', 'right', 'auto'],
                        help=f'Preferred arm: left, right, or auto (default: {PREFERRED_ARM})')
    parser.add_argument('--camera', '-c', type=int, default=0,
                        help='Camera index (default: 0)')
    parser.add_argument('--debug', '-d', action='store_true',
                        help='Show debug visualization (elbow, wrist, forearm line)')
    parser.add_argument('--angle-offset', type=float, default=ANGLE_OFFSET,
                        help=f'Angle offset in degrees to align tattoo (default: {ANGLE_OFFSET})')
    parser.add_argument('--no-server', action='store_true',
                        help='Disable web server (use command line only)')
    parser.add_argument('--no-window', action='store_true',
                        help='Disable OpenCV window (use web UI only)')
    parser.add_argument('--window', action='store_true',
                        help='Show OpenCV window in addition to web UI')
    args = parser.parse_args()

    # Start Flask server in background thread
    if not args.no_server and FLASK_AVAILABLE:
        server_thread = threading.Thread(target=run_server, daemon=True)
        server_thread.start()
        # Force disable OpenCV window when server is running (unless --window is explicitly specified)
        if not args.window:
            args.no_window = True
        print(f"\n🌐 Web UI available at: http://127.0.0.1:{SERVER_PORT}")
        print("📹 Camera feed and AR tracking are displayed in the web browser")
        print("Press Ctrl+C to stop the server\n")
    elif not args.no_server and not FLASK_AVAILABLE:
        print("\nWarning: Flask not available. Web UI disabled.")
        print("Install Flask to enable web UI: pip install flask flask-cors\n")

    # Initialize tattoo path
    app_state['selected_tattoo'] = args.tattoo
    tattoo_path = args.tattoo
    
    # Load initial tattoo image
    def load_current_tattoo():
        path = app_state['selected_tattoo']
        if not os.path.exists(path):
            return None
        try:
            return load_tattoo_rgba(path)
        except Exception as e:
            print(f"ERROR: Failed to load tattoo image: {e}")
            return None
    
    tattoo_rgba_orig = load_current_tattoo()
    if tattoo_rgba_orig is None:
        print(f"ERROR: Tattoo image not found at '{tattoo_path}'")
        print(f"Please provide a valid image path using --tattoo or -t")
        print(f"Or use the web UI at http://127.0.0.1:{SERVER_PORT}")
        return
    
    print(f"Loaded tattoo image: {tattoo_path} ({tattoo_rgba_orig.shape[1]}x{tattoo_rgba_orig.shape[0]})")

    # Initialize MediaPipe Pose (global)
    global pose
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # Store args and tattoo in app_state for camera loop
    app_state['args'] = args
    app_state['tattoo_rgba_orig'] = tattoo_rgba_orig
    app_state['current_scale'] = args.scale
    app_state['current_angle_offset'] = args.angle_offset
    app_state['show_debug'] = args.debug
    app_state['prev_center'] = None
    app_state['prev_angle'] = None
    app_state['prev_forearm_len'] = None
    app_state['last_tattoo_path'] = tattoo_path
    
    # If Flask server is running, don't start camera automatically - wait for API call
    if not args.no_server and FLASK_AVAILABLE:
        print("Camera will start when you click 'Start Camera' in the web UI")
        print("Waiting for camera start signal...")
        try:
            # Keep server running
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nShutting down...")
        finally:
            # Cleanup
            if app_state.get('camera_cap') is not None:
                app_state['camera_cap'].release()
            if pose is not None:
                pose.close()
        return

    # Fallback: If no server, run camera normally
    # Initialize camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"ERROR: Could not open camera {args.camera}.")
        return

    # Set camera resolution for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Initialize with a test frame to ensure stream starts
    test_ok, test_frame = cap.read()
    if test_ok:
        with frame_lock:
            current_frame = test_frame.copy()
        print(f"Camera initialized: {test_frame.shape[1]}x{test_frame.shape[0]}")
    else:
        print("WARNING: Could not read initial frame from camera")

    print("\n=== AR Tattoo Forearm Tracker ===")
    print("Controls:")
    print("  'q' - Quit")
    print("  'd' - Toggle debug visualization")
    print("  '+' or '=' - Increase tattoo size")
    print("  '-' - Decrease tattoo size")
    print("  '[' - Rotate tattoo counter-clockwise")
    print("  ']' - Rotate tattoo clockwise")
    print("==================================\n")

    # Runtime state
    current_scale = args.scale
    current_angle_offset = args.angle_offset
    prev_center = None
    prev_angle = None
    prev_forearm_len = None
    show_debug = args.debug
    last_tattoo_path = tattoo_path

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Check if tattoo was changed via UI
        if app_state['selected_tattoo'] != last_tattoo_path:
            new_tattoo = load_current_tattoo()
            if new_tattoo is not None:
                tattoo_rgba_orig = new_tattoo
                last_tattoo_path = app_state['selected_tattoo']
                print(f"Switched to tattoo: {last_tattoo_path}")

        frame = cv2.flip(frame, 1)  # mirror for a more natural UX
        h, w = frame.shape[:2]

        # Run MediaPipe Pose
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)

        if result.pose_landmarks:
            elbow_idx, wrist_idx = choose_arm(result.pose_landmarks, args.arm)
            if elbow_idx is not None and wrist_idx is not None:
                elbow = result.pose_landmarks.landmark[elbow_idx]
                wrist = result.pose_landmarks.landmark[wrist_idx]
                p_elbow = landmark_xy(elbow, w, h)
                p_wrist = landmark_xy(wrist, w, h)

                # Compute forearm vector, length, angle
                v = p_wrist - p_elbow
                forearm_len = np.linalg.norm(v)

                if forearm_len > MIN_FOREARM_LENGTH:  # avoid zero/near-zero length
                    # Calculate angle from elbow to wrist (forearm direction)
                    # atan2(y, x) gives angle where 0° = right, 90° = down
                    # We want the tattoo to align along this direction
                    angle_rad = math.atan2(v[1], v[0])
                    angle_deg = math.degrees(angle_rad)
                    
                    # Align tattoo along forearm direction
                    # The angle from elbow to wrist is the direction we want
                    # Add user offset for fine-tuning (adjustable in real-time)
                    angle_deg = angle_deg + current_angle_offset
                    
                    # Normalize to [-180, 180] for smoothing
                    angle_deg_normalized = ((angle_deg + 180) % 360) - 180

                    # Apply smoothing (use special angle smoothing to handle wrap-around)
                    if SMOOTHING_FACTOR > 0:
                        angle_deg_normalized = smooth_angle(angle_deg_normalized, prev_angle, SMOOTHING_FACTOR)
                        forearm_len = smooth_value(forearm_len, prev_forearm_len, SMOOTHING_FACTOR)
                        prev_angle = angle_deg_normalized
                        prev_forearm_len = forearm_len
                    
                    # Convert back to [0, 360) for OpenCV rotation
                    angle_deg = angle_deg_normalized % 360
                    if angle_deg < 0:
                        angle_deg += 360

                    # Size tattoo based on forearm length
                    # The tattoo will be sized to span along the forearm direction
                    target_width = max(20, int(forearm_len * current_scale))
                    # Keep aspect ratio
                    th, tw = tattoo_rgba_orig.shape[:2]
                    aspect = th / tw
                    target_height = max(20, int(target_width * aspect))

                    # Resize and rotate tattoo
                    tattoo_resized = cv2.resize(tattoo_rgba_orig, (target_width, target_height), 
                                               interpolation=cv2.INTER_AREA)
                    tattoo_rotated = rotate_image_rgba(tattoo_resized, angle_deg)

                    # Place along the middle of the forearm (centered on the forearm line)
                    mid_pt = (p_elbow + p_wrist) / 2.0

                    # Apply smoothing to center position for stability
                    if SMOOTHING_FACTOR > 0 and prev_center is not None:
                        mid_pt = smooth_value(mid_pt, prev_center, SMOOTHING_FACTOR)
                    prev_center = mid_pt.copy()

                    # Ensure center is exactly on the forearm line
                    center = mid_pt.astype(int)

                    # Overlay tattoo
                    frame = overlay_rgba(frame, tattoo_rotated, center, args.opacity)

                    # Debug visualization
                    if show_debug:
                        cv2.circle(frame, tuple(p_elbow.astype(int)), 6, (0, 255, 0), -1)
                        cv2.circle(frame, tuple(p_wrist.astype(int)), 6, (0, 255, 0), -1)
                        cv2.line(frame, tuple(p_elbow.astype(int)), tuple(p_wrist.astype(int)), (0, 255, 0), 2)
                        cv2.circle(frame, tuple(center), 5, (255, 0, 0), -1)
                        # Draw forearm direction indicator
                        direction_end = center + (v / np.linalg.norm(v) * 30).astype(int)
                        cv2.arrowedLine(frame, tuple(center), tuple(direction_end), (255, 255, 0), 2)
            else:
                # Reset smoothing when arm is not detected
                prev_center = None
                prev_angle = None
                prev_forearm_len = None

        # UI help text
        status_text = f"Scale: {current_scale:.2f} | Angle: {current_angle_offset:.0f}° | Arm: {args.arm}"
        if show_debug:
            status_text += " | Debug: ON"
        status_text += " | +/- resize | [/] rotate | 'd' debug | 'q' quit"
        
        cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Update global frame for web streaming
        with frame_lock:
            current_frame = frame.copy()

        # Show OpenCV window only if not disabled
        # When Flask server is running, window is disabled by default (unless --window flag is used)
        if not args.no_window:
            cv2.imshow("AR Tattoo Forearm Tracker", frame)
            key = cv2.waitKey(1) & 0xFF
        else:
            # No window - just wait a bit to maintain frame rate
            time.sleep(0.033)  # ~30 FPS
            key = 0
        
        # Process commands from web UI
        if 'last_command' in app_state and app_state.get('last_command'):
            command = app_state['last_command']
            app_state['last_command'] = None  # Clear command
            
            if command == 'increase':
                current_scale = min(3.0, current_scale + 0.1)
                print(f"Scale increased to: {current_scale:.2f}")
            elif command == 'decrease':
                current_scale = max(0.1, current_scale - 0.1)
                print(f"Scale decreased to: {current_scale:.2f}")
            elif command == 'rotate_ccw':
                current_angle_offset -= 5
                print(f"Angle offset: {current_angle_offset:.0f}°")
            elif command == 'rotate_cw':
                current_angle_offset += 5
                print(f"Angle offset: {current_angle_offset:.0f}°")
            elif command == 'toggle_debug':
                show_debug = not show_debug
                print(f"Debug mode: {'ON' if show_debug else 'OFF'}")
        
        # Process keyboard input (if OpenCV window is active)
        if key == ord('q'):
            break
        elif key == ord('d'):
            show_debug = not show_debug
        elif key == ord('+') or key == ord('='):
            # Increase size
            current_scale = min(3.0, current_scale + 0.1)
            print(f"Scale increased to: {current_scale:.2f}")
        elif key == ord('-'):
            # Decrease size
            current_scale = max(0.1, current_scale - 0.1)
            print(f"Scale decreased to: {current_scale:.2f}")
        elif key == ord('['):
            # Rotate counter-clockwise
            current_angle_offset -= 5
            print(f"Angle offset: {current_angle_offset:.0f}°")
        elif key == ord(']'):
            # Rotate clockwise
            current_angle_offset += 5
            print(f"Angle offset: {current_angle_offset:.0f}°")

    cap.release()
    cv2.destroyAllWindows()
    pose.close()
    print("\nExiting...")

if __name__ == "__main__":
    main()
