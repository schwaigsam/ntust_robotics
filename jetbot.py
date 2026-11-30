from jetbot import Camera, Robot
import ipywidgets as widgets
from IPython.display import display
import cv2
import numpy as np
import time

# 1. Initialize hardware cleanly
try:
    camera.stop()
except Exception:
    pass

camera = Camera.instance(width=224, height=224)
robot = Robot()

# 2. Display widgets
image_widget = widgets.Image(format='jpeg', width=340, height=340)
edge_widget = widgets.Image(format='jpeg', width=340, height=340)
binary_widget = widgets.Image(format='jpeg', width=340, height=340)
roi_widget = widgets.Image(format='jpeg', width=140, height=140)

roi_x, roi_y, roi_w, roi_h = 100, 150, 20, 20
mean_label = widgets.Label(value="ROI RGB: waiting...")
status_label = widgets.Label(value="Status: Driving Disabled")

# 3. Color, Geometry & Depth Sliders
r_lower = widgets.IntSlider(min=0, max=255, value=130, description='Yel R Min')
r_upper = widgets.IntSlider(min=0, max=255, value=255, description='Yel R Max')
g_lower = widgets.IntSlider(min=0, max=255, value=120, description='Yel G Min')
g_upper = widgets.IntSlider(min=0, max=255, value=255, description='Yel G Max')
b_lower = widgets.IntSlider(min=0, max=255, value=0, description='Yel B Min')
b_upper = widgets.IntSlider(min=0, max=255, value=115, description='Yel B Max')

white_min_slider = widgets.IntSlider(min=120, max=255, value=165, description='White Min')
obs_area_slider = widgets.IntSlider(value=350, min=100, max=3000, step=50, description='Obj Size')
min_area_slider = widgets.IntSlider(value=150, min=0, max=5000, step=25, description='Line Min')
max_area_slider = widgets.IntSlider(value=8000, min=0, max=20000, step=100, description='Line Max')

# Robot Width, Depth Trigger & Chassis Length Clearance Sliders
half_width_slider = widgets.IntSlider(value=74, min=30, max=100, step=2, description='Bot Half-W(px)')
depth_trigger_slider = widgets.IntSlider(value=140, min=80, max=200, step=5, description='Trigger Y(Depth)')
chassis_clear_slider = widgets.FloatSlider(value=1.05, min=0.4, max=2.0, step=0.05, description='Bot Depth(s)')
diff_ratio_slider = widgets.FloatSlider(value=2.0, min=1.2, max=3.5, step=0.1, description='Diff Ratio')

# Motor controls
enable_drive = widgets.ToggleButton(value=False, description='Enable Driving', button_style='danger')
base_speed_slider = widgets.FloatSlider(value=0.14, min=0.0, max=0.5, step=0.01, description='Base Speed')
turn_gain_slider = widgets.FloatSlider(value=0.0023, min=0.0, max=0.005, step=0.0002, readout_format='.4f', description='Turn Gain')
stop_button = widgets.Button(description='EMERGENCY STOP', button_style='warning')

def emergency_stop(_=None):
    enable_drive.value = False
    robot.stop()
    status_label.value = "Status: EMERGENCY STOPPED"

stop_button.on_click(emergency_stop)

display(
    widgets.HBox([image_widget, edge_widget, binary_widget]),
    widgets.HBox([roi_widget, widgets.VBox([mean_label, status_label])]),
    widgets.HBox([enable_drive, stop_button, base_speed_slider, turn_gain_slider]),
    widgets.HBox([half_width_slider, depth_trigger_slider, chassis_clear_slider, diff_ratio_slider]),
    widgets.HBox([
        widgets.VBox([r_lower, r_upper]),
        widgets.VBox([g_lower, g_upper]),
        widgets.VBox([b_lower, b_upper]),
        widgets.VBox([white_min_slider, obs_area_slider]),
        widgets.VBox([min_area_slider, max_area_slider])
    ])
)

# 4. Smooth Differential Steering Helper
def compute_differential_speeds(base_speed, turn_delta, max_ratio, min_wheel=0.06):
    if base_speed <= 0.01:
        return 0.0, 0.0

    left = max(min_wheel, base_speed + turn_delta)
    right = max(min_wheel, base_speed - turn_delta)

    if left > right * max_ratio:
        left = right * max_ratio
    elif right > left * max_ratio:
        right = left * max_ratio

    return float(np.clip(left, -1.0, 1.0)), float(np.clip(right, -1.0, 1.0))

# 5. Persistent Memory & State Machine
frame_counter = 0
last_turn = 0.0
last_yellow_x = 112
last_seen_time = 0.0
MEMORY_TIMEOUT = 1.0

bypass_state = "NORMAL"    # NORMAL -> PASSING -> RECOVERING
bypass_dir = 1             # -1 = pass on left, +1 = pass on right
bypass_timer = 0.0

def process_frame(frame, force_ui=False):
    global frame_counter, last_turn, last_yellow_x, last_seen_time
    global bypass_state, bypass_dir, bypass_timer

    try:
        if frame is None or frame.size == 0:
            return

        height, width, _ = frame.shape
        frame_center_x = width // 2
        frame_counter += 1
        now = time.time()

        open_kernel = np.ones((3, 3), np.uint8)
        close_kernel = np.ones((7, 7), np.uint8)

        # --- A. Crisp Yellow Center Line Mask (BGR) ---
        yellow_lower = np.array([b_lower.value, g_lower.value, r_lower.value])
        yellow_upper = np.array([b_upper.value, g_upper.value, r_upper.value])
        yellow_mask = cv2.inRange(frame, yellow_lower, yellow_upper)
        yellow_mask[0:int(height * 0.25), :] = 0
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, close_kernel)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, open_kernel)

        # --- B. White Side Lines Mask (Excludes yellow) ---
        w_min = white_min_slider.value
        white_mask = cv2.inRange(frame, np.array([w_min, w_min, w_min]), np.array([255, 255, 255]))
        white_mask[0:int(height * 0.25), :] = 0
        white_mask = cv2.bitwise_and(white_mask, cv2.bitwise_not(yellow_mask))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, open_kernel)

        lower_white = white_mask[int(height * 0.45):, :]
        left_white_xs = np.where(lower_white[:, :frame_center_x] > 0)[1]
        right_white_xs = np.where(lower_white[:, frame_center_x:] > 0)[1] + frame_center_x

        left_edge_x = int(np.median(left_white_xs)) if len(left_white_xs) > 15 else 15
        right_edge_x = int(np.median(right_white_xs)) if len(right_white_xs) > 15 else (width - 15)

        # --- C. Yellow Center Line Contours ---
        contours, _ = cv2.findContours(yellow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        target_centroid = None
        max_y = -1
        yellow_boxes = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if min_area_slider.value <= area <= max_area_slider.value:
                M = cv2.moments(cnt)
                if M['m00'] != 0:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    x, y, w, h = cv2.boundingRect(cnt)
                    yellow_boxes.append((x, y, w, h, cx, cy))
                    if cy > max_y:
                        max_y = cy
                        target_centroid = (cx, cy)

        # Continuously update remembered yellow line position whenever visible
        if target_centroid is not None:
            last_yellow_x = target_centroid[0]
            last_seen_time = now

        # --- D. Detect Obstacles (Colored + Dark) & Check Depth ---
        b, g, r = cv2.split(frame)
        channel_spread = cv2.max(cv2.max(r, g), b) - cv2.min(cv2.min(r, g), b)
        _, colored_mask = cv2.threshold(channel_spread, 45, 255, cv2.THRESH_BINARY)

        gray_road = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, dark_mask = cv2.threshold(gray_road, 65, 255, cv2.THRESH_BINARY_INV)

        raw_obs = cv2.bitwise_or(colored_mask, dark_mask)
        obs_candidates = cv2.bitwise_and(raw_obs, cv2.bitwise_not(yellow_mask))
        obs_candidates = cv2.bitwise_and(obs_candidates, cv2.bitwise_not(white_mask))

        road_corridor = np.zeros_like(obs_candidates)
        y_top = int(height * 0.30)
        x_l = max(0, left_edge_x + 12)
        x_r = min(width, right_edge_x - 12)
        if x_r > x_l:
            road_corridor[y_top:, x_l:x_r] = obs_candidates[y_top:, x_l:x_r]
        road_corridor = cv2.morphologyEx(road_corridor, cv2.MORPH_OPEN, open_kernel)

        obs_contours, _ = cv2.findContours(road_corridor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        obstacle_box = None
        obstacle_close = False
        largest_obs = 0
        trigger_y = depth_trigger_slider.value

        for cnt in obs_contours:
            area = cv2.contourArea(cnt)
            if area >= obs_area_slider.value and area > largest_obs:
                largest_obs = area
                ox, oy, ow, oh = cv2.boundingRect(cnt)
                obstacle_box = (ox, oy, ow, oh)
                # Only trigger avoidance once bottom of object reaches Trigger Y depth line
                if (oy + oh) >= trigger_y:
                    obstacle_close = True

        # --- E. Curve-Safe State Machine (Depth-Gated Bypass + Closed-Loop Recovery) ---
        bot_half_w = half_width_slider.value
        max_ratio = diff_ratio_slider.value
        safe_x_viz = None

        if enable_drive.value:
            base = base_speed_slider.value

            if obstacle_close and obstacle_box is not None:
                ox, oy, ow, oh = obstacle_box
                space_left = ox - left_edge_x
                space_right = right_edge_x - (ox + ow)

                # Lock bypass direction when first starting the maneuver so it doesn't flip mid-turn
                if bypass_state == "NORMAL":
                    bypass_dir = -1 if space_left >= space_right else 1

                bypass_state = "PASSING"
                # Hold parallel clearance for full chassis depth (Bot Depth(s)) after object leaves camera
                bypass_timer = now + chassis_clear_slider.value

                clearance_offset = bot_half_w + 8
                if bypass_dir == -1:
                    safe_x = max(left_edge_x + 18, ox - clearance_offset)
                else:
                    safe_x = min(right_edge_x - 18, ox + ow + clearance_offset)

                safe_x_viz = int(safe_x)
                error_x = safe_x - frame_center_x
                turn = error_x * (turn_gain_slider.value * 1.25)
                left_speed, right_speed = compute_differential_speeds(base, turn, max_ratio)
                robot.set_motors(left_speed, right_speed)
                side_txt = "LEFT" if bypass_dir == -1 else "RIGHT"
                status_msg = f"Status: AVOID {side_txt} (Depth={oy+oh}px >= {trigger_y})"

            elif bypass_state == "PASSING":
                # Keep driving parallel along the white side line (follows corners!) until rear wheels clear
                if now < bypass_timer:
                    parallel_target_x = (left_edge_x + 32) if bypass_dir == -1 else (right_edge_x - 32)
                    safe_x_viz = parallel_target_x
                    error_x = parallel_target_x - frame_center_x
                    turn = error_x * turn_gain_slider.value
                    left_speed, right_speed = compute_differential_speeds(base, turn, max_ratio)
                    robot.set_motors(left_speed, right_speed)
                    status_msg = f"Status: Clearing chassis ({bypass_timer - now:.1f}s left)"
                else:
                    bypass_state = "RECOVERING"
                    bypass_timer = now + 1.8

            elif bypass_state == "RECOVERING":
                # Smoothly guide back to visible yellow line OR remembered lane center (never blind turning!)
                if target_centroid is not None and abs(target_centroid[0] - frame_center_x) < 35:
                    bypass_state = "NORMAL"
                    status_msg = "Status: Yellow line recovered!"
                elif now < bypass_timer:
                    # Target visible yellow line if already in view, otherwise aim for center between white lines
                    lane_mid_x = (left_edge_x + right_edge_x) // 2
                    recover_target_x = target_centroid[0] if target_centroid is not None else int(0.5 * lane_mid_x + 0.5 * last_yellow_x)
                    safe_x_viz = recover_target_x
                    error_x = recover_target_x - frame_center_x
                    # Use gentler differential ratio (1.8) during recovery so it never overshoots corners
                    turn = error_x * (turn_gain_slider.value * 0.9)
                    left_speed, right_speed = compute_differential_speeds(base * 0.9, turn, min(max_ratio, 1.8))
                    robot.set_motors(left_speed, right_speed)
                    status_msg = f"Status: Recovering to X={recover_target_x}"
                else:
                    bypass_state = "NORMAL"

            if bypass_state == "NORMAL":
                if target_centroid is not None:
                    error_x = target_centroid[0] - frame_center_x
                    raw_turn = error_x * turn_gain_slider.value
                    turn = 0.7 * raw_turn + 0.3 * last_turn
                    last_turn = turn
                    left_speed, right_speed = compute_differential_speeds(base, turn, max_ratio)
                    robot.set_motors(left_speed, right_speed)
                    if obstacle_box is not None:
                        status_msg = f"Status: Tracking (Obj ahead at Y={obstacle_box[1]+obstacle_box[3]}, waiting for {trigger_y})"
                    else:
                        status_msg = f"Status: Tracking (L={left_speed:.2f}, R={right_speed:.2f})"
                elif (now - last_seen_time) < MEMORY_TIMEOUT:
                    # Use white borders + last_yellow_x to hold curve through gaps
                    lane_center_x = (left_edge_x + right_edge_x) // 2
                    blended_x = int(0.5 * last_yellow_x + 0.5 * lane_center_x)
                    error_x = blended_x - frame_center_x
                    turn = error_x * turn_gain_slider.value
                    left_speed, right_speed = compute_differential_speeds(base * 0.9, turn, max_ratio)
                    robot.set_motors(left_speed, right_speed)
                    status_msg = f"Status: Memory Hold (target={blended_x})"
                else:
                    robot.stop()
                    status_msg = "Status: Line lost (Stopped)"
        else:
            bypass_state = "NORMAL"
            robot.stop()
            status_msg = "Status: Driving Disabled"

        # --- F. Throttled UI Update ---
        if not force_ui and (frame_counter % 4 != 0):
            return

        status_label.value = status_msg
        display_frame = frame.copy()

        # Draw Trigger Y (Depth Line) in Cyan across the road
        trig_y = depth_trigger_slider.value
        cv2.line(display_frame, (left_edge_x, trig_y), (right_edge_x, trig_y), (255, 255, 0), 1)
        cv2.putText(display_frame, "DEPTH TRIGGER", (left_edge_x + 4, trig_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)

        # Draw Robot's Physical Width Bar (Green bracket at bottom)
        bot_left_px = max(0, frame_center_x - bot_half_w)
        bot_right_px = min(width - 1, frame_center_x + bot_half_w)
        cv2.line(display_frame, (bot_left_px, height - 12), (bot_right_px, height - 12), (0, 255, 0), 3)
        cv2.line(display_frame, (bot_left_px, height - 22), (bot_left_px, height - 5), (0, 255, 0), 2)
        cv2.line(display_frame, (bot_right_px, height - 22), (bot_right_px, height - 5), (0, 255, 0), 2)

        # Draw Left & Right White Lane Boundaries in Magenta
        cv2.line(display_frame, (left_edge_x, int(height * 0.45)), (left_edge_x, height), (255, 0, 255), 2)
        cv2.line(display_frame, (right_edge_x, int(height * 0.45)), (right_edge_x, height), (255, 0, 255), 2)

        # ROI RGB readout
        roi_bgr = frame[roi_y:roi_y + roi_h, roi_x:roi_x + roi_w]
        mean_bgr = roi_bgr.mean(axis=(0, 1))
        mean_label.value = f"ROI RGB: R={mean_bgr[2]:.1f}, G={mean_bgr[1]:.1f}, B={mean_bgr[0]:.1f}"
        cv2.rectangle(display_frame, (roi_x, roi_y), (roi_x + roi_w, roi_y + roi_h), (0, 0, 255), 2)

        # Draw yellow dashes & active target
        for (x, y, w, h, cx, cy) in yellow_boxes:
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.circle(display_frame, (cx, cy), 5, (0, 255, 0), -1)
        if target_centroid is not None:
            cv2.circle(display_frame, target_centroid, 9, (0, 255, 255), 2)

        # Draw obstacle (Orange when far above Trigger Y, Red when close & triggering avoidance)
        if obstacle_box is not None:
            ox, oy, ow, oh = obstacle_box
            box_color = (0, 0, 255) if obstacle_close else (0, 165, 255)
            label_txt = "AVOID!" if obstacle_close else "OBJ (FAR)"
            cv2.rectangle(display_frame, (ox, oy), (ox + ow, oy + oh), box_color, 2)
            cv2.putText(display_frame, label_txt, (ox, oy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color, 2)

        if safe_x_viz is not None:
            cv2.circle(display_frame, (safe_x_viz, int(height * 0.7)), 7, (0, 255, 255), -1)

        # Canny edges & Combined binary view
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray_frame, (5, 5), 0), 80, 180)
        combined_mask = cv2.bitwise_or(yellow_mask, (white_mask // 2))

        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 60]
        _, img_encoded = cv2.imencode('.jpg', display_frame, encode_param)
        image_widget.value = img_encoded.tobytes()

        _, edge_encoded = cv2.imencode('.jpg', edges, encode_param)
        edge_widget.value = edge_encoded.tobytes()

        _, mask_encoded = cv2.imencode('.jpg', combined_mask, encode_param)
        binary_widget.value = mask_encoded.tobytes()

        _, roi_encoded = cv2.imencode('.jpg', roi_bgr, encode_param)
        roi_widget.value = roi_encoded.tobytes()

    except Exception as e:
        robot.stop()
        status_label.value = f"Error: {e}"

def update_images(change):
    process_frame(change['new'], force_ui=False)

# 6. Start camera & attach observer
camera.unobserve_all()
camera.start()
time.sleep(0.5)
process_frame(camera.value, force_ui=True)
camera.observe(update_images, names='value')