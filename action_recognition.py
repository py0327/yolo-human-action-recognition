# -------- 导入库 --------

import cv2
import numpy as np
import math
import time
import os
import platform
from collections import deque
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import pygame


# -------- 可调参数 --------

class Config:
    MODEL_NAME = "yolov8n-pose.pt"
    DETECTION_CONF = 0.5
    KEYPOINT_CONF_THRESHOLD = 0.5
    HAND_RAISE_MARGIN = 0
    JUMP_PIXEL_THRESHOLD = 20
    JUMP_STABLE_FRAMES = 2
    BASELINE_HISTORY_SIZE = 30
    CAMERA_INDEX = 0
    CAMERA_WIDTH = 1280
    CAMERA_HEIGHT = 720
    WINDOW_NAME = "YOLO Pose - Action Recognition"
    KEYPOINT_RADIUS = 5
    SKELETON_THICKNESS = 2
    STATUS_FONT_SCALE = 1.0
    SAVE_DIR = "screenshots"
    BGM_ENABLED = True
    BGM_FILE = "bgm.mp3"
    BGM_VOLUME = 0.5


# -------- 人体17个关键点的编号、骨架连线、颜色 --------

class KeypointIndex:
    NOSE = 0
    LEFT_EYE = 1
    RIGHT_EYE = 2
    LEFT_EAR = 3
    RIGHT_EAR = 4
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16


SKELETON_CONNECTIONS = [
    (KeypointIndex.NOSE, KeypointIndex.LEFT_EYE),
    (KeypointIndex.NOSE, KeypointIndex.RIGHT_EYE),
    (KeypointIndex.LEFT_EYE, KeypointIndex.LEFT_EAR),
    (KeypointIndex.RIGHT_EYE, KeypointIndex.RIGHT_EAR),
    (KeypointIndex.LEFT_SHOULDER, KeypointIndex.RIGHT_SHOULDER),
    (KeypointIndex.LEFT_SHOULDER, KeypointIndex.LEFT_ELBOW),
    (KeypointIndex.RIGHT_SHOULDER, KeypointIndex.RIGHT_ELBOW),
    (KeypointIndex.LEFT_ELBOW, KeypointIndex.LEFT_WRIST),
    (KeypointIndex.RIGHT_ELBOW, KeypointIndex.RIGHT_WRIST),
    (KeypointIndex.LEFT_SHOULDER, KeypointIndex.LEFT_HIP),
    (KeypointIndex.RIGHT_SHOULDER, KeypointIndex.RIGHT_HIP),
    (KeypointIndex.LEFT_HIP, KeypointIndex.RIGHT_HIP),
    (KeypointIndex.LEFT_HIP, KeypointIndex.LEFT_KNEE),
    (KeypointIndex.RIGHT_HIP, KeypointIndex.RIGHT_KNEE),
    (KeypointIndex.LEFT_KNEE, KeypointIndex.LEFT_ANKLE),
    (KeypointIndex.RIGHT_KNEE, KeypointIndex.RIGHT_ANKLE),
]

KEYPOINT_COLORS = {
    0: (0, 255, 255),
    1: (0, 255, 255),
    2: (0, 255, 255),
    3: (0, 255, 255),
    4: (0, 255, 255),
    5: (0, 165, 255),
    6: (0, 165, 255),
    7: (0, 165, 255),
    8: (0, 165, 255),
    9: (0, 0, 255),
    10: (0, 0, 255),
    11: (255, 0, 0),
    12: (255, 0, 0),
    13: (255, 255, 0),
    14: (255, 255, 0),
    15: (0, 255, 0),
    16: (0, 255, 0),
}

# -------- 四种状态的颜色和中文名字 --------

STATE_COLORS = {
    1: (0, 200, 0),
    2: (0, 200, 255),
    3: (0, 140, 255),
    4: (0, 0, 255),
}

STATE_NAMES = {
    1: "核弹观察员",
    2: "靶场观察员",
    3: "忠诚橙",
    4: "极度忠橙",
}


# -------- 加载中文字体--------

def load_chinese_font(size: int = 28) -> ImageFont.FreeTypeFont:
    system = platform.system()
    font_candidates = []

    if system == "Windows":
        font_candidates = [
            "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/msyhbd.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/simsun.ttc",
        ]
    elif system == "Darwin":
        font_candidates = [
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
        ]
    else:
        font_candidates = [
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        ]

    for font_path in font_candidates:
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, size)
            except Exception:
                continue

    print("[WARN] 未找到中文字体，中文可能无法正常显示")
    return ImageFont.load_default()


# -------- 往画面上写中文字的工具函数 --------

def put_chinese_text(
    frame: np.ndarray,
    text: str,
    position: tuple,
    font: ImageFont.FreeTypeFont,
    color: tuple = (255, 255, 255),
    bg_color: tuple = None,
    padding: int = 6,
) -> np.ndarray:
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    text_color_rgb = (color[2], color[1], color[0])
    x, y = position

    bbox = draw.textbbox((x, y), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    if bg_color is not None:
        bg_rgb = (bg_color[2], bg_color[1], bg_color[0])
        draw.rectangle(
            [x - padding, y - padding, x + text_w + padding, y + text_h + padding],
            fill=bg_rgb,
        )

    draw.text((x, y), text, font=font, fill=text_color_rgb)
    frame = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    return frame


CHINESE_FONT_LARGE = load_chinese_font(32)
CHINESE_FONT_SMALL = load_chinese_font(20)


# -------- 加载模型和打开摄像头 --------

def load_model(model_name: str) -> YOLO:
    try:
        print(f"[INFO] 正在加载模型: {model_name}")
        print("[INFO] 首次运行将自动下载模型文件，请确保网络连接...")
        model = YOLO(model_name)
        print(f"[INFO] 模型加载成功: {model_name}")
        return model
    except Exception as e:
        print(f"[ERROR] 模型加载失败: {e}")
        print("[TIP] 请检查：")
        print("  1. 是否已安装 ultralytics: pip install ultralytics")
        print("  2. 网络连接是否正常（首次需下载模型）")
        print(f"  3. 模型名称是否正确: {model_name}")
        raise SystemExit(1)


def init_camera(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    try:
        print(f"[INFO] 正在打开摄像头 (index={camera_index})...")
        cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():
            raise RuntimeError("无法打开摄像头")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[INFO] 摄像头打开成功，分辨率: {actual_w}x{actual_h}")

        return cap
    except Exception as e:
        print(f"[ERROR] 摄像头初始化失败: {e}")
        print("[TIP] 请检查：")
        print("  1. 摄像头是否正确连接")
        print("  2. 是否有其他程序占用摄像头")
        print("  3. 系统是否授予了摄像头访问权限")
        print(f"  4. 摄像头索引 {camera_index} 是否正确（可尝试 0, 1, 2...）")
        raise SystemExit(1)


# -------- 从YOLO结果里把人体关键点掏出来 --------

def extract_keypoints(result) -> list:
    persons_keypoints = []

    if result.keypoints is None or result.keypoints.data is None:
        return persons_keypoints

    keypoints_data = result.keypoints.data

    for person_kps in keypoints_data:
        kps = person_kps.cpu().numpy()
        persons_keypoints.append(kps)

    return persons_keypoints


def get_valid_keypoint(keypoints: np.ndarray, index: int, conf_threshold: float) -> tuple:
    if index >= len(keypoints):
        return (0, 0, False)

    x, y, conf = keypoints[index]

    if conf < conf_threshold:
        return (float(x), float(y), False)

    return (float(x), float(y), True)


# -------- 判断手有没有举过头顶：手腕比鼻子高就算举起来了 --------

def check_hand_raised(keypoints: np.ndarray, conf_threshold: float, margin: float = 0) -> dict:
    result = {
        "left_raised": False,
        "right_raised": False,
        "both_raised": False,
        "one_raised": False,
        "none_raised": True,
    }

    nose_x, nose_y, nose_valid = get_valid_keypoint(
        keypoints, KeypointIndex.NOSE, conf_threshold
    )

    lw_x, lw_y, lw_valid = get_valid_keypoint(
        keypoints, KeypointIndex.LEFT_WRIST, conf_threshold
    )

    rw_x, rw_y, rw_valid = get_valid_keypoint(
        keypoints, KeypointIndex.RIGHT_WRIST, conf_threshold
    )

    if not nose_valid:
        return result

    if lw_valid and lw_y < (nose_y - margin):
        result["left_raised"] = True

    if rw_valid and rw_y < (nose_y - margin):
        result["right_raised"] = True

    left = result["left_raised"]
    right = result["right_raised"]

    result["both_raised"] = left and right
    result["one_raised"] = (left or right) and not (left and right)
    result["none_raised"] = not left and not right

    return result


# -------- 找身体上能用来判断跳没跳的点--------

def get_body_tracking_y(keypoints: np.ndarray, conf_threshold: float) -> tuple:
    la_x, la_y, la_valid = get_valid_keypoint(
        keypoints, KeypointIndex.LEFT_ANKLE, conf_threshold
    )
    ra_x, ra_y, ra_valid = get_valid_keypoint(
        keypoints, KeypointIndex.RIGHT_ANKLE, conf_threshold
    )
    valid_vals = []
    if la_valid:
        valid_vals.append(la_y)
    if ra_valid:
        valid_vals.append(ra_y)
    if valid_vals:
        return (sum(valid_vals) / len(valid_vals), "ankle")

    lk_x, lk_y, lk_valid = get_valid_keypoint(
        keypoints, KeypointIndex.LEFT_KNEE, conf_threshold
    )
    rk_x, rk_y, rk_valid = get_valid_keypoint(
        keypoints, KeypointIndex.RIGHT_KNEE, conf_threshold
    )
    valid_vals = []
    if lk_valid:
        valid_vals.append(lk_y)
    if rk_valid:
        valid_vals.append(rk_y)
    if valid_vals:
        return (sum(valid_vals) / len(valid_vals), "knee")

    lh_x, lh_y, lh_valid = get_valid_keypoint(
        keypoints, KeypointIndex.LEFT_HIP, conf_threshold
    )
    rh_x, rh_y, rh_valid = get_valid_keypoint(
        keypoints, KeypointIndex.RIGHT_HIP, conf_threshold
    )
    valid_vals = []
    if lh_valid:
        valid_vals.append(lh_y)
    if rh_valid:
        valid_vals.append(rh_y)
    if valid_vals:
        return (sum(valid_vals) / len(valid_vals), "hip")

    ls_x, ls_y, ls_valid = get_valid_keypoint(
        keypoints, KeypointIndex.LEFT_SHOULDER, conf_threshold
    )
    rs_x, rs_y, rs_valid = get_valid_keypoint(
        keypoints, KeypointIndex.RIGHT_SHOULDER, conf_threshold
    )
    valid_vals = []
    if ls_valid:
        valid_vals.append(ls_y)
    if rs_valid:
        valid_vals.append(rs_y)
    if valid_vals:
        return (sum(valid_vals) / len(valid_vals), "shoulder")

    return (None, None)


# -------- 根据手举没举、跳没跳，判断是哪个状态 --------

def determine_state(hand_result: dict, is_jumping_confirmed: bool) -> int:
    both_raised = hand_result["both_raised"]
    one_raised = hand_result["one_raised"]

    if both_raised and is_jumping_confirmed:
        return 4

    if both_raised:
        return 3

    if one_raised:
        return 2

    return 1


# -------- 在画面上画骨架和关键点 --------

def draw_keypoints_and_skeleton(
    frame: np.ndarray,
    keypoints: np.ndarray,
    conf_threshold: float,
    radius: int = 5,
    thickness: int = 2,
) -> np.ndarray:
    for (idx1, idx2) in SKELETON_CONNECTIONS:
        x1, y1, v1 = get_valid_keypoint(keypoints, idx1, conf_threshold)
        x2, y2, v2 = get_valid_keypoint(keypoints, idx2, conf_threshold)

        if v1 and v2:
            pt1 = (int(x1), int(y1))
            pt2 = (int(x2), int(y2))
            color1 = KEYPOINT_COLORS.get(idx1, (255, 255, 255))
            color2 = KEYPOINT_COLORS.get(idx2, (255, 255, 255))
            avg_color = tuple(int((c1 + c2) / 2) for c1, c2 in zip(color1, color2))
            cv2.line(frame, pt1, pt2, avg_color, thickness, cv2.LINE_AA)

    for idx in range(17):
        x, y, valid = get_valid_keypoint(keypoints, idx, conf_threshold)
        if valid:
            center = (int(x), int(y))
            color = KEYPOINT_COLORS.get(idx, (255, 255, 255))
            cv2.circle(frame, center, radius + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(frame, center, radius, color, -1, cv2.LINE_AA)

    return frame


# -------- 在人头顶上显示当前状态的中文名和手/跳跃详情 --------

def draw_person_status(
    frame: np.ndarray,
    state: int,
    bbox: tuple,
    hand_result: dict,
    jump_info: dict,
) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    state_color = STATE_COLORS.get(state, (255, 255, 255))
    state_name = STATE_NAMES.get(state, "未知状态")

    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), state_color, 2)

    box_center_x = int((x1 + x2) / 2)
    label_y = max(int(y1) - 50, 10)

    text_width_est = len(state_name) * 32
    label_x = max(box_center_x - text_width_est // 2, 5)

    frame = put_chinese_text(
        frame, state_name,
        (label_x, label_y),
        CHINESE_FONT_LARGE,
        color=state_color,
        bg_color=(30, 30, 30),
        padding=8,
    )

    detail_y = label_y + 44

    left_str = "举起" if hand_result["left_raised"] else "放下"
    right_str = "举起" if hand_result["right_raised"] else "放下"
    jump_str = "是" if jump_info.get("is_confirmed", False) else "否"
    detail_text = f"左手:{left_str} 右手:{right_str} 跳跃:{jump_str}"

    detail_width_est = len(detail_text) * 12
    detail_x = max(box_center_x - detail_width_est // 2, 5)

    frame = put_chinese_text(
        frame, detail_text,
        (detail_x, detail_y),
        CHINESE_FONT_SMALL,
        color=(220, 220, 220),
        bg_color=(30, 30, 30),
        padding=4,
    )

    return frame


# -------- 右上角显示帧率 --------

def draw_fps_info(frame: np.ndarray, fps: float, person_count: int) -> np.ndarray:
    h, w = frame.shape[:2]
    info_str = f"FPS: {fps:.1f} | Persons: {person_count}"

    text_size, _ = cv2.getTextSize(info_str, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    text_w, text_h = text_size

    x = w - text_w - 15
    y = 25

    overlay = frame.copy()
    cv2.rectangle(overlay, (x - 8, y - text_h - 6), (x + text_w + 8, y + 8),
                  (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    cv2.putText(
        frame, info_str,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA,
    )

    return frame


def save_screenshot(frame: np.ndarray, state: int, save_dir: str) -> str:
    os.makedirs(save_dir, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"state{state}_{timestamp}.jpg"
    filepath = os.path.join(save_dir, filename)

    cv2.imwrite(filepath, frame)
    print(f"[INFO] 截图已保存: {filepath}")
    return filepath


# -------- 跳跃检测器：记录站着时的位置当基线，身体突然上移就是跳了，连续几帧才算数 --------

class JumpDetector:
    LEVEL_THRESHOLD_MULTIPLIER = {
        "ankle": 1.0,
        "knee": 1.0,
        "hip": 0.8,
        "shoulder": 0.7,
    }

    def __init__(self, baseline_size: int, jump_threshold: float, stable_frames: int):
        self.baseline_size = baseline_size
        self.jump_threshold = jump_threshold
        self.stable_frames = stable_frames

        self.level_histories = {
            "ankle": deque(maxlen=baseline_size),
            "knee": deque(maxlen=baseline_size),
            "hip": deque(maxlen=baseline_size),
            "shoulder": deque(maxlen=baseline_size),
        }

        self.level_baselines = {
            "ankle": None,
            "knee": None,
            "hip": None,
            "shoulder": None,
        }

        self.jump_frame_count = 0
        self.is_confirmed_jumping = False

    def update(self, keypoints: np.ndarray, conf_threshold: float) -> dict:
        result = {
            "is_jumping": False,
            "is_confirmed": False,
            "tracking_y": None,
            "tracking_level": None,
            "delta": None,
            "baseline": None,
            "frame_count": 0,
        }

        current_y, level = get_body_tracking_y(keypoints, conf_threshold)

        if current_y is None or level is None:
            self.jump_frame_count = 0
            self.is_confirmed_jumping = False
            return result

        result["tracking_y"] = current_y
        result["tracking_level"] = level

        baseline = self.level_baselines[level]
        result["baseline"] = baseline

        is_frame_jumping = False
        if baseline is not None:
            delta = baseline - current_y
            result["delta"] = delta

            multiplier = self.LEVEL_THRESHOLD_MULTIPLIER.get(level, 1.0)
            effective_threshold = self.jump_threshold * multiplier

            if delta > effective_threshold:
                is_frame_jumping = True

        result["is_jumping"] = is_frame_jumping

        if not is_frame_jumping:
            self.level_histories[level].append(current_y)

        history = self.level_histories[level]
        if len(history) >= 10:
            self.level_baselines[level] = sum(history) / len(history)

        self._update_all_level_baselines(keypoints, conf_threshold, level, is_frame_jumping)

        if is_frame_jumping:
            self.jump_frame_count += 1
        else:
            self.jump_frame_count = 0

        self.is_confirmed_jumping = self.jump_frame_count >= self.stable_frames

        result["is_confirmed"] = self.is_confirmed_jumping
        result["frame_count"] = self.jump_frame_count

        return result

    def _update_all_level_baselines(
        self,
        keypoints: np.ndarray,
        conf_threshold: float,
        primary_level: str,
        is_jumping: bool,
    ):
        if is_jumping:
            return

        level_keypoints = {
            "ankle": (KeypointIndex.LEFT_ANKLE, KeypointIndex.RIGHT_ANKLE),
            "knee": (KeypointIndex.LEFT_KNEE, KeypointIndex.RIGHT_KNEE),
            "hip": (KeypointIndex.LEFT_HIP, KeypointIndex.RIGHT_HIP),
            "shoulder": (KeypointIndex.LEFT_SHOULDER, KeypointIndex.RIGHT_SHOULDER),
        }

        for level_name, (left_idx, right_idx) in level_keypoints.items():
            if level_name == primary_level:
                continue

            _, ly, lv = get_valid_keypoint(keypoints, left_idx, conf_threshold)
            _, ry, rv = get_valid_keypoint(keypoints, right_idx, conf_threshold)

            vals = []
            if lv:
                vals.append(ly)
            if rv:
                vals.append(ry)

            if vals:
                avg_y = sum(vals) / len(vals)
                self.level_histories[level_name].append(avg_y)

                history = self.level_histories[level_name]
                if len(history) >= 10:
                    self.level_baselines[level_name] = sum(history) / len(history)


# -------- BGM循环播放：用pygame放MP3 --------

def start_bgm():
    if not Config.BGM_ENABLED:
        return
    if not os.path.exists(Config.BGM_FILE):
        print(f"[WARN] BGM文件不存在: {Config.BGM_FILE}，跳过播放")
        return
    try:
        pygame.mixer.init()
        pygame.mixer.music.load(Config.BGM_FILE)
        pygame.mixer.music.set_volume(Config.BGM_VOLUME)
        pygame.mixer.music.play(loops=-1)
        print(f"[INFO] BGM开始播放: {Config.BGM_FILE}")
    except Exception as e:
        print(f"[WARN] BGM播放失败: {e}")


def stop_bgm():
    try:
        if pygame.mixer.get_init():
            pygame.mixer.music.stop()
            pygame.mixer.quit()
    except Exception:
        pass


# -------- 主程序：开摄像头，一帧一帧识别，按Q退出 --------

def main():
    print("=" * 60)
    print("  基于 YOLOv8 Pose 的人体动作分析实时识别程序")
    print("=" * 60)
    print()

    start_bgm()

    model = load_model(Config.MODEL_NAME)
    cap = init_camera(Config.CAMERA_INDEX, Config.CAMERA_WIDTH, Config.CAMERA_HEIGHT)

    jump_detector = JumpDetector(
        baseline_size=Config.BASELINE_HISTORY_SIZE,
        jump_threshold=Config.JUMP_PIXEL_THRESHOLD,
        stable_frames=Config.JUMP_STABLE_FRAMES,
    )

    fps = 0.0
    frame_count = 0
    fps_start_time = time.time()
    FPS_UPDATE_INTERVAL = 10
    current_state = 1

    print()
    print("[INFO] 程序启动成功！")
    print("[INFO] 按 'Q' 退出  |  按 'S' 保存截图")
    print()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)

            results = model(frame, conf=Config.DETECTION_CONF, verbose=False)
            result = results[0]

            persons_keypoints = extract_keypoints(result)
            person_count = len(persons_keypoints)

            hand_result = {
                "left_raised": False, "right_raised": False,
                "both_raised": False, "one_raised": False, "none_raised": True,
            }
            jump_info = {"is_jumping": False, "is_confirmed": False, "tracking_y": None,
                         "tracking_level": None, "delta": None, "baseline": None}

            if person_count > 0:
                main_person_kps = persons_keypoints[0]

                hand_result = check_hand_raised(
                    main_person_kps,
                    Config.KEYPOINT_CONF_THRESHOLD,
                    Config.HAND_RAISE_MARGIN,
                )

                jump_info = jump_detector.update(
                    main_person_kps, Config.KEYPOINT_CONF_THRESHOLD
                )

                current_state = determine_state(
                    hand_result, jump_info.get("is_confirmed", False)
                )

                for i, person_kps in enumerate(persons_keypoints):
                    frame = draw_keypoints_and_skeleton(
                        frame, person_kps,
                        Config.KEYPOINT_CONF_THRESHOLD,
                        Config.KEYPOINT_RADIUS,
                        Config.SKELETON_THICKNESS,
                    )

                if result.boxes is not None and len(result.boxes) > 0:
                    box = result.boxes[0]
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    frame = draw_person_status(
                        frame, current_state, (x1, y1, x2, y2),
                        hand_result, jump_info,
                    )

            else:
                current_state = 1

            frame_count += 1
            if frame_count % FPS_UPDATE_INTERVAL == 0:
                elapsed = time.time() - fps_start_time
                fps = FPS_UPDATE_INTERVAL / elapsed if elapsed > 0 else 0
                fps_start_time = time.time()

            frame = draw_fps_info(frame, fps, person_count)

            cv2.imshow(Config.WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == ord('Q'):
                break

            if key == ord('s') or key == ord('S'):
                save_screenshot(frame, current_state, Config.SAVE_DIR)

    except KeyboardInterrupt:
        pass

    finally:
        stop_bgm()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
