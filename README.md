# 基于 YOLOv8 Pose 的人体动作分析实时识别程序

## 项目简介

本程序基于 YOLOv8 人体姿态估计模型，通过电脑摄像头实时捕捉画面，分析人体动作并识别四种人体状态：

| 状态 | 名称 | 条件 |
|------|------|------|
| **状态1** | 核弹观察员 | 没有手举起来 |
| **状态2** | 靶场观察员 | 一只手举起来 |
| **状态3** | 忠诚橙 | 两只手都举起来 |
| **状态4** | 极度忠橙 | 两只手都举起来 + 跳跃 |

## 环境要求

- **Python**: 3.8 或更高版本
- **操作系统**: Windows / macOS / Linux
- **硬件**: 电脑摄像头（内置或外接 USB 摄像头）

## 安装步骤

### 1. 创建虚拟环境（推荐）

```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 2. 安装依赖库

```bash
pip install -r requirements.txt
```

或手动安装：

```bash
pip install ultralytics>=8.0.0 opencv-python>=4.8.0 numpy>=1.24.0 Pillow>=10.0.0 pygame>=2.5.0
```

### 3. 模型下载

首次运行时，程序会**自动下载** YOLOv8n-Pose 模型文件（约 6MB），请确保网络连接正常。

如果网络受限，可以手动下载模型：
- 从 [Ultralytics GitHub Releases](https://github.com/ultralytics/assets/releases) 下载 `yolov8n-pose.pt`
- 将模型文件放到项目根目录下

### 4. BGM 音乐（可选）

如果想要程序运行时播放背景音乐，把 MP3 文件放到项目目录下并命名为 `bgm.mp3`（或修改 `BGM_FILE` 参数指向你的文件）。

## 运行程序

```bash
python action_recognition.py
```

## 操作说明

| 按键 | 功能 |
|------|------|
| `Q` | 退出程序 |
| `S` | 保存当前帧截图到 `screenshots/` 目录 |

## 参数说明

所有参数都在代码顶部的 `Config` 类里，直接改就行：

### 模型相关

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MODEL_NAME` | `"yolov8n-pose.pt"` | 用哪个模型。`n` 最快，`s` 平衡，`m` 更准 |
| `DETECTION_CONF` | `0.5` | 检测人体的最低置信度，调低能检测更远的人但可能误检 |

### 关键点过滤

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `KEYPOINT_CONF_THRESHOLD` | `0.5` | 关键点置信度阈值，低于这个值的点直接丢掉不用 |

### 手部高举判断

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `HAND_RAISE_MARGIN` | `0` | 额外余量（像素），调大了手要举得更高才算"举起来" |

### 跳跃判断

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `JUMP_PIXEL_THRESHOLD` | `20` | 身体上升多少像素算跳起来了，调小更灵敏，调大更严格 |
| `JUMP_STABLE_FRAMES` | `2` | 连续几帧都检测到跳才算数，调大不容易误判但反应变慢 |
| `BASELINE_HISTORY_SIZE` | `30` | 用多少帧的历史数据来算"站着时的基准位置" |

### 摄像头

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `CAMERA_INDEX` | `0` | 摄像头编号，0 是默认的，有多个摄像头试试 1、2 |
| `CAMERA_WIDTH` | `1280` | 画面宽度 |
| `CAMERA_HEIGHT` | `720` | 画面高度 |

### 显示效果

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `WINDOW_NAME` | `"YOLO Pose - Action Recognition"` | 窗口标题 |
| `KEYPOINT_RADIUS` | `5` | 关键点圆圈的大小 |
| `SKELETON_THICKNESS` | `2` | 骨架连线的粗细 |
| `STATUS_FONT_SCALE` | `1.0` | 状态文字大小 |
| `SAVE_DIR` | `"screenshots"` | 按 S 保存截图的文件夹 |

### BGM 背景音乐

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `BGM_ENABLED` | `True` | 是否播放BGM，改成 `False` 就静音 |
| `BGM_FILE` | `"bgm.mp3"` | MP3 文件路径，放项目目录下就行 |
| `BGM_VOLUME` | `0.5` | 音量大小，0.0 静音 ~ 1.0 最大声 |

