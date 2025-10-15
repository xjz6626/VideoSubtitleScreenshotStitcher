import os
import time
import threading
import keyboard
import numpy as np
import cv2
import easyocr
from mss import mss
from PIL import Image

# --- 用户配置区 ---
HOTKEY = 'ctrl+alt+s'
EXIT_HOTKEY = 'ctrl+alt+q'
OUTPUT_DIR = 'captures'
SUBTITLE_AREA = {"top": 1755, "left": 0, "width": 3839, "height": 371}

# ======================= [重要调整] 语言配置选项 (请根据需要三选一) =======================
# EasyOCR 库限制了繁体中文模型不能与其他亚洲语言模型同时加载。
# 因此，请根据您观看视频的字幕，选择下面的一组配置来使用。
# 方法：去掉您想用的那一行前面的 # 号，并确保其他行有 # 号。

# 选项1: 用于识别【简体中文、日语、英语】(这是最常用的组合)
LANGUAGES = ['ch_sim', 'en']

# 选项2: 用于识别【繁体中文、英语】
#LANGUAGES = ['ch_tra', 'en']

# 选项3: 仅用于识别【日语、英语】
# LANGUAGES = ['ja', 'en']
# ====================================================================================

MIN_TEXT_LENGTH = 2
OCR_INTERVAL = 0.5 


# 全局变量
is_recording = False
captured_frames = []


def exit_program():
    """定义一个干净退出程序的函数"""
    print("\n收到退出指令，正在关闭程序...")
    os._exit(0)


def stitch_images_optimized():
    """优化的拼接逻辑"""
    if not captured_frames:
        print("没有捕获到任何帧。")
        return

    print(f"开始优化拼接 {len(captured_frames)} 张图片...")
    
    first_image = Image.open(captured_frames[0])
    images_to_stitch = [first_image]
    
    crop_box = (
        SUBTITLE_AREA['left'],
        SUBTITLE_AREA['top'],
        SUBTITLE_AREA['left'] + SUBTITLE_AREA['width'],
        SUBTITLE_AREA['top'] + SUBTITLE_AREA['height']
    )
    
    for frame_path in captured_frames[1:]:
        img = Image.open(frame_path)
        subtitle_crop = img.crop(crop_box)
        images_to_stitch.append(subtitle_crop)

    total_width = first_image.width
    total_height = sum(img.height for img in images_to_stitch)
    
    stitched_image = Image.new('RGB', (total_width, total_height))
    
    current_height = 0
    for i, img in enumerate(images_to_stitch):
        paste_position_x = (total_width - img.width) // 2
        stitched_image.paste(img, (paste_position_x, current_height))
        current_height += img.height
        
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(OUTPUT_DIR, f'stitched_output_{timestamp}.png')
    stitched_image.save(output_path)
    print(f"拼接完成！图片已保存至: {output_path}")

    for frame_path in captured_frames:
        try:
            os.remove(frame_path)
        except OSError as e:
            print(f"Error removing file {frame_path}: {e}")
    captured_frames.clear()


def recording_thread():
    """最终修正版录制线程"""
    global is_recording, captured_frames
    
    session_dir = os.path.join(OUTPUT_DIR, "temp_" + str(int(time.time())))
    if not os.path.exists(session_dir):
        os.makedirs(session_dir)

    print(f"正在加载OCR模型: {LANGUAGES} (首次加载新语言会自动下载)...")
    reader = easyocr.Reader(LANGUAGES, gpu=False) 
    print("OCR模型加载完毕。")

    with mss() as sct:
        try:
            monitor = sct.monitors[1]
        except IndexError:
            monitor = sct.monitors[0]

        full_screen_img_data = sct.grab(monitor)
        first_frame_path = os.path.join(session_dir, "frame_0.png")
        Image.frombytes("RGB", full_screen_img_data.size, full_screen_img_data.bgra, "raw", "BGRX").save(first_frame_path)
        captured_frames.append(first_frame_path)
        print("已捕获第一帧作为背景。")
        frame_count = 1
        
        print("正在分析第一帧的字幕...")
        first_frame_np = np.array(full_screen_img_data)
        y1 = SUBTITLE_AREA['top'] - monitor['top']
        y2 = y1 + SUBTITLE_AREA['height']
        x1 = SUBTITLE_AREA['left'] - monitor['left']
        x2 = x1 + SUBTITLE_AREA['width']
        subtitle_img_np = first_frame_np[y1:y2, x1:x2]
        
        results = reader.readtext(subtitle_img_np, detail=0)
        last_recognized_text = "".join(results).strip().replace(" ", "")
        
        if last_recognized_text:
             print(f"第一帧包含字幕: {last_recognized_text}")
        else:
             print("第一帧不包含字幕。")

        while is_recording:
            full_frame_raw = sct.grab(monitor)
            full_frame_np = np.array(full_frame_raw)

            subtitle_img_np = full_frame_np[y1:y2, x1:x2]

            results = reader.readtext(subtitle_img_np, detail=0)
            current_text = "".join(results).strip().replace(" ", "")

            if len(current_text) > MIN_TEXT_LENGTH and current_text != last_recognized_text:
                print(f"识别到新字幕: {current_text}")
                
                frame_path = os.path.join(session_dir, f"frame_{frame_count}.png")
                Image.frombytes("RGB", full_frame_raw.size, full_frame_raw.bgra, "raw", "BGRX").save(frame_path)
                captured_frames.append(frame_path)
                
                last_recognized_text = current_text
                frame_count += 1
            
            time.sleep(OCR_INTERVAL)

    print("录制结束。")
    stitch_images_optimized()

def toggle_recording():
    global is_recording
    if not is_recording:
        is_recording = True
        print(f"录制开始！再次按下 {HOTKEY} 停止。")
        thread = threading.Thread(target=recording_thread)
        thread.start()
    else:
        is_recording = False

def main():
    """主函数"""
    print("字幕截图拼接工具已启动。")
    print(f" - 开始/停止录制: {HOTKEY}")
    print(f" - 退出程序: {EXIT_HOTKEY}")
    print("请确保已正确配置 SUBTITLE_AREA 区域！")
    
    keyboard.add_hotkey(HOTKEY, toggle_recording)
    keyboard.add_hotkey(EXIT_HOTKEY, exit_program)
    
    keyboard.wait()

if __name__ == '__main__':
    main()