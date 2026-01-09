import gradio as gr
import requests
import tempfile
import os
import socket
import subprocess
import signal
import json
from typing import Optional


class GradioInterface:
    def __init__(self, api_url: str = "http://localhost:8210"):
        self.api_url = api_url

    def generate_speech(
            self,
            text: str,
            voice: str,
            speed: float = 1.0,
            filename: Optional[str] = None,
            audio_format: str = "wav"
    ) -> str:
        """
        调用 FastAPI 后端生成语音
        """
        if not text:
            return None

        payload = {
            "text": text,
            "voice": voice,
            "speed": speed
        }

        if filename:
            payload["filename"] = filename

        # 添加音频格式到payload
        payload["format"] = audio_format

        try:
            response = requests.post(
                f"{self.api_url}/generate-speech/",
                json=payload,
                headers={"Content-Type": "application/json"}
            )

            if response.status_code == 200:
                # 保存音频文件到 generated_audio 目录
                os.makedirs("generated_audio", exist_ok=True)

                # 生成唯一的文件名
                import uuid
                unique_filename = f"generated_audio/{uuid.uuid4().hex}.{audio_format}"

                with open(unique_filename, "wb") as audio_file:
                    audio_file.write(response.content)

                return unique_filename
            else:
                raise gr.Error(f"API 请求失败: {response.status_code} - {response.text}")

        except Exception as e:
            raise gr.Error(f"请求过程中发生错误: {str(e)}")


def check_port_in_use(port):
    """检查指定端口是否被占用"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.connect(('localhost', port))
            return True
        except ConnectionRefusedError:
            return False


def kill_process_on_port(port):
    """终止占用指定端口的进程"""
    try:
        # 获取占用端口的进程ID
        result = subprocess.run(['lsof', '-ti', f'tcp:{port}'], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True)
        if result.returncode == 0 and result.stdout.strip():
            pids = result.stdout.strip().split('\n')
            for pid in pids:
                if pid:
                    print(f"正在终止占用端口 {port} 的进程 PID: {pid}")
                    os.kill(int(pid), signal.SIGTERM)
                    # 等待进程结束
                    try:
                        os.waitpid(int(pid), 0)
                    except OSError:
                        # 进程可能已经结束
                        pass
            return True
        else:
            print(f"端口 {port} 当前没有被占用")
            return False
    except Exception as e:
        print(f"尝试终止端口 {port} 上的进程时出现错误: {e}")
        # 尝试使用更简单的方式终止进程
        try:
            subprocess.run(['killall', '-9', 'python'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
            print("已尝试使用 killall 命令终止 Python 进程")
        except Exception:
            pass
        return False


def create_gradio_app():
    # 创建 Gradio 界面实例
    interface = GradioInterface()

    with gr.Blocks(title="Kokoro 中文语音合成", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# <center> kokoro-onnx-fastapi </center>")
        gr.Markdown("### <center> 基于 Kokoro ONNX 模型的中文语音合成 </center>")

        with gr.Row():
            with gr.Column():
                text_input = gr.TextArea(
                    label="输入文本",
                    placeholder="请输入要转换为语音的中文文本...",
                    lines=5
                )

                # 从 choices.json 加载声音选项
                with open("choices.json", "r", encoding="utf-8") as f:
                    choices_data = json.load(f)
                    all_voice_choices = choices_data.get("choices", ["zf_001"])  # 完整列表
                    
                # 默认只显示前10个声音选项
                initial_voice_choices = all_voice_choices[:10]
                
                # 如果超过10个选项，则添加“显示更多”选项
                if len(all_voice_choices) > 10:
                    initial_voice_choices.append("显示更多...")

                voice_dropdown = gr.Dropdown(
                    choices=initial_voice_choices,
                    value=all_voice_choices[0] if all_voice_choices else "zf_001",
                    label="选择声音"
                )
                
                # 用于存储完整声音列表的隐藏组件
                all_voices_json = gr.JSON(value={"all_voices": all_voice_choices}, visible=False)
                
                # 隐藏字段用于标识是否已显示全部选项
                show_all_state = gr.State(value=False)

                speed_slider = gr.Slider(
                    minimum=0.5,
                    maximum=2.0,
                    value=1.0,
                    step=0.1,
                    label="语速"
                )

                filename_input = gr.Textbox(
                    label="文件名（可选）",
                    placeholder="输入生成音频的文件名（不含扩展名）"
                )

                format_dropdown = gr.Dropdown(
                    choices=["wav", "mp3", "flac"],
                    value="wav",
                    label="音频格式"
                )

                # 显示更多语音的按钮
                show_more_btn = gr.Button("显示更多语音", variant="secondary")
                
                generate_btn = gr.Button("🔊 生成语音", variant="primary")

            with gr.Column():
                audio_output = gr.Audio(label="播放音频", type="filepath")

        # 处理显示更多语音按钮的点击事件
        def show_all_voices(all_voices_data):
            all_voices_list = all_voices_data.get("all_voices", ["zf_001"])
            return gr.update(choices=all_voices_list, value=all_voices_list[0])
        
        show_more_btn.click(
            fn=show_all_voices,
            inputs=[all_voices_json],
            outputs=[voice_dropdown]
        )
        
        # 处理下拉框选择事件，如果选择"显示更多..."，则更新选项
        def on_voice_change(voice_selection, all_voices_data):
            if voice_selection == "显示更多...":
                all_voices_list = all_voices_data.get("all_voices", ["zf_001"])
                return gr.update(choices=all_voices_list, value=all_voices_list[0])
            return gr.update(value=voice_selection)
        
        voice_dropdown.change(
            fn=on_voice_change,
            inputs=[voice_dropdown, all_voices_json],
            outputs=[voice_dropdown]
        )
        
        # 事件处理
        generate_btn.click(
            fn=interface.generate_speech,
            inputs=[text_input, voice_dropdown, speed_slider, filename_input, format_dropdown],
            outputs=audio_output
        )

        # 示例文本
        gr.Examples(
            examples=[
                ["你好，欢迎使用 Kokoro 语音合成服务！", "zf_001", 1.0, "hello", "wav"],
                ["今天天气真不错，适合出去走走。", "zf_001", 1.2, "weather", "mp3"],
                ["Gradio 界面让语音合成变得更加简单。", "zf_001", 0.8, "gradio_demo", "flac"]
            ],
            inputs=[text_input, voice_dropdown, speed_slider, filename_input, format_dropdown]
        )

        gr.Markdown("### 使用说明")
        gr.Markdown("- 在文本框中输入要转换为语音的中文文本")
        gr.Markdown("- 选择声音类型（当前默认为 zf_001）")
        gr.Markdown("- 调整语速（0.5-2.0之间）")
        gr.Markdown("- 可选择性输入文件名以缓存音频")
        gr.Markdown("- 点击“生成语音”按钮生成音频")

    return demo


if __name__ == "__main__":
    # 检查端口 7860 是否被占用，如果是则终止占用进程
    if check_port_in_use(7860):
        print("检测到端口 7860 被占用，正在终止占用进程...")
        kill_process_on_port(7860)
        # 等待一段时间让端口释放
        import time

        time.sleep(2)

    app = create_gradio_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)