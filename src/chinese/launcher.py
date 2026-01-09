#!/usr/bin/env python3
"""
统一管理 kokoro-onnx-fastapi 项目的启动和停止
包含 FastAPI 后端服务 (端口 8210) 和 Gradio 前端界面 (端口 7860)
"""

import os
import sys
import time
import signal
import subprocess
import argparse
import socket
from typing import List, Dict


def check_port_in_use(port: int) -> bool:
    """检查指定端口是否被占用"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.connect(('localhost', port))
            return True
        except ConnectionRefusedError:
            return False


def kill_process_on_port(port: int) -> bool:
    """终止占用指定端口的进程"""
    try:
        # 获取占用端口的进程ID
        result = subprocess.run(['lsof', '-ti', f'tcp:{port}'], 
                                stdout=subprocess.PIPE, 
                                stderr=subprocess.PIPE, 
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
        return False


def start_service(service_name: str, script_path: str, port: int) -> subprocess.Popen:
    """启动指定的服务"""
    print(f"正在启动 {service_name} 服务 (端口 {port})...")
    
    # 检查端口是否被占用，如果是则终止占用进程
    if check_port_in_use(port):
        print(f"检测到端口 {port} 被占用，正在终止占用进程...")
        kill_process_on_port(port)
        time.sleep(2)  # 等待端口释放
    
    # 启动服务进程
    process = subprocess.Popen([sys.executable, script_path], 
                              stdout=subprocess.PIPE, 
                              stderr=subprocess.STDOUT, 
                              universal_newlines=True,
                              cwd=os.path.dirname(script_path))
    
    # 等待服务启动
    start_time = time.time()
    while time.time() - start_time < 30:  # 最多等待30秒
        if check_port_in_use(port):
            print(f"{service_name} 服务已在端口 {port} 上启动")
            return process
        time.sleep(1)
    
    print(f"{service_name} 服务启动超时")
    return process


def stop_service(service_name: str, port: int) -> bool:
    """停止指定的服务"""
    print(f"正在停止 {service_name} 服务 (端口 {port})...")
    return kill_process_on_port(port)


def monitor_services(processes: Dict[str, subprocess.Popen]):
    """监控服务进程状态"""
    while True:
        all_alive = True
        for service_name, process in processes.items():
            if process.poll() is not None:
                print(f"{service_name} 服务已退出，返回码: {process.returncode}")
                all_alive = False
        
        if not all_alive:
            break
            
        time.sleep(5)  # 每5秒检查一次


def start_both_services():
    """同时启动 FastAPI 和 Gradio 服务"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    main_py_path = os.path.join(base_dir, "main.py")
    gradio_py_path = os.path.join(base_dir, "gradio_app.py")
    
    # 检查文件是否存在
    if not os.path.exists(main_py_path):
        print(f"错误: {main_py_path} 不存在")
        return False
    
    if not os.path.exists(gradio_py_path):
        print(f"错误: {gradio_py_path} 不存在")
        return False
    
    print("开始启动 FastAPI 和 Gradio 服务...")
    
    # 启动 FastAPI 服务 (端口 8210)
    fastapi_process = start_service("FastAPI", main_py_path, 8210)
    
    # 等待 FastAPI 服务完全启动
    time.sleep(5)
    
    # 启动 Gradio 服务 (端口 7860)
    gradio_process = start_service("Gradio", gradio_py_path, 7860)
    
    processes = {
        "FastAPI (8210)": fastapi_process,
        "Gradio (7860)": gradio_process
    }
    
    print("\n服务启动完成!")
    print("FastAPI 服务: http://localhost:8210")
    print("Gradio 界面: http://localhost:7860")
    print("\n按 Ctrl+C 停止所有服务")
    
    try:
        monitor_services(processes)
    except KeyboardInterrupt:
        print("\n接收到中断信号，正在停止所有服务...")
        stop_all_services()


def stop_all_services():
    """停止所有服务"""
    print("正在停止所有服务...")
    stop_service("FastAPI", 8210)
    stop_service("Gradio", 7860)
    print("所有服务已停止")


def status_check():
    """检查服务状态"""
    fastapi_running = check_port_in_use(8210)
    gradio_running = check_port_in_use(7860)
    
    print("服务状态:")
    print(f"FastAPI (8210): {'运行中' if fastapi_running else '已停止'}")
    print(f"Gradio (7860): {'运行中' if gradio_running else '已停止'}")


def main():
    parser = argparse.ArgumentParser(description='统一管理 kokoro-onnx-fastapi 项目的启动和停止')
    parser.add_argument('action', 
                       choices=['start', 'stop', 'restart', 'status'], 
                       help='执行的操作: start(启动), stop(停止), restart(重启), status(状态)')
    
    args = parser.parse_args()
    
    if args.action == 'start':
        start_both_services()
    elif args.action == 'stop':
        stop_all_services()
    elif args.action == 'restart':
        print("正在重启服务...")
        stop_all_services()
        time.sleep(3)
        start_both_services()
    elif args.action == 'status':
        status_check()


if __name__ == "__main__":
    main()