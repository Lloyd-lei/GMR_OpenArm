#!/usr/bin/env python3
"""
Motion Visualization Frontend Server

启动 Viser 3D 可视化服务器，并监听后端发送的新动作。
前端一直运行，接收后端通过 Socket 发送的动作目录信息。
"""

import json
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import viser

sys.path.insert(0, str(Path(__file__).parent.parent))

from g2h.config import GMR_BODY_MODELS_DIR, ROBOT_XML_DICT, PROJECT_ROOT
from g2h.visualise.robot_viser import MJCFViserPlayer
from g2h.visualise.smplx_viser import SMPLXViserPlayer


class MotionFrontend:
    """动作可视化前端服务器"""
    
    def __init__(
        self,
        viser_port: int = 8080,
        socket_port: int = 9999,
        robot_type: str = "unitree_g1"
    ):
        self.viser_port = viser_port
        self.socket_port = socket_port
        self.robot_type = robot_type
        self.robot_xml = ROBOT_XML_DICT.get(robot_type)
        
        # Viser server
        self.server = None
        self.robot_player = None
        self.smplx_player = None
        
        # Current motion state
        self.current_prompt = "等待动作..."
        self.current_dir = None
        self.is_playing = False
        self.fps = 30
        
        # GUI elements
        self.prompt_label = None
        self.status_label = None
        
        # Threading
        self.lock = threading.Lock()
        self.running = True
        
    def start(self):
        """启动前端服务器"""
        print("=" * 60)
        print("🎬 Motion Visualization Frontend")
        print("=" * 60)
        
        # 启动 Viser 服务器
        self._start_viser()
        
        # 启动 Socket 监听线程
        socket_thread = threading.Thread(target=self._socket_listener, daemon=True)
        socket_thread.start()
        
        print(f"\n✅ 前端已启动!")
        print(f"   🌐 Viser: http://localhost:{self.viser_port}")
        print(f"   📡 Socket: localhost:{self.socket_port}")
        print(f"\n等待后端发送动作...")
        
        # 主循环 - 播放动画
        self._animation_loop()
        
    def _start_viser(self):
        """初始化 Viser 服务器"""
        self.server = viser.ViserServer(port=self.viser_port)
        self.server.scene.set_up_direction("+y")
        self.server.scene.add_grid("/grid", plane="xz")
        
        # 添加 GUI 元素
        with self.server.gui.add_folder("Motion Info"):
            self.prompt_label = self.server.gui.add_text(
                "Prompt",
                initial_value=self.current_prompt,
                disabled=True
            )
            self.status_label = self.server.gui.add_text(
                "Status",
                initial_value="⏳ 等待动作",
                disabled=True
            )
            
        # 添加控制按钮
        with self.server.gui.add_folder("Controls"):
            self.pause_button = self.server.gui.add_button("⏸️ 暂停/播放")
            
            @self.pause_button.on_click
            def _(_):
                self.is_playing = not self.is_playing
                
    def _socket_listener(self):
        """Socket 监听线程"""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('localhost', self.socket_port))
        sock.listen(1)
        
        while self.running:
            try:
                conn, addr = sock.accept()
                data = conn.recv(4096).decode('utf-8')
                conn.close()
                
                if data:
                    msg = json.loads(data)
                    if msg.get('action') == 'load':
                        self._load_motion(msg['dir'], msg['prompt'])
                        
            except Exception as e:
                if self.running:
                    print(f"Socket error: {e}")
                    
    def _load_motion(self, motion_dir: str, prompt: str):
        """加载新动作"""
        motion_path = Path(motion_dir)
        
        print(f"\n📥 收到新动作: {prompt}")
        print(f"   目录: {motion_dir}")
        
        with self.lock:
            self.is_playing = False
            time.sleep(0.1)  # 等待动画循环暂停
            
            # 查找动作文件
            gmr_dir = motion_path / "gmr"
            cvt_dir = motion_path / "cvt"
            
            pkl_files = sorted(gmr_dir.glob("*.pkl")) if gmr_dir.exists() else []
            npz_files = sorted(cvt_dir.glob("*.npz")) if cvt_dir.exists() else []
            
            if not pkl_files:
                print(f"   ❌ 未找到机器人动作文件")
                return
                
            robot_file = pkl_files[0]
            smplx_file = npz_files[0] if npz_files else None
            
            print(f"   🤖 机器人动作: {robot_file.name}")
            if smplx_file:
                print(f"   👤 SMPLX 动作: {smplx_file.name}")
            
            # 清除旧的可视化
            self._clear_scene()
            
            # 加载机器人动作
            try:
                self.robot_player = MJCFViserPlayer(
                    xml_path=self.robot_xml,
                    server=self.server
                )
                self.robot_player.load_anim(robot_file)
                self.robot_player.set_position([1, 0.7, 0])
                self.fps = self.robot_player.fps
            except Exception as e:
                print(f"   ❌ 加载机器人失败: {e}")
                self.robot_player = None
            
            # 加载 SMPLX 动作
            if smplx_file and smplx_file.exists():
                try:
                    self.smplx_player = SMPLXViserPlayer(
                        smplx_model_path=GMR_BODY_MODELS_DIR,
                        server=self.server
                    )
                    self.smplx_player.load_anim(str(smplx_file))
                    self.smplx_player.set_position([0, 0, 0])
                except Exception as e:
                    print(f"   ⚠️ 加载 SMPLX 失败: {e}")
                    self.smplx_player = None
            else:
                self.smplx_player = None
            
            # 更新状态
            self.current_prompt = prompt
            self.current_dir = motion_dir
            
            # 更新 GUI
            if self.prompt_label:
                self.prompt_label.value = prompt
            if self.status_label:
                self.status_label.value = "▶️ 播放中"
            
            self.is_playing = True
            print(f"   ✅ 动作已加载，开始播放")
            
    def _clear_scene(self):
        """清除场景中的动作"""
        # 删除旧的机器人和 SMPLX
        if self.robot_player:
            try:
                self.server.scene.remove("/robot_root")
            except:
                pass
            self.robot_player = None
            
        if self.smplx_player:
            try:
                self.server.scene.remove("/smplx_root")
            except:
                pass
            self.smplx_player = None
            
    def _animation_loop(self):
        """动画主循环"""
        try:
            while self.running:
                t0 = time.time()
                
                if self.is_playing:
                    with self.lock:
                        # 更新机器人帧
                        if self.robot_player:
                            self.robot_player.get_frame(self.robot_player.cur_frame)
                            self.robot_player.cur_frame += 1
                            if self.robot_player.cur_frame >= self.robot_player.T:
                                self.robot_player.cur_frame = 0
                        
                        # 更新 SMPLX 帧
                        if self.smplx_player:
                            self.smplx_player.get_frame(self.smplx_player.cur_frame)
                            self.smplx_player.cur_frame += 1
                            if self.smplx_player.cur_frame >= self.smplx_player.T:
                                self.smplx_player.cur_frame = 0
                
                # 控制帧率
                dt = 1.0 / self.fps
                sleep_time = dt - (time.time() - t0)
                if sleep_time > 0:
                    time.sleep(sleep_time)
                    
        except KeyboardInterrupt:
            print("\n\n🛑 前端已停止")
            self.running = False


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Motion Visualization Frontend")
    parser.add_argument("--viser-port", type=int, default=8080, help="Viser server port")
    parser.add_argument("--socket-port", type=int, default=9999, help="Socket server port")
    parser.add_argument("--robot", type=str, default="unitree_g1", help="Robot type")
    
    args = parser.parse_args()
    
    frontend = MotionFrontend(
        viser_port=args.viser_port,
        socket_port=args.socket_port,
        robot_type=args.robot
    )
    
    frontend.start()


if __name__ == "__main__":
    main()








