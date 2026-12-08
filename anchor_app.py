# -*- coding: utf-8 -*-
"""
锚节点 (Anchor, 设备 A) 应用程序

职责：
  1. 作为 TCP 服务器等待目标设备连接；
  2. 收到目标设备的 "start" 命令（携带信号参数）后开始录音并周期性播放频段 A 的 chirp；
  3. 对自己的录音做匹配滤波，检测 "自己的 A 声音" 与 "目标设备的 B 声音" 的到达时刻，
     通过网络实时发送给目标设备；
  4. 接收目标设备算出的测距结果并实时显示。

运行：python anchor_app.py [--port 50007] [--in-dev N] [--out-dev N]
"""
import argparse
import queue
import socket
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

from bb_core import AudioEngine, Config, JsonConn, RateMeter, local_ips, DEFAULT_PORT


class AnchorApp:
    def __init__(self, root, port, in_dev, out_dev):
        self.root = root
        self.port = port
        self.in_dev, self.out_dev = in_dev, out_dev
        self.conn = None
        self.engine = None
        self.ui_q = queue.Queue()        # 其他线程 -> 界面线程 的消息
        self.rate = RateMeter()
        self.last_dist = None
        self.last_result_time = 0.0
        self._build_ui()
        threading.Thread(target=self._server, daemon=True).start()
        self.root.after(50, self._tick)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------------- 界面 ----------------
    def _build_ui(self):
        r = self.root
        r.title("BeepBeep 锚节点 (Anchor)")
        r.geometry("520x520")
        pad = dict(padx=10, pady=4)
        f = ttk.LabelFrame(r, text="网络")
        f.pack(fill="x", **pad)
        ttk.Label(f, text=f"本机 IP: {', '.join(local_ips())}    端口: {self.port}").pack(anchor="w", padx=6)
        self.var_conn = tk.StringVar(value="等待目标设备连接…")
        ttk.Label(f, textvariable=self.var_conn).pack(anchor="w", padx=6)

        f = ttk.LabelFrame(r, text="测距结果（由目标设备计算后回传）")
        f.pack(fill="x", **pad)
        self.var_dist = tk.StringVar(value="--.-- m")
        tk.Label(f, textvariable=self.var_dist, font=("Helvetica", 48, "bold"), fg="#1f5fbf").pack()
        self.var_rate = tk.StringVar(value="刷新率: 0.0 Hz")
        ttk.Label(f, textvariable=self.var_rate).pack()

        f = ttk.LabelFrame(r, text="声学状态")
        f.pack(fill="x", **pad)
        self.var_audio = tk.StringVar(value="音频: 未启动")
        ttk.Label(f, textvariable=self.var_audio, justify="left").pack(anchor="w", padx=6)
        b = ttk.Frame(r)
        b.pack(fill="x", **pad)
        ttk.Button(b, text="停止发声", command=self._stop_engine).pack(side="left")

        f = ttk.LabelFrame(r, text="日志")
        f.pack(fill="both", expand=True, **pad)
        self.log_box = tk.Text(f, height=8, state="disabled")
        self.log_box.pack(fill="both", expand=True)

    def log(self, msg):
        self.ui_q.put(("log", time.strftime("%H:%M:%S ") + msg))

    def _tick(self):
        """界面定时刷新（Tk 只能在主线程更新）"""
        while True:
            try:
                kind, val = self.ui_q.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self.log_box.configure(state="normal")
                self.log_box.insert("end", val + "\n")
                self.log_box.see("end")
                self.log_box.configure(state="disabled")
            elif kind == "conn":
                self.var_conn.set(val)
            elif kind == "error":
                messagebox.showerror("锚节点启动失败", val)
        if self.last_dist is not None:
            stale = time.monotonic() - self.last_result_time > 1.0
            self.var_dist.set(f"{self.last_dist:.2f} m" + (" (过期)" if stale else ""))
        self.var_rate.set(f"刷新率: {self.rate.rate():.1f} Hz")
        e = self.engine
        if e is not None and e.running:
            self.var_audio.set(
                f"音频: 运行中  输入电平 {e.level_db:6.1f} dBFS  丢帧 {e.n_overflow}\n"
                f"自身 A 声音检测: {e.n_events['A']:6d} 次  SNR {e.last_snr['A']:5.1f} dB\n"
                f"对端 B 声音检测: {e.n_events['B']:6d} 次  SNR {e.last_snr['B']:5.1f} dB")
        else:
            self.var_audio.set("音频: 未启动")
        self.root.after(50, self._tick)

    # ---------------- 网络 ----------------
    def _server(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            srv.bind(("0.0.0.0", self.port))
        except OSError as ex:
            # 常见原因：已有另一个 anchor_app（或其他程序）占用了该端口
            msg = (f"无法监听端口 {self.port}：{ex}\n"
                   f"可能已有另一个锚节点程序在运行，请关闭它；\n"
                   f"或换一个端口：python anchor_app.py --port 50008\n"
                   f"（目标设备界面中的端口也要改成相同的值）")
            self.log(msg.replace("\n", " "))
            self.ui_q.put(("conn", f"端口 {self.port} 被占用，未在监听！"))
            self.ui_q.put(("error", msg))
            return
        srv.listen(1)
        self.log(f"监听端口 {self.port}")
        while True:
            sock, addr = srv.accept()
            if self.conn is not None:          # 只服务一个目标设备，新连接替换旧连接
                self.conn.close()
            self.log(f"目标设备已连接: {addr[0]}:{addr[1]}")
            self.ui_q.put(("conn", f"已连接目标设备 {addr[0]}"))
            self.conn = JsonConn(sock, self._on_msg, on_close=lambda a=addr: self._on_disconnect(a))

    def _on_disconnect(self, addr):
        self.log(f"目标设备断开: {addr[0]}")
        self.ui_q.put(("conn", "等待目标设备连接…"))
        self._stop_engine()

    def _on_msg(self, msg):
        t = msg.get("type")
        if t == "start":
            cfg = Config.from_dict(msg["cfg"])
            self._start_engine(cfg)
        elif t == "stop":
            self._stop_engine()
            self.log("收到停止命令")
        elif t == "result":
            self.last_dist = msg["dist"]
            self.last_result_time = time.monotonic()
            self.rate.tick()

    # ---------------- 音频 ----------------
    def _start_engine(self, cfg):
        self._stop_engine()
        conn = self.conn

        def on_event(band, t, snr):   # 检测线程中调用：把检测到的到达时刻发给目标设备
            conn.send({"type": "ev", "band": band, "t": t, "snr": snr})

        try:
            self.engine = AudioEngine(cfg, "A", on_event, self.in_dev, self.out_dev, on_status=self.log)
            self.engine.start()
            self.log(f"开始测距: A 频段 {cfg.a_f0:.0f}-{cfg.a_f1:.0f} Hz, "
                     f"chirp {cfg.chirp_dur * 1000:.0f} ms, 周期 {cfg.period * 1000:.0f} ms")
            conn.send({"type": "started"})
        except Exception as ex:   # 例如声卡不支持该采样率
            self.log(f"音频启动失败: {ex}")
            conn.send({"type": "error", "msg": f"锚节点音频启动失败: {ex}"})
            self.engine = None

    def _stop_engine(self):
        if self.engine is not None:
            self.engine.stop()
            self.engine = None

    def _on_close(self):
        self._stop_engine()
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser(description="BeepBeep 锚节点")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--in-dev", type=int, default=None, help="录音设备编号（python -m sounddevice 查看）")
    ap.add_argument("--out-dev", type=int, default=None, help="播放设备编号")
    args = ap.parse_args()
    root = tk.Tk()
    AnchorApp(root, args.port, args.in_dev, args.out_dev)
    root.mainloop()


if __name__ == "__main__":
    main()
