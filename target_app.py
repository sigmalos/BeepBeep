# -*- coding: utf-8 -*-
"""
目标设备 (Target, 设备 B) 应用程序

职责：
  1. 连接锚节点，点击 "开始测距" 时把信号参数发给锚节点，双方同时开始收发声波；
  2. 本机录音并检测 "锚节点的 A 声音" 和 "自己的 B 声音" 的到达时刻；
  3. 结合锚节点通过网络发来的检测事件，按 BeepBeep 公式实时计算距离并显示、回传给锚节点；
  4. 实验辅助：填写真实距离和标签后自动统计绝对误差均值/方差，并把每次结果写入 logs/*.csv；
     可用已知距离一键校准修正常数 (dAA+dBB)/2。

运行：python target_app.py --anchor <锚节点IP> [信号参数...]
      全部参数见 python target_app.py -h
"""
import argparse
import csv
import json
import os
import queue
import socket
import sys
import time
import tkinter as tk
from collections import deque
from tkinter import ttk, messagebox

import numpy as np

from bb_core import (AudioEngine, JsonConn, RangeEstimator, RateMeter, DEFAULT_PORT,
                     add_config_args, config_from_args)

HERE = os.path.dirname(os.path.abspath(__file__))
CALIB_FILE = os.path.join(HERE, "calib.json")
LOG_DIR = os.path.join(HERE, "logs")


class TargetApp:
    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.cfg = config_from_args(args)
        # 若命令行没有显式给出 --offset，则使用上次校准保存的修正常数
        if "--offset" not in sys.argv and os.path.exists(CALIB_FILE):
            with open(CALIB_FILE) as f:
                self.cfg.offset = json.load(f)["offset"]
        self.conn = None
        self.engine = None
        self.est = None
        self.running = False
        self.ui_q = queue.Queue()
        self.rate = RateMeter()
        self.raw = deque(maxlen=200)        # 最近的原始测距值（用于平滑和校准）
        self.plot = deque()                 # (时间, 平滑距离) 用于绘制曲线
        self.errs = []                      # 当前统计窗口内的绝对误差
        self.csv_f = None
        self.csv_w = None
        self._build_ui()
        self.root.after(40, self._tick)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------------- 界面 ----------------
    def _build_ui(self):
        r = self.root
        r.title("BeepBeep 目标设备 (Target)")
        r.geometry("640x760")
        pad = dict(padx=10, pady=4)

        f = ttk.LabelFrame(r, text="连接锚节点")
        f.pack(fill="x", **pad)
        ttk.Label(f, text="锚节点 IP").pack(side="left", padx=4)
        self.var_ip = tk.StringVar(value=self.args.anchor)
        ttk.Entry(f, textvariable=self.var_ip, width=16).pack(side="left")
        ttk.Label(f, text="端口").pack(side="left", padx=4)
        self.var_port = tk.StringVar(value=str(self.args.port))
        ttk.Entry(f, textvariable=self.var_port, width=7).pack(side="left")

        b = ttk.Frame(r)
        b.pack(fill="x", **pad)
        self.btn_start = ttk.Button(b, text="开始测距", command=self.start)
        self.btn_start.pack(side="left", expand=True, fill="x", padx=4)
        self.btn_stop = ttk.Button(b, text="结束测距", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", expand=True, fill="x", padx=4)

        f = ttk.LabelFrame(r, text="测距结果")
        f.pack(fill="x", **pad)
        self.var_dist = tk.StringVar(value="--.-- m")
        tk.Label(f, textvariable=self.var_dist, font=("Helvetica", 54, "bold"), fg="#c0392b").pack()
        self.var_info = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.var_info, justify="left").pack(anchor="w", padx=6)
        self.canvas = tk.Canvas(f, height=170, bg="white")
        self.canvas.pack(fill="x", padx=6, pady=4)

        f = ttk.LabelFrame(r, text="实验记录（可选）")
        f.pack(fill="x", **pad)
        row = ttk.Frame(f)
        row.pack(fill="x")
        ttk.Label(row, text="真实距离(m)").pack(side="left", padx=4)
        self.var_truth = tk.StringVar(value="")
        ttk.Entry(row, textvariable=self.var_truth, width=8).pack(side="left")
        ttk.Label(row, text="标签").pack(side="left", padx=4)
        self.var_label = tk.StringVar(value="")
        ttk.Entry(row, textvariable=self.var_label, width=14).pack(side="left")
        ttk.Button(row, text="清空统计", command=self._clear_stats).pack(side="left", padx=4)
        ttk.Button(row, text="用真实距离校准", command=self._calibrate).pack(side="left", padx=4)
        self.var_stats = tk.StringVar(value="填写真实距离后自动统计绝对误差")
        ttk.Label(f, textvariable=self.var_stats).pack(anchor="w", padx=6)
        self.var_offset = tk.StringVar(value=f"修正常数 offset = {self.cfg.offset:+.3f} m")
        ttk.Label(f, textvariable=self.var_offset).pack(anchor="w", padx=6)

        f = ttk.LabelFrame(r, text="日志")
        f.pack(fill="both", expand=True, **pad)
        self.log_box = tk.Text(f, height=6, state="disabled")
        self.log_box.pack(fill="both", expand=True)

    def log(self, msg):
        self.ui_q.put(("log", time.strftime("%H:%M:%S ") + msg))

    # ---------------- 开始 / 结束 ----------------
    def start(self):
        if self.running:
            return
        try:
            self._connect()
        except OSError as ex:
            messagebox.showerror("连接失败", f"无法连接锚节点 {self.var_ip.get()}:{self.var_port.get()}\n{ex}")
            return
        cfg = self.cfg
        self.est = RangeEstimator(cfg)
        self.raw.clear()
        self.plot.clear()
        self._open_csv()
        try:
            self.engine = AudioEngine(cfg, "B", self._on_local_event, self.args.in_dev,
                                      self.args.out_dev, on_status=self.log)
            self.engine.start()
        except Exception as ex:
            messagebox.showerror("音频错误", str(ex))
            self.engine = None
            return
        # 把信号参数发给锚节点，保证两端使用相同的 chirp 设计
        self.conn.send({"type": "start", "cfg": cfg.to_dict()})
        self.running = True
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.log(f"开始测距: B 频段 {cfg.b_f0:.0f}-{cfg.b_f1:.0f} Hz, chirp {cfg.chirp_dur * 1000:.0f} ms, "
                 f"周期 {cfg.period * 1000:.0f} ms, 声速 {cfg.c:.1f} m/s")

    def stop(self):
        if self.conn is not None:
            self.conn.send({"type": "stop"})
        if self.engine is not None:
            self.engine.stop()
            self.engine = None
        self.running = False
        if self.csv_f:
            self.csv_w = None   # 先置空：队列中残留的结果不再写入已关闭的文件
            self.csv_f.close()
            self.csv_f = None
            self.log("本次结果已保存到 " + os.path.relpath(self.csv_path, HERE))
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")

    def _connect(self):
        if self.conn is not None and self.conn.alive:
            return
        sock = socket.create_connection((self.var_ip.get().strip(), int(self.var_port.get())), timeout=3)
        sock.settimeout(None)
        self.conn = JsonConn(sock, self._on_msg, on_close=self._on_disconnect)
        self.log(f"已连接锚节点 {self.var_ip.get()}")

    def _on_disconnect(self):
        self.log("与锚节点的连接已断开")
        self.ui_q.put(("disconnected", None))

    # ---------------- 数据处理 ----------------
    def _on_msg(self, msg):
        """网络线程：锚节点发来的消息"""
        t = msg.get("type")
        if t == "ev" and self.running and self.est is not None:
            self._handle(self.est.add_event("anchor", msg["band"], msg["t"], msg["snr"]))
        elif t == "started":
            self.log("锚节点已开始发声")
        elif t == "error":
            self.log(msg.get("msg", "锚节点错误"))

    def _on_local_event(self, band, t, snr):
        """检测线程：本机录音中检测到的事件"""
        if self.running and self.est is not None:
            self._handle(self.est.add_event("target", band, t, snr))

    def _handle(self, results):
        for r in results:
            self.ui_q.put(("result", r))
            if self.conn is not None:
                self.conn.send({"type": "result", "dist": r["dist"]})

    def _tick(self):
        """界面线程：处理结果、刷新显示"""
        now = time.monotonic()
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
            elif kind == "disconnected" and self.running:
                self.stop()
            elif kind == "result":
                self._on_result(val, now)
        self._refresh(now)
        self.root.after(40, self._tick)

    def _on_result(self, r, now):
        self.raw.append(r["dist"])
        smooth = float(np.median(list(self.raw)[-5:]))   # 5 点中值滤波，抑制偶发错误配对
        self.rate.tick(now)
        self.plot.append((now, smooth))
        self.var_dist.set(f"{smooth:.2f} m")
        truth = self._truth()
        if truth is not None:
            self.errs.append(abs(r["dist"] - truth))
        if self.csv_w:
            c = self.cfg
            self.csv_w.writerow([f"{time.time():.3f}", f"{r['t']:.4f}", f"{r['dist']:.4f}", f"{smooth:.4f}",
                                 "" if truth is None else truth, self.var_label.get(),
                                 f"{r['snr_a']:.1f}", f"{r['snr_b']:.1f}",
                                 c.chirp_dur, c.a_f0, c.a_f1, c.b_f0, c.b_f1, c.period, c.volume, f"{c.offset:.4f}"])

    def _refresh(self, now):
        st = self.est.status() if self.est else {"A": False, "B": False}
        lk = lambda b: "已锁定" if st[b] else "搜索中"
        e = self.engine
        audio = (f"输入电平 {e.level_db:6.1f} dBFS  丢帧 {e.n_overflow}  "
                 f"A检测 {e.n_events['A']} (SNR {e.last_snr['A']:.1f} dB)  "
                 f"B检测 {e.n_events['B']} (SNR {e.last_snr['B']:.1f} dB)") if e else "音频未启动"
        raw = f"{self.raw[-1]:.3f} m" if self.raw else "--"
        self.var_info.set(f"原始值 {raw}   刷新率 {self.rate.rate(now):.1f} Hz   "
                          f"A配对 {lk('A')}  B配对 {lk('B')}\n{audio}")
        if self.errs:
            a = np.array(self.errs)
            self.var_stats.set(f"样本数 {len(a)}   |误差| 均值 {a.mean() * 100:.2f} cm   "
                               f"方差 {a.var() * 1e4:.2f} cm²   最大 {a.max() * 100:.1f} cm")
        self._draw_plot(now)

    def _draw_plot(self, now):
        """在画布上绘制最近 10 秒的距离曲线"""
        cv = self.canvas
        cv.delete("all")
        while self.plot and now - self.plot[0][0] > 10:
            self.plot.popleft()
        w, h = cv.winfo_width(), cv.winfo_height()
        if len(self.plot) < 2 or w < 10:
            cv.create_text(w / 2, h / 2, text="最近 10 秒距离曲线", fill="#999")
            return
        ys = [p[1] for p in self.plot]
        lo, hi = min(ys) - 0.1, max(ys) + 0.1
        X = lambda t: 40 + (t - (now - 10)) / 10 * (w - 50)
        Y = lambda v: h - 15 - (v - lo) / (hi - lo) * (h - 30)
        for v in np.linspace(lo, hi, 4):
            cv.create_line(40, Y(v), w - 10, Y(v), fill="#eee")
            cv.create_text(20, Y(v), text=f"{v:.2f}", fill="#666", font=("Helvetica", 9))
        pts = [c for t, v in self.plot for c in (X(t), Y(v))]
        cv.create_line(*pts, fill="#c0392b", width=2)

    # ---------------- 实验辅助 ----------------
    def _truth(self):
        try:
            return float(self.var_truth.get())
        except ValueError:
            return None

    def _clear_stats(self):
        self.errs = []
        self.var_stats.set("统计已清空")

    def _calibrate(self):
        """把设备放在已知距离处，使 offset 满足：中位数(最近测量) = 真实距离"""
        truth = self._truth()
        if truth is None or len(self.raw) < 20:
            messagebox.showinfo("校准", "请先填写真实距离，并在测距运行中积累至少 20 个结果")
            return
        med = float(np.median(list(self.raw)[-60:]))
        self.cfg.offset += truth - med
        with open(CALIB_FILE, "w") as f:
            json.dump({"offset": self.cfg.offset, "truth": truth, "time": time.ctime()}, f)
        self.raw.clear()
        self.errs = []
        self.var_offset.set(f"修正常数 offset = {self.cfg.offset:+.3f} m（已保存到 calib.json）")
        self.log(f"校准完成: offset = {self.cfg.offset:+.4f} m")

    def _open_csv(self):
        os.makedirs(LOG_DIR, exist_ok=True)
        self.csv_path = os.path.join(LOG_DIR, time.strftime("session_%Y%m%d_%H%M%S.csv"))
        self.csv_f = open(self.csv_path, "w", newline="", encoding="utf-8")
        self.csv_w = csv.writer(self.csv_f)
        self.csv_w.writerow(["wall_time", "t_audio", "dist_raw", "dist_smooth", "truth", "label",
                             "snr_a", "snr_b", "chirp_dur", "a_f0", "a_f1", "b_f0", "b_f1",
                             "period", "volume", "offset"])

    def _on_close(self):
        if self.running:
            self.stop()
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser(description="BeepBeep 目标设备")
    ap.add_argument("--anchor", default="127.0.0.1", help="锚节点 IP（也可在界面中填写）")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--in-dev", type=int, default=None, help="录音设备编号（python -m sounddevice 查看）")
    ap.add_argument("--out-dev", type=int, default=None, help="播放设备编号")
    add_config_args(ap)
    args = ap.parse_args()
    root = tk.Tk()
    TargetApp(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
