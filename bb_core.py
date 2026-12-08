# -*- coding: utf-8 -*-
"""
BeepBeep 声波测距 —— 核心算法模块（锚节点与目标设备共用）

整体思路
========
1. 两台设备各自持续录音，同时各自以 "平均周期 P + 随机抖动" 的节奏播放线性调频(chirp)信号：
     锚节点 (Anchor, 即文档中的设备 A) 使用频段 A；目标设备 (Target, 即设备 B) 使用频段 B。
   两个频段不重叠，因此每台设备在自己的录音里能用两个匹配滤波器分别找到
   "自己发的声音" 和 "对方发的声音" 的到达时刻（用录音采样点序号表示，即本地时钟）。

2. 由 BeepBeep 公式：
       D = c/2 * [(tA3 - tA1) - (tB3 - tB1)] + (dAA + dBB)/2
   把它重新组合为：
       thetaA = tB1 - tA1   (同一个 A 声音：目标设备看到的时刻 - 锚节点看到的时刻)
       thetaB = tB3 - tA3   (同一个 B 声音：目标设备看到的时刻 - 锚节点看到的时刻)
       D = c/2 * (thetaA - thetaB) + (dAA + dBB)/2
   thetaA、thetaB 都等于 "两台设备录音时钟的偏差 ± 传播时延"，时钟偏差在相减时被抵消，
   所以两台设备完全不需要时钟同步，只需要知道 "哪两个检测事件是同一个声音"。

3. "同一个声音" 的配对：两台设备播放间隔带随机抖动，两边检测到的同一组声音的
   时间间隔序列是一致的"指纹"。用投票法找到使最多事件对齐的时钟偏差，
   之后逐个事件在该偏差附近 (±几毫秒) 跟踪匹配。

4. 由于两台设备的发声是相互独立、连续进行的（不需要等待对方回应），
   测距刷新率 ≈ 2 / P（每个新匹配的 A 声音或 B 声音都会产生一次测距结果），
   P = 50 ms 时理论可达约 40 Hz，满足 ≥20 Hz 的要求。

模块内容
========
- Config            : 所有可调信号/算法参数
- make_chirp        : 生成加窗线性调频信号及其解析(复数)模板
- Detector          : 流式匹配滤波检测器（互相关 + 噪声自适应阈值 + 最早路径 + 亚采样插值）
- AudioEngine       : 声卡收发（录音流 + 播放流 + 发声调度 + 检测线程）
- BandMatcher       : 单频段事件跨设备配对（投票锁定 + 跟踪）
- RangeEstimator    : 两个频段的配对结果 -> 距离
- JsonConn          : 基于 TCP 的 JSON 行协议，用于两台设备交换检测事件 / 控制命令 / 结果
"""

import json
import math
import queue
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass, asdict, fields

import numpy as np
from scipy.signal import fftconvolve, find_peaks
from scipy.signal.windows import tukey

DEFAULT_PORT = 50007


# ----------------------------------------------------------------------------
# 参数
# ----------------------------------------------------------------------------
@dataclass
class Config:
    fs: int = 48000            # 采样率 (Hz)
    chirp_dur: float = 0.010   # 单个 chirp 时长 (s)
    a_f0: float = 10000.0      # 锚节点(A) chirp 起始频率 (Hz)
    a_f1: float = 13000.0      # 锚节点(A) chirp 终止频率 (Hz)
    b_f0: float = 14000.0      # 目标设备(B) chirp 起始频率 (Hz)
    b_f1: float = 17000.0      # 目标设备(B) chirp 终止频率 (Hz)
    period: float = 0.050      # 平均发声间隔 P (s)
    jitter: float = 0.2        # 间隔随机抖动比例：实际间隔 ∈ [P(1-j), P(1+j)]
    volume: float = 0.5        # 播放幅度 (0~1)
    thr: float = 4.5           # 检测阈值：相关峰 / 相关输出中位数（噪声水平）
    early_ratio: float = 0.5   # 最早路径判定：主峰之前 early_win 内首个超过 ratio*主峰 的峰视为直达径
    early_win: float = 0.003   # 最早路径向前搜索窗口 (s)
    temp: float = 20.0         # 气温 (°C)，用于计算声速
    offset: float = 0.0        # 距离修正常数 (m)，即 (dAA+dBB)/2 及系统偏差，可通过"校准"获得

    @property
    def c(self):
        """声速 (m/s)，随温度变化"""
        return 331.3 + 0.606 * self.temp

    def band(self, name):
        return (self.a_f0, self.a_f1) if name == "A" else (self.b_f0, self.b_f1)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def add_config_args(parser):
    """把 Config 的每个字段注册为命令行参数，便于做参数对比实验"""
    for f in fields(Config):
        parser.add_argument("--" + f.name.replace("_", "-"), dest=f.name,
                            type=type(f.default), default=f.default,
                            help=f"(默认 {f.default})")


def config_from_args(args):
    return Config(**{f.name: getattr(args, f.name) for f in fields(Config)})


# ----------------------------------------------------------------------------
# 信号生成
# ----------------------------------------------------------------------------
def chirp_wave(t, f0, f1, T):
    """在任意时刻 t (s, 可为小数采样点) 上计算加窗线性调频信号 (实信号)。
    瞬时频率 f(t) = f0 + (f1-f0)/T * t，相位 = 2π(f0 t + (f1-f0)/(2T) t²)。
    边缘用 Tukey 窗渐入渐出，避免爆音并降低相关旁瓣。
    """
    t = np.asarray(t, dtype=float)
    k = (f1 - f0) / T
    phase = 2 * np.pi * (f0 * t + 0.5 * k * t * t)
    # 解析形式的 Tukey 窗（alpha=0.3），使仿真时可以在小数采样点上精确取值
    alpha = 0.3
    w = np.ones_like(t)
    edge = alpha * T / 2
    lo = t < edge
    hi = t > T - edge
    w[lo] = 0.5 * (1 - np.cos(np.pi * t[lo] / edge))
    w[hi] = 0.5 * (1 - np.cos(np.pi * (T - t[hi]) / edge))
    w[(t < 0) | (t > T)] = 0.0
    return w * np.cos(phase)


def make_chirp(cfg: Config, band: str):
    """返回 (播放用实信号, 匹配滤波用复数模板)。
    复数模板 = 解析信号 (cos + j·sin)，与录音做互相关后取模即得相关包络，
    不受载波相位影响，峰值更平滑、更易于亚采样插值。
    """
    f0, f1 = cfg.band(band)
    T = cfg.chirp_dur
    n = int(round(T * cfg.fs))
    t = np.arange(n) / cfg.fs
    k = (f1 - f0) / T
    phase = 2 * np.pi * (f0 * t + 0.5 * k * t * t)
    w = tukey(n, 0.3)
    real = (w * np.cos(phase)).astype(np.float32)
    analytic = w * np.exp(1j * phase)
    analytic /= np.linalg.norm(analytic)
    return real, analytic


# ----------------------------------------------------------------------------
# 流式匹配滤波检测器
# ----------------------------------------------------------------------------
class Detector:
    """对连续录音做匹配滤波，输出每个 chirp 的到达时刻（全局采样点序号，浮点）。

    处理方式：每凑够 frame 个新采样点处理一帧（"核心区"），
    为了让跨帧边界的峰也能被正确判断，核心区前后各多取一段 back / fwd 的数据。
    """

    def __init__(self, cfg: Config, bands=("A", "B")):
        self.cfg = cfg
        fs = cfg.fs
        self.templates = {b: make_chirp(cfg, b)[1] for b in bands}
        # 互相关 = 与"时间反转共轭模板"卷积
        self.kernels = {b: np.conj(h[::-1]) for b, h in self.templates.items()}
        self.L = len(next(iter(self.templates.values())))
        self.frame = int(0.05 * fs)                           # 每帧 50 ms
        # 同一声源相邻两个 chirp 的最小间隔为 P(1-jitter)，取其 70% 作为峰之间最小距离
        self.minsep = int(0.7 * cfg.period * (1 - cfg.jitter) * fs)
        self.early = int(cfg.early_win * fs)
        self.fwd = self.minsep
        self.back = self.minsep + self.early + 2
        self.reset()

    def reset(self):
        self.buf = np.zeros(0, dtype=np.float32)   # 缓存的录音
        self.buf_start = 0                          # buf[0] 对应的全局采样序号
        self.total = 0                              # 已收到的采样总数
        self.core = self.back                       # 下一帧核心区的起点（全局序号）
        self.last_peak = {b: -10 ** 12 for b in self.templates}

    def feed(self, x):
        """输入一段新录音，返回检测到的事件列表 [(band, t_float, snr_db), ...]"""
        x = np.asarray(x, dtype=np.float32).ravel()
        self.buf = np.concatenate([self.buf, x])
        self.total += len(x)
        events = []
        need = self.frame + self.fwd + self.L  # 核心区之后还需要的数据量
        while self.total >= self.core + need:
            events.extend(self._process_frame())
            self.core += self.frame
            # 丢弃以后不会再用到的旧数据
            keep_from = self.core - self.back
            drop = keep_from - self.buf_start
            if drop > 0:
                self.buf = self.buf[drop:]
                self.buf_start = keep_from
        events.sort(key=lambda e: e[1])
        return events

    def _process_frame(self):
        seg_start = self.core - self.back
        seg_end = self.core + self.frame + self.fwd + self.L - 1
        x = self.buf[seg_start - self.buf_start: seg_end - self.buf_start]
        out = []
        for band, ker in self.kernels.items():
            # r[k] 表示模板从全局采样点 seg_start+k 开始时与录音的相关值
            r = np.abs(fftconvolve(x, ker, mode="valid"))
            noise = np.median(r) + 1e-12
            peaks, _ = find_peaks(r, height=self.cfg.thr * noise, distance=self.minsep)
            for p in peaks:
                gp = seg_start + p
                if not (self.core <= gp < self.core + self.frame):
                    continue  # 峰不在本帧核心区，由相邻帧负责
                if gp - self.last_peak[band] < self.minsep:
                    continue  # 与上一帧已检测的峰重复
                self.last_peak[band] = gp
                q = self._earliest_path(r, p)
                t = seg_start + q + self._parabolic(r, q)
                snr_db = 20 * math.log10(r[p] / noise)
                out.append((band, float(t), float(snr_db)))
        return out

    def _earliest_path(self, r, p):
        """多径环境中最强峰不一定是直达径（例如设备背对时）。
        在主峰之前 early_win 内寻找首个超过 early_ratio*主峰 的局部峰作为直达径。"""
        lo = max(1, p - self.early)
        level = self.cfg.early_ratio * r[p]
        idx = np.nonzero(r[lo:p + 1] >= level)[0]
        q = lo + int(idx[0]) if len(idx) else p
        while q < p and r[q + 1] > r[q]:   # 爬到该处的局部最大值
            q += 1
        return q

    @staticmethod
    def _parabolic(r, q):
        """三点抛物线插值，得到亚采样精度的峰位置偏移 (-0.5~0.5)"""
        if q <= 0 or q >= len(r) - 1:
            return 0.0
        a, b, c = r[q - 1], r[q], r[q + 1]
        den = a - 2 * b + c
        return 0.0 if den == 0 else float(0.5 * (a - c) / den)


# ----------------------------------------------------------------------------
# 声卡收发
# ----------------------------------------------------------------------------
class AudioEngine:
    """录音 + 周期性发声 + 后台检测。

    role = "A"（锚节点）或 "B"（目标设备），决定自己播放哪个频段的 chirp。
    on_event(band, t, snr_db) 在检测线程中被调用；t 为本机录音的全局采样序号。

    注意：录音流和播放流是两个独立的流。BeepBeep 只使用"录音中检测到的自己的声音"
    作为本机发声时刻，所以播放延迟、录音延迟、两流之间的偏差都不影响结果。
    """

    def __init__(self, cfg: Config, role: str, on_event, in_dev=None, out_dev=None,
                 on_status=None):
        import sounddevice as sd
        self.sd = sd
        self.cfg = cfg
        self.role = role
        self.on_event = on_event
        self.on_status = on_status or (lambda msg: None)
        self.in_dev, self.out_dev = in_dev, out_dev
        self.wave = make_chirp(cfg, role)[0] * cfg.volume
        self.detector = Detector(cfg)
        self.q = queue.Queue()
        self.rng = np.random.default_rng()
        self.running = False
        self.out_pos = 0                      # 播放流已输出的采样数
        self.next_beep = int(0.3 * cfg.fs)    # 下一次发声的播放采样位置
        self.active = []                      # 正在播放中的 chirp 的起始位置
        self.n_overflow = 0
        self.level_db = -120.0                # 输入电平 (dBFS)，用于检查麦克风是否正常工作
        self.n_events = {"A": 0, "B": 0}      # 各频段累计检测次数
        self.last_snr = {"A": 0.0, "B": 0.0}  # 各频段最近一次检测的 SNR (dB)

    # 播放回调：在声卡线程中运行，只做轻量的数组拷贝
    def _out_cb(self, outdata, frames, time_info, status):
        out = np.zeros(frames, dtype=np.float32)
        end = self.out_pos + frames
        while self.next_beep < end:           # 调度落在本块内的新 chirp
            self.active.append(self.next_beep)
            j = self.cfg.jitter
            gap = self.cfg.period * self.rng.uniform(1 - j, 1 + j)
            self.next_beep += int(gap * self.cfg.fs)
        n = len(self.wave)
        still = []
        for s in self.active:                 # 把 chirp 中落在本块的部分叠加进输出
            a, b = max(s, self.out_pos), min(s + n, end)
            if a < b:
                out[a - self.out_pos:b - self.out_pos] += self.wave[a - s:b - s]
            if s + n > end:
                still.append(s)
        self.active = still
        self.out_pos = end
        outdata[:] = out[:, None]   # 单声道信号广播到所有输出声道

    # 录音回调：把数据放入队列，由检测线程处理
    def _in_cb(self, indata, frames, time_info, status):
        if status.input_overflow:
            self.n_overflow += 1  # 录音丢帧会使时间基跳变，配对模块会自动失锁并重新锁定
        x = indata[:, 0].copy()
        self.level_db = 10 * math.log10(float(np.mean(x * x)) + 1e-12)
        self.q.put(x)

    def _worker(self):
        while self.running:
            try:
                x = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            for band, t, snr in self.detector.feed(x):
                self.n_events[band] += 1
                self.last_snr[band] = snr
                self.on_event(band, t, snr)

    def start(self):
        sd = self.sd
        fs = self.cfg.fs
        out_info = sd.query_devices(self.out_dev if self.out_dev is not None else sd.default.device[1])
        out_ch = 1 if out_info["max_output_channels"] < 2 else 2
        self.out_ch = out_ch
        self.running = True
        self.th = threading.Thread(target=self._worker, daemon=True)
        self.th.start()
        self.istream = sd.InputStream(samplerate=fs, channels=1, dtype="float32",
                                      device=self.in_dev, callback=self._in_cb,
                                      latency="high")  # 本方法不依赖低延迟，高延迟更不易丢帧
        self.ostream = sd.OutputStream(samplerate=fs, channels=out_ch, dtype="float32",
                                       device=self.out_dev, callback=self._out_cb,
                                       latency="high")
        self.istream.start()
        self.ostream.start()
        self.on_status(f"音频已启动: fs={fs}, 输出声道={out_ch}")

    def stop(self):
        self.running = False
        for s in ("istream", "ostream"):
            st = getattr(self, s, None)
            if st is not None:
                try:
                    st.stop()
                    st.close()
                except Exception:
                    pass


# ----------------------------------------------------------------------------
# 跨设备事件配对
# ----------------------------------------------------------------------------
class BandMatcher:
    """把同一个频段内 "锚节点检测到的事件" 与 "目标设备检测到的事件" 一一配对。

    对同一个声音 k：theta_k = t_tgt_k - t_anc_k = 时钟偏差 ± 传播时延。
    - 未锁定时：对最近若干事件两两求差，投票找出支持者最多的 theta（随机抖动保证唯一性）。
    - 已锁定时：新事件只在 theta ± tol 内寻找对端事件；每次匹配后更新 theta，
      以跟踪设备移动和两块声卡的采样率漂移。
    - 长时间无法匹配（如录音溢出导致时间基跳变）则自动解锁并重新投票。
    """

    def __init__(self, fs, tol_init=0.001, tol_track=0.003, min_votes=6, keep_s=4.0):
        self.fs = fs
        self.tol_init = tol_init * fs
        self.tol_track = tol_track * fs
        self.min_votes = min_votes
        self.keep = keep_s * fs
        self.anc = []          # 未配对的锚节点事件 [(t, snr)]
        self.tgt = []          # 未配对的目标设备事件 [(t, snr)]
        self.locked = False
        self.theta = 0.0
        self.last_match_anc = 0.0
        self.last_match_tgt = 0.0

    def reset(self):
        self.__init__(self.fs, self.tol_init / self.fs, self.tol_track / self.fs,
                      self.min_votes, self.keep / self.fs)

    def add(self, side, t, snr):
        """side = 'anc' 或 'tgt'；返回新产生的配对 [(theta, t_tgt, snr_anc, snr_tgt)]"""
        lst = self.anc if side == "anc" else self.tgt
        lst.append((t, snr))
        self._prune()
        if not self.locked:
            self._try_lock()
            if not self.locked:
                return []
        return self._match_all()

    def _prune(self):
        if self.anc:
            lim = self.anc[-1][0] - self.keep
            self.anc = [e for e in self.anc if e[0] >= lim]
        if self.tgt:
            lim = self.tgt[-1][0] - self.keep
            self.tgt = [e for e in self.tgt if e[0] >= lim]
        # 失锁判定：两边都持续有事件却长时间配不上
        if self.locked and self.anc and self.tgt:
            if (self.tgt[-1][0] - self.last_match_tgt > 2 * self.fs and
                    self.anc[-1][0] - self.last_match_anc > 2 * self.fs):
                self.locked = False

    def _try_lock(self):
        if len(self.anc) < self.min_votes or len(self.tgt) < self.min_votes:
            return
        a = np.array([e[0] for e in self.anc[-40:]])
        b = np.array([e[0] for e in self.tgt[-40:]])
        d = np.sort((b[None, :] - a[:, None]).ravel())
        # 对每个候选差值，统计落在 ±tol 内的差值个数（排序后二分查找）
        cnt = (np.searchsorted(d, d + self.tol_init, side="right") -
               np.searchsorted(d, d - self.tol_init, side="left"))
        i = int(np.argmax(cnt))
        best = cnt[i]
        if best < self.min_votes:
            return
        # 唯一性检查：远离最佳值的其他候选票数必须明显更少
        far = np.abs(d - d[i]) > 5 * self.tol_init
        if far.any() and cnt[far].max() > 0.5 * best:
            return
        win = np.abs(d - d[i]) <= self.tol_init
        self.theta = float(np.median(d[win]))
        self.locked = True
        self.last_match_anc = self.anc[-1][0]
        self.last_match_tgt = self.tgt[-1][0]

    def _match_all(self):
        out = []
        used_t = set()
        rest_a = []
        tg = self.tgt
        # 按时间顺序逐个锚节点事件找对端（事件数量很少，直接线性搜索）
        for ta, sa in self.anc:
            best, bj = None, -1
            for j, (tt, st) in enumerate(tg):
                if j in used_t:
                    continue
                err = abs(tt - ta - self.theta)
                if err <= self.tol_track and (best is None or err < best):
                    best, bj = err, j
            if bj < 0:
                rest_a.append((ta, sa))
                continue
            tt, st = tg[bj]
            used_t.add(bj)
            self.theta = tt - ta            # 跟踪：用最新匹配更新偏差
            self.last_match_anc, self.last_match_tgt = ta, tt
            out.append((self.theta, tt, sa, st))
        self.anc = rest_a
        self.tgt = [e for j, e in enumerate(tg) if j not in used_t]
        return out


class RangeEstimator:
    """由两个频段的配对结果计算距离。

        thetaA = tB1 - tA1, thetaB = tB3 - tA3
        D = c * (thetaA - thetaB) / (2 fs) + offset
    每产生一个新的 A 配对或 B 配对，就与另一频段最近的配对组合输出一次距离。
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.m = {"A": BandMatcher(cfg.fs), "B": BandMatcher(cfg.fs)}
        self.last = {"A": None, "B": None}
        self.lock = threading.Lock()

    def reset(self):
        with self.lock:
            for m in self.m.values():
                m.reset()
            self.last = {"A": None, "B": None}

    def raw_to_dist(self, th_a, th_b):
        return self.cfg.c * (th_a - th_b) / (2 * self.cfg.fs) + self.cfg.offset

    def add_event(self, source, band, t, snr):
        """source: 'anchor' 或 'target'。返回新测距结果列表 [dict]"""
        side = "anc" if source == "anchor" else "tgt"
        res = []
        with self.lock:
            pairs = self.m[band].add(side, t, snr)
            other = "B" if band == "A" else "A"
            for theta, t_tgt, s_anc, s_tgt in pairs:
                self.last[band] = (theta, t_tgt, s_anc, s_tgt)
                o = self.last[other]
                if o is None or abs(o[1] - t_tgt) > 0.3 * self.cfg.fs:
                    continue  # 另一频段没有时间上足够接近的配对
                a, b = (self.last["A"], self.last["B"])
                d = self.raw_to_dist(a[0], b[0])
                if not (-1.0 < d < 50.0):
                    continue  # 明显错误的结果直接丢弃
                res.append({
                    "dist": d,
                    "t": t_tgt / self.cfg.fs,
                    # 对端信号（更弱的那一路）的 SNR：A 声音在目标设备、B 声音在锚节点
                    "snr_a": a[3], "snr_b": b[2],
                })
        return res

    def status(self):
        return {b: m.locked for b, m in self.m.items()}


# ----------------------------------------------------------------------------
# 网络通信：TCP + 每行一个 JSON
# ----------------------------------------------------------------------------
class JsonConn:
    def __init__(self, sock: socket.socket, on_msg, on_close=None):
        self.sock = sock
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.on_msg = on_msg
        self.on_close = on_close or (lambda: None)
        self.wlock = threading.Lock()
        self.alive = True
        threading.Thread(target=self._reader, daemon=True).start()

    def send(self, obj):
        if not self.alive:
            return
        data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            with self.wlock:
                self.sock.sendall(data)
        except OSError:
            self.close()

    def _reader(self):
        f = self.sock.makefile("r", encoding="utf-8")
        try:
            for line in f:
                line = line.strip()
                if line:
                    self.on_msg(json.loads(line))
        except (OSError, ValueError):
            pass
        self.close()

    def close(self):
        if self.alive:
            self.alive = False
            try:
                self.sock.close()
            except OSError:
                pass
            self.on_close()


def local_ips():
    """返回本机局域网 IP（用于在锚节点界面上提示目标设备应连接的地址）"""
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # UDP connect 不会真正发包，仅用于选路
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    ips.discard("127.0.0.1")
    return sorted(ips) or ["127.0.0.1"]


class RateMeter:
    """统计最近 1 秒内的输出次数，即测距刷新率 (Hz)"""

    def __init__(self, win=1.0):
        self.win = win
        self.ts = deque()

    def tick(self, now=None):
        now = time.monotonic() if now is None else now
        self.ts.append(now)
        self.rate(now)

    def rate(self, now=None):
        now = time.monotonic() if now is None else now
        while self.ts and now - self.ts[0] > self.win:
            self.ts.popleft()
        return len(self.ts) / self.win
