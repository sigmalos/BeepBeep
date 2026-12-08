# -*- coding: utf-8 -*-
"""
离线仿真：在没有两台真实设备的情况下验证整条算法链路
  (发声调度 -> 声学传播 -> 录音 -> 匹配滤波检测 -> 跨设备配对 -> 距离)。

仿真中刻意加入了真实系统中存在的不理想因素：
  * 两台设备录音开始时刻不同（任意时钟偏差）
  * 两块声卡采样率存在 ppm 级漂移
  * 扬声器到自身麦克风的距离 dAA、dBB
  * 多径反射、高斯白噪声、距离衰减
  * 网络传输造成的事件乱序/延迟
  * 目标设备匀速移动

用法示例：
  python simulate.py                       # 默认在若干距离上静止测试
  python simulate.py --move 0.5            # 目标设备以 0.5 m/s 远离
  python simulate.py --noise 0.05 --dist 7 # 更强噪声、更远距离
"""
import argparse

import numpy as np

from bb_core import Config, Detector, RangeEstimator, chirp_wave, add_config_args, config_from_args


def simulate(cfg, dist, dur=8.0, noise=0.01, ppm_a=30.0, ppm_b=-40.0, d_self=0.10,
             move=0.0, seed=0, verbose=True):
    rng = np.random.default_rng(seed)
    fs, c, T = cfg.fs, cfg.c, cfg.chirp_dur
    start = {"anc": 0.0, "tgt": 0.237}                      # 录音开始的真实时刻 (s)
    fsx = {"anc": fs * (1 + ppm_a * 1e-6), "tgt": fs * (1 + ppm_b * 1e-6)}

    def schedule(t0):
        ts, t = [], t0
        while t < dur:
            ts.append(t)
            t += cfg.period * rng.uniform(1 - cfg.jitter, 1 + cfg.jitter)
        return np.array(ts)

    emit = {"A": schedule(0.4), "B": schedule(0.55)}         # 两台设备独立发声
    D = lambda tau: dist + move * tau                       # 真实距离随时间变化
    band_src = {"A": "anc", "B": "tgt"}

    def recording(dev):
        n = int((dur + 0.3 - start[dev]) * fsx[dev])
        x = rng.normal(0, noise, n).astype(np.float64)
        for band in ("A", "B"):
            f0, f1 = cfg.band(band)
            for e in emit[band]:
                if band_src[band] == dev:
                    paths = [(d_self, 1.0)]                  # 自己的声音：近、强
                else:
                    d = D(e)
                    paths = [(d, 0.6 / max(d, 0.3))]           # 直达径
                paths.append((paths[0][0] * 1.3 + 0.8, 0.5 * paths[0][1]))   # 一条反射径
                for d, g in paths:
                    arr = e + d / c                           # 真实到达时刻
                    n0 = (arr - start[dev]) * fsx[dev]        # 本机采样序号（小数）
                    i0, i1 = int(np.floor(n0)), int(np.ceil(n0 + T * fsx[dev])) + 1
                    if i0 < 0 or i1 > n:
                        continue
                    idx = np.arange(i0, i1)
                    x[idx] += cfg.volume * g * chirp_wave((idx - n0) / fsx[dev], f0, f1, T)
        return x.astype(np.float32)

    # 各设备独立检测，记录 (到达系统的真实时间, 来源, 频段, t, snr)
    feed = []
    for dev in ("anc", "tgt"):
        det = Detector(cfg)
        x = recording(dev)
        for k in range(0, len(x), 480):
            for band, t, snr in det.feed(x[k:k + 480]):
                avail = start[dev] + (k + 480) / fsx[dev]
                if dev == "anc":
                    avail += rng.uniform(0.005, 0.08)          # 模拟 Wi-Fi 延迟抖动
                feed.append((avail, dev, band, t, snr))
    feed.sort(key=lambda r: r[0])

    est = RangeEstimator(cfg)
    out = []
    for avail, dev, band, t, snr in feed:
        for r in est.add_event("anchor" if dev == "anc" else "target", band, t, snr):
            tau = start["tgt"] + r["t"] * fs / fsx["tgt"]       # 换算回真实时刻求真值
            out.append((avail, r["dist"], D(tau)))
    out = np.array(out)
    if len(out) == 0:
        print(f"D={dist:.2f} m: 无输出")
        return None
    err = out[:, 1] - out[:, 2]
    rate = len(out) / (out[-1, 0] - out[0, 0])
    if verbose:
        print(f"D={dist:5.2f} m  输出 {len(out):4d} 次  刷新率 {rate:5.1f} Hz  "
              f"误差均值 {err.mean() * 100:+6.2f} cm  |误差|均值 {np.abs(err).mean() * 100:5.2f} cm  "
              f"std {err.std() * 100:5.2f} cm  最大 {np.abs(err).max() * 100:6.2f} cm")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dist", type=float, nargs="*", default=[0.5, 1, 2, 4, 7])
    ap.add_argument("--dur", type=float, default=8.0)
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--move", type=float, default=0.0, help="目标设备移动速度 (m/s)")
    add_config_args(ap)
    args = ap.parse_args()
    cfg = config_from_args(args)
    # 仿真里 dAA = dBB = 0.10 m，故修正常数应为 (dAA+dBB)/2 = 0.10 m
    if cfg.offset == 0.0:
        cfg.offset = 0.10
    for d in args.dist:
        simulate(cfg, d, dur=args.dur, noise=args.noise, move=args.move)


if __name__ == "__main__":
    main()
