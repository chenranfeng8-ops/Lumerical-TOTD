# ...existing code...
import numpy as np
import matplotlib.pyplot as plt

def generate_E_object(total_time=30e-12, n_points=10000, peak_time=15e-12, fwhm=8e-12, baseline=0):
    """
    生成实值、正的时域包络（高斯形），参数：
      - total_time: 总时长（s）
      - n_points: 采样点数
      - peak_time: 包络峰值时间（s）
      - fwhm: 时域 Full-Width-Half-Max（s）
      - baseline: 基线偏置（0..1），使包络不为零
    返回 (t, envelope)。
    """
    t = np.linspace(0.0, total_time, n_points)
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    env = np.exp(-0.5 * ((t - peak_time) / sigma)**2)
    env /= np.max(env) + 1e-16
    envelope = baseline + (1.0 - baseline) * env
    return t, envelope

# 示例：中心 15 ps，FWHM 8 ps（按需增大为 12ps/20ps）
ptime = 15e-12
fwhm_time = 1e-12
t_obj, time_signal_norm = generate_E_object(total_time=30e-12, n_points=10000, peak_time=ptime, fwhm=fwhm_time, baseline=0)
print(time_signal_norm.min())
# 可视化快速检查（单位转换到 ps）
fig, ax = plt.subplots(figsize=(8,3))
ax.plot(t_obj * 1e12,np.sqrt( time_signal_norm), lw=1)
ax.set_xlabel("Time (ps)")
ax.set_ylabel("Normalized envelope")
ax.set_title(f"E_object: peak {ptime*1e12:.1f} ps, FWHM {fwhm_time*1e12:.1f} ps")
# ax.set_xlim(max(0, (ptime - 4*fwhm_time)*1e12), min(30, (ptime + 4*fwhm_time)*1e12))
ax.grid(True)
plt.tight_layout()
plt.show()
# ...existing code...