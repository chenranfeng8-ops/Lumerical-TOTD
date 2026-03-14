# -*- coding: utf-8 -*-
"""
脉冲压缩优化 - Lumerical FDTD v5 (修正版)
=========================================
基于正确的20.fsp结构
- 设计区域: 8 x 5 μm (40x25块)
- 衬底正确接触波导
"""

import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert

os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"

sys.path.insert(0, r'D:\Program Files\ANSYS Inc\v251\Lumerical\api\python')

import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("脉冲压缩优化 - Lumerical FDTD v5 (修正版)")
print("=" * 70)

import lumapi
print("[OK] Lumerical API 已连接")

# =============================================================================
# 物理参数 (匹配20.fsp)
# =============================================================================
c = 3e8
wavelength0 = 1.55e-6
input_fwhm_fs = 150.0
target_fwhm_fs = 75.0

# 器件参数
si_thick = 220e-9      # 硅层厚度 220nm
si_width = 500e-9      # 波导宽度 500nm
wg_length = 10e-6      # 波导长度 10μm

# 设计区域 (匹配20.fsp: 8x5μm, 40x25块)
dr_length = 8e-6       # X方向 8μm
dr_width = 5e-6        # Y方向 5μm (修正!)

# 网格
grid_size = 50e-9
block_size = 200e-9

# 材料
n_Si = 3.48
n_SiO2 = 1.44

# 网格数量
nx = int(dr_length / block_size)   # 40
ny = int(dr_width / block_size)    # 25 (修正!)

simulation_time = 300e-15

print(f"\n[参数]")
print(f"  设计区域: {dr_length*1e6:.1f} x {dr_width*1e6:.1f} μm")
print(f"  网格: {nx}x{ny} = {nx*ny} 块")
print(f"  块尺寸: {block_size*1e9:.0f} nm")
print(f"  目标: {input_fwhm_fs:.0f}fs -> {target_fwhm_fs:.0f}fs (2x压缩)")

# =============================================================================
# Z坐标 (修正! 衬底接触波导底部)
# =============================================================================
si_z_min = -si_thick / 2          # -110 nm
si_z_max = si_thick / 2           # +110 nm
substrate_z_max = si_z_min        # -110 nm (接触波导底部!)
substrate_z_min = substrate_z_max - 1e-6  # -1110 nm

print(f"\n[Z坐标]")
print(f"  硅结构: [{si_z_min*1e9:.0f}, {si_z_max*1e9:.0f}] nm")
print(f"  衬底: [{substrate_z_min*1e9:.0f}, {substrate_z_max*1e9:.0f}] nm")

# =============================================================================
# 辅助函数
# =============================================================================
def tanh_projection(x, beta, eta=0.5):
    beta = max(beta, 0.01)
    tanh_eta = np.tanh(beta * eta)
    return (tanh_eta + np.tanh(beta * (x - eta))) / (tanh_eta + np.tanh(beta * (1 - eta)))

def calc_fwhm(signal, t):
    signal = np.abs(signal)
    if np.max(signal) == 0:
        return np.inf
    signal = signal / np.max(signal)
    above = signal > 0.5
    if not np.any(above):
        return np.inf
    indices = np.where(above)[0]
    dt = abs(t[1] - t[0]) if len(t) > 1 else 1
    return (indices[-1] - indices[0]) * dt

def gaussian_shape_error(envelope, t):
    """脉冲形状与高斯波形的偏差 (0 = 完美高斯)"""
    if np.max(envelope) == 0 or not np.isfinite(envelope).all():
        return 1.0
    
    envelope = envelope / np.max(envelope)
    t = t - t[np.argmax(envelope)]
    
    sigma = calc_fwhm(envelope, t) / (2 * np.sqrt(2 * np.log(2)))
    
    if sigma <= 0 or not np.isfinite(sigma):
        return 1.0
    
    gaussian = np.exp(-t**2 / (2 * sigma**2))
    correlation = np.corrcoef(envelope.flatten(), gaussian.flatten())[0, 1]
    
    if not np.isfinite(correlation):
        return 1.0
    
    return 1 - correlation

# =============================================================================
# 运行仿真 (修正坐标)
# =============================================================================
def run_simulation(params, beta, fdtd=None, save_path=None):
    """运行仿真 - 使用正确的坐标系统"""
    
    projected = tanh_projection(params, beta)
    
    if fdtd is not None:
        try:
            fdtd.close()
        except:
            pass
    
    fdtd = lumapi.FDTD(hide=True)
    
    # 设计区域边界
    dr_x_min = -dr_length / 2
    dr_x_max = dr_length / 2
    dr_y_min = -dr_width / 2
    dr_y_max = dr_width / 2
    
    # 波导位置
    in_wg_x = dr_x_min - wg_length / 2
    out_wg_x = dr_x_max + wg_length / 2
    
    # FDTD 区域
    fdtd.addfdtd()
    fdtd.set('x', 0)
    fdtd.set('x span', dr_length + 2*wg_length + 2e-6)
    fdtd.set('y', 0)
    fdtd.set('y span', dr_width + 2e-6)
    fdtd.set('z', 0)
    fdtd.set('z span', 2e-6)
    fdtd.set('simulation time', simulation_time)
    fdtd.set('mesh type', 'uniform')
    fdtd.set('dx', grid_size)
    fdtd.set('dy', grid_size)
    fdtd.set('dz', grid_size)
    
    # 衬底 (修正! z_max = si_z_min)
    fdtd.addrect()
    fdtd.set('name', 'substrate')
    fdtd.set('x', 0)
    fdtd.set('x span', dr_length + 2*wg_length + 2e-6)
    fdtd.set('y', 0)
    fdtd.set('y span', dr_width + 2e-6)
    fdtd.set('z min', substrate_z_min)
    fdtd.set('z max', substrate_z_max)
    fdtd.set('index', n_SiO2)
    
    # 输入波导
    fdtd.addrect()
    fdtd.set('name', 'input_wg')
    fdtd.set('x', in_wg_x)
    fdtd.set('x span', wg_length)
    fdtd.set('y', 0)
    fdtd.set('y span', si_width)
    fdtd.set('z min', si_z_min)
    fdtd.set('z max', si_z_max)
    fdtd.set('index', n_Si)
    
    # 输出波导
    fdtd.addrect()
    fdtd.set('name', 'output_wg')
    fdtd.set('x', out_wg_x)
    fdtd.set('x span', wg_length)
    fdtd.set('y', 0)
    fdtd.set('y span', si_width)
    fdtd.set('z min', si_z_min)
    fdtd.set('z max', si_z_max)
    fdtd.set('index', n_Si)
    
    # 设计区域方块
    threshold = 0.4
    block_count = 0
    
    for i in range(nx):
        for j in range(ny):
            if projected[i, j] > threshold:
                x = dr_x_min + (i + 0.5) * block_size
                y = dr_y_min + (j + 0.5) * block_size
                
                fdtd.addrect()
                fdtd.set('name', f'design_{i}_{j}')
                fdtd.set('x', x)
                fdtd.set('x span', block_size)
                fdtd.set('y', y)
                fdtd.set('y span', block_size)
                fdtd.set('z min', si_z_min)
                fdtd.set('z max', si_z_max)
                fdtd.set('index', n_Si)
                block_count += 1
    
    print(f"  设计块数: {block_count}/{nx*ny}")
    
    # 源
    fdtd.addmode()
    fdtd.set('name', 'source')
    fdtd.set('x', in_wg_x)
    fdtd.set('y', 0)
    fdtd.set('z', 0)
    fdtd.set('wavelength start', wavelength0 * 0.9)
    fdtd.set('wavelength stop', wavelength0 * 1.1)
    
    # 时间监视器
    fdtd.addtime()
    fdtd.set('name', 'monitor')
    fdtd.set('x', out_wg_x)
    fdtd.set('y', 0)
    fdtd.set('z', 0)
    
    if save_path:
        fdtd.save(save_path)
        print(f"  [保存] {save_path}")
    
    print("  运行仿真...")
    fdtd.run()
    print("  仿真完成")
    
    try:
        t = fdtd.getdata('monitor', 't')
        Ex = fdtd.getdata('monitor', 'Ex')
        Ey = fdtd.getdata('monitor', 'Ey')
        Ez = fdtd.getdata('monitor', 'Ez')
        E = np.array([Ex, Ey, Ez])
        print(f"  数据: t={t.shape}, E={E.shape}")
        return fdtd, t, E, projected
    except Exception as e:
        print(f"  [警告] 获取数据失败: {e}")
        return fdtd, None, None, projected

# =============================================================================
# FOM计算
# =============================================================================
def compute_fom(E, t):
    """综合FOM: FWHM + 高斯形状"""
    if E is None or t is None:
        return 1.0, np.inf, 1.0
    
    try:
        power = np.abs(E[0])**2 + np.abs(E[1])**2 + np.abs(E[2])**2
        power = power.flatten()
        
        envelope = np.abs(hilbert(power))
        if np.max(envelope) > 0:
            envelope = envelope / np.max(envelope)
        
        t_flat = t.flatten()
        
        # FWHM
        fwhm = calc_fwhm(envelope, t_flat)
        fwhm_fs = fwhm * 1e15
        fwhm_loss = abs(fwhm_fs - target_fwhm_fs) / target_fwhm_fs if np.isfinite(fwhm_fs) else 1.0
        
        # 形状
        shape_error = gaussian_shape_error(envelope, t_flat)
        
        # 综合FOM
        total_fom = 0.6 * fwhm_loss + 0.4 * shape_error
        
        return total_fom, fwhm_fs, shape_error
    except:
        return 1.0, np.inf, 1.0

# =============================================================================
# 主优化
# =============================================================================
print("\n" + "=" * 70)
print("开始优化")
print("=" * 70)

os.makedirs("results", exist_ok=True)

# 初始化设计
x = np.linspace(0, 1, nx)
y = np.linspace(0, 1, ny)
X, Y = np.meshgrid(x, y, indexing='ij')
params = 0.3 + 0.3 * X + 0.1 * np.sin(4 * np.pi * X)
params = np.clip(params, 0, 1)

history = {'fom': [], 'fwhm': [], 'shape_error': []}
best_fom = np.inf
best_params = params.copy()

# 文件计数从21开始 (20.fsp是基础结构)
file_counter = 21

# 加载已有参数
if os.path.exists("results/lumerical_params.npy"):
    try:
        saved = np.load("results/lumerical_params.npy")
        if saved.shape == (nx, ny):
            params = saved.copy()
            print(f"[恢复] 加载已保存参数 {saved.shape}")
        else:
            print(f"[警告] 参数形状 {saved.shape} 不匹配，使用新参数")
    except:
        pass

num_steps = 8
betas = np.linspace(5, 25, num_steps)
lr = 0.03

fdtd = None

try:
    for i in range(num_steps):
        beta = betas[i]
        print(f"\n{'='*60}")
        print(f"迭代 {i+1}/{num_steps} (beta={beta:.1f})")
        print(f"{'='*60}")
        
        try:
            start = time.time()
            
            fsp_path = f"{file_counter}.fsp"
            fdtd, t, E, projected = run_simulation(params, beta, fdtd, save_path=fsp_path)
            file_counter += 1
            
            fom, fwhm, shape_error = compute_fom(E, t)
            print(f"  FOM: {fom:.4f}, FWHM: {fwhm:.1f} fs, Shape: {1-shape_error:.2%}")
            
            history['fom'].append(fom)
            history['fwhm'].append(fwhm if np.isfinite(fwhm) else 300)
            history['shape_error'].append(shape_error)
            
            if fom < best_fom:
                best_fom = fom
                best_params = params.copy()
                print(f"  [最佳! FWHM={fwhm:.1f}fs]")
                np.save("results/lumerical_params.npy", best_params)
            
            # 梯度采样
            print("  计算梯度...")
            gradient = np.zeros_like(params)
            sample_size = min(10, params.size)
            indices = np.random.choice(params.size, sample_size, replace=False)
            
            for idx in indices:
                pi, pj = np.unravel_index(idx, params.shape)
                
                params_p = params.copy()
                params_p[pi, pj] = min(1.0, params[pi, pj] + 0.05)
                
                fdtd, t_p, E_p, _ = run_simulation(params_p, beta, fdtd)
                fom_p, _, _ = compute_fom(E_p, t_p)
                
                gradient[pi, pj] = (fom_p - fom) / 0.05
            
            gnorm = np.linalg.norm(gradient)
            if gnorm > 0:
                gradient = gradient / gnorm
            
            params = params - lr * gradient
            params = np.clip(params, 0, 1)
            
            print(f"  耗时: {time.time()-start:.1f}s")
            
        except Exception as e:
            print(f"  [错误] {e}")
            continue

finally:
    if fdtd:
        try:
            fdtd.close()
        except:
            pass

# =============================================================================
# 结果
# =============================================================================
print("\n" + "=" * 70)
print("优化完成")
print("=" * 70)

print(f"\n最佳 FOM: {best_fom:.4f}")

np.save("results/lumerical_params.npy", best_params)

if history['fom']:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    iters = range(1, len(history['fom']) + 1)
    
    axes[0].plot(iters, history['fom'], 'b-o')
    axes[0].set_title('Total FOM')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(iters, history['fwhm'], 'r-o')
    axes[1].axhline(y=target_fwhm_fs, color='g', ls='--', label='Target 75fs')
    axes[1].set_title('FWHM (fs)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(iters, [1-s for s in history['shape_error']], 'm-o')
    axes[2].set_title('Gaussian Match')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("results/lumerical_v5_results.png", dpi=150)
    plt.close()
    print("[保存] results/lumerical_v5_results.png")

print("\n[完成]")