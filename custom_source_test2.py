import tidy3d as td
import numpy as np
import matplotlib.pyplot as plt
import jax.numpy as jnp
from scipy.signal import hilbert as scipy_hilbert
from tidy3d.plugins.adjoint.web import run_local as run
from tidy3d.plugins.adjoint import (
    JaxBox,
    JaxCustomMedium,
    JaxDataArray,
    JaxPermittivityDataset,
    JaxSimulation,
    JaxSimulationData,
    JaxStructure,
)
#方块检测源
freq0 = 1e14  #中心波长为1550nm
fwidth = 1e12  
amplitude = 1.0  
phase = 0.0  
cw_source = td.ContinuousWave( 
    freq0=freq0, 
    fwidth=fwidth,
    amplitude=0.1,
    phase=phase
)
source1 = td.ModeSource(
    center=(0.2, 0.25, 0),  # Position of the source in the simulation space
    size=(0, 0.5, 0.5),  # Size of the mode source
    direction="+",  # Mode source direction
    mode_spec=td.ModeSpec(num_modes=1),  # Number of modes to use
    mode_index=0,  # Index of the mode (0 for fundamental mode)
    source_time=cw_source,  # Use CW source as the time-dependent source
    name="cw_mode_source"
)
#检测源
monitor2 = td.FieldTimeMonitor(
    center=(0.2, 0.25, 0),  # 设置探测器位置
    size=(0.1, 0.1, 0.1), 
    fields=["Ex", "Ey", "Ez"],
    interval=10,      # 每 2dt 存一次
    name="test2",
    start=0,
    stop=500e-15
)
sim_test = JaxSimulation(
    size=(1.0, 1.0, 1.0),  # 仿真空间的大小
    grid_spec=td.GridSpec.uniform(dl=0.01),   # 网格间距
    sources=[source1],  # 添加模式源
    monitors=[monitor2],
    normalize_index=0, 
    run_time=1e-12,
    boundary_spec=td.BoundarySpec.all_sides(td.PML()),
)
 # 使用第一个源归一化
t_start = 0  # 起始时间，单位为秒
t_end = 100e-12   # 结束时间，单位为秒
num_points = 1000  # 采样点数

def intensity(values:np.array):
    Intensity=(jnp.abs(jnp.array(values)))
    return jnp.sum(Intensity, axis=(0,1))
def hilbert(x):
    analytic_signal = scipy_hilbert(x)
    amplitude_envelope = np.abs(analytic_signal)
    return amplitude_envelope
def plot_intensity(ax=None,label=None,monitor=None):
    # 获取时间监控数据
 
    sim=sim_test
    sim_data =run(sim ,task_name="sim_foward", verbose=False)#, path='D:\时域重构datatest'
    time_data = sim_data[monitor]
    Ey = time_data.Ey.sel(y=0.25, method='nearest')
 
    print(f'Ey{Ey}')
    print(f'Ey.values{Ey.values}')
    print(f'type of Ex:{type(Ey)}')
    print(f'Ex.shape{Ey.shape}')
    print(f"Ex.coords: {list(Ey.coords.keys())}")
    Ex_env = hilbert(Ey.values)
    print(f'Ex_env{Ex_env}')
    #Intensity = intensity(Ey.values)
    # 获取时间轴
    t = 1e15* Ey.t.values  # 转换为皮秒单位
    ax.plot(t, intensity(Ex_env)/intensity(Ex_env).max(), label=label) 
    print(f'E_fwd_max{np.max(intensity(Ey.values))}') # 添加label参数以区分曲线
    print(f'intensity{intensity(Ey.values)}')
    ax.set_xlabel("Time (fs)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title("Intensity Comparison")
    ax.grid(True)
    return ax
f, (ax1) = plt.subplots(1, 1,figsize=(10, 4))
ax1=plot_intensity(ax=ax1,label=" Intensity",monitor="test2")
plt.show()
t = np.linspace(t_start, t_end, num_points)
plt.figure(figsize=(8,6))
source1.source_time.plot(times=t)
plt.show()
