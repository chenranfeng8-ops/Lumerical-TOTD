import matplotlib.pylab as plt
import numpy as np
import tidy3d as td
import gdstk
import sys
import os
import trimesh 
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
import scipy as sp
from scipy.interpolate import interp1d
from typing import Callable, List
# in addition to the regular tidy3d package, we also import the adjoint plugin
# this gives us special tidy3d components that track derivative information
import tidy3d.plugins.adjoint as tda
from scipy.signal import hilbert as scipy_hilbert
from tidy3d.plugins.adjoint import (
    JaxBox,
    JaxCustomMedium,
    JaxDataArray,
    JaxPermittivityDataset,
    JaxSimulation,
    JaxSimulationData,
    JaxStructure,
)
from tidy3d import material_library

# we also import the web run function from the adjoint plugin, which lets us use the adjoint plugin
# on the server side to compute gradient information efficiently
from tidy3d.plugins.adjoint.web import run_local as run
from tidy3d.plugins.adjoint.utils.filter import BinaryProjector, ConicFilter
# for the rest of the process, we use the "jax" package to define our objective function
# and take derivatives using automatic differentiation
from tidy3d.plugins.adjoint.utils.penalty import ErosionDilationPenalty
import jax
import jax.numpy as jnp
from jax import vmap
import optax
from skimage.transform import resize
from scipy.fft import fft, fftfreq, fftshift

wl = 1.4  # Central simulation wavelength (um).
bw = 0.2  # Simulation bandwidth (um).
n_wl =201  # Number of wavelength points within the bandwidth.
# Wavelengths and frequencies.
wl_max = wl + bw / 2
wl_min = wl - bw / 2
wl_range = np.linspace(wl_min, wl_max, n_wl)
freq = 220e12
freqs = td.C_0 / wl_range
freqw = 0.25*(freqs[0] - freqs[-1])
run_time = 5e-12
fiber_tilt = 10.0  # Fiber tilt angle (degrees).
'''
设定初始几何结构
'''
si_thick = 0.5#0.22
si_length =si_width = 0.75 
sio2_thick = 6
#设计区域设置
dr_grid_size =0.15
pml_spacing = 0.1#（z方向PML)

# 优化步数
it_per_step = 1  
opt_steps = 75  
eta = 0.50  # Threshold value 
# 最小特征尺寸
min_feature_size = 0.1
filter_radius = min_feature_size
eff_inf = 1000
beta_min = 1.0
beta_max = 30.0
dr_size_x = 60
dr_size_y = 60#1
#模拟边界带pmlbuff
size_x =60+2 * pml_spacing#1
size_y =60+2 * pml_spacing#1
size_z = si_thick+ 2 * pml_spacing+sio2_thick
nx = int(dr_size_x / dr_grid_size)
ny = int(dr_size_y / dr_grid_size)
print(f'nx,ny:{nx},{ny}')
npar = int(nx * ny)
dr_center_x = dr_size_x/2
dr_center_y=dr_size_y/2
# 坐标化
x = jnp.linspace(0, dr_size_x, nx)
y = jnp.linspace(0, dr_size_y, ny)
X, Y = jnp.meshgrid(x, y, indexing='ij')
# 结构参数
# ring_radius = 0.1675 # 环形半径 (μm)
# ring_width = 0.115   # 环宽度 (μm)
center = (nx//2, ny//2) #???
center_z = size_z / 2 - pml_spacing - si_thick / 2
src_pos_z =  center_z + si_thick/2 + 0.05
#监视器位置
mon_pos_x = size_x / 2 
mon_pos_y=size_y/2
mon_pos_z=(src_pos_z)/2
mon_x = int(4 * si_width / dr_grid_size) * dr_grid_size
mon_y = int(4 * si_width / dr_grid_size) * dr_grid_size
#间距
ring_spacing= 0.75 # 圆环x方向圆心间距
ring_rect_spacing=0.155#圆环与长方体间距
rect_length=20#长方长度0.72
rect_width =20 # 长方宽度0.15
#材料
nSi = 3.7 # Silicon refractive index.
nSiO2 = 1.48  # Silica refractive index.
#介电常数范围
n_bg = 1.44  
eps_bg = n_bg**2  
mat_bg = td.Medium(permittivity=eps_bg)
eps_max = nSi**2
eps_min = 1#空气
mat_si = td.Medium(permittivity=eps_max) # Waveguide material.
mat_sio2 = td.Medium(permittivity=nSiO2**2) # Substrate material
start_x=start_y=0.295
ring_center_x = start_x 
prev_center_x = ring_center_x
center_y=start_y
# # 定义圆环生成函数
# def is_in_ring(x, y, center_x, center_y, radius, width):
#     r = jnp.sqrt((x - center_x)**2 + (y - center_y)**2)
#     return (r >= radius - width/2) & (r <= radius + width/2)
#定义长方体生成函数
def is_in_rectangle(x, y, center_x, center_y, length, width):
    return (jnp.abs (x - center_x) <= width/2) & (jnp.abs(y - center_y) <= length/2)

final_mask = jnp.zeros_like(X, dtype=bool)


'''
# 生成圆环掩模
ring_mask = vmap(vmap(is_in_ring, (0,0,None,None,None,None)), (0,0,None,None,None,None))(
            X, Y, ring_center_x, center_y, ring_radius, ring_width
        )
        # 生成间隔区域长方阵

rect_center_x = prev_center_x + ring_radius +ring_width/2+ ring_rect_spacing
rect_mask = vmap(vmap(is_in_rectangle, (0,0,None,None,None,None)), (0,0,None,None,None,None))(
        X, Y, rect_center_x, center_y, rect_length, rect_width
            )
final_mask = ring_mask|rect_mask
'''

rect_center_x=40
rect_center_y=40
# print(f"Simulation size: {size_x}, {size_y}, {size_z}")
# print(f"Source center: {rect_center_y}")
# print(f"Source size: {4}, {4}")

rect_mask = vmap(vmap(is_in_rectangle, (0,0,None,None,None,None)), (0,0,None,None,None,None))(
         X, Y, 40,40, rect_length, rect_width
             )
# #sio2衬底不变
params2=jnp.where(rect_mask,1.0,0)
print(f"params_init:",params2.shape)
sio2_substrate = td.Structure(
    geometry=td.Box.from_bounds(
        rmin=(-eff_inf, -eff_inf, -eff_inf),
        rmax=(eff_inf, eff_inf,0),
    ),
    medium=mat_sio2,
)
background_structure = td.Structure(
    geometry=td.Box.from_bounds(
        rmin=(-eff_inf, -eff_inf, -eff_inf),
        rmax=(eff_inf, eff_inf, size_z),  # The full height of the simulation
    ),
    medium=mat_bg,
)
'''
方块
'''
input_waveguide = td.Structure(
     geometry = td.Box(center = [(rect_center_x-rect_width)/2, rect_center_y, si_thick/2], size = [rect_center_x-rect_width/2, 0.5, si_thick]), 
     name = 'input_waveguide', 
     medium =mat_si 
 )

output_waveguide = td.Structure(
     geometry = td.Box(center = [rect_center_x, (rect_center_y-rect_length)/2, si_thick/2], size = [0.5, rect_center_y-rect_length/2, si_thick]), 
     name = 'output_waveguide', 
     medium =mat_si 
 )
# print(f"rect_center_x={rect_center_x}, rect_width={rect_width}, rect_center_y={rect_center_y}, rect_length={rect_length}")
# print(f"输入波导中心: {(rect_center_x-rect_width)/2}, {rect_center_y}, 0")
# print(f"输入波导尺寸: {rect_center_x-rect_width}, 0.5, {si_thick}")
'''
init_design_region = td.Structure(
    geometry = td.Box(size = [3, 3, 0.3]), 
    name = 'init_design_region', 
    #medium = 
)
'''

# #STL导入片状WGM
#旋转
# angle = -22.868 # degrees
# axis = [0, 1, 0]  # Z-axis
# #Convert the angle to radians
# angle_rad = np.radians(angle)
# #Create the rotation matrix using the axis-angle formula (rotation matrix)
# rotation_matrix = trimesh.transformations.rotation_matrix(angle_rad, axis)
# WGM_mesh.apply_transform(rotation_matrix)
# WGM=td.TriangleMesh.from_stl(
#     filename=r"C:\Users\24236\Desktop\WGM\片状WGM2.STL",
#     scale=1,
#     origin=(0,0,0),
#     soild_intex=None
# )
# WGM_mesh=trimesh.load(r"C:\Users\24236\Desktop\WGM\片状WGM2.STL")
# extents = WGM_mesh.extents  # (extent_x, extent_y, extent_z)
# print(f"Mesh extents (X, Y, Z): {extents}")
# desired_resolution = 100 
# # 4. 自动计算 pitch(以XY中最大的维度为参考)
# max_dimension = max(extents[0], extents[1])
# pitch = max_dimension/ desired_resolution
# print(f"Using pitch = {pitch:.6f}")
# voxelized=WGM_mesh.voxelized(pitch=pitch)
# matrix=voxelized.matrix
# print("Voxel matrix shape:", matrix.shape)
# z_idx=matrix.shape[1]//2
# params_2d=matrix[:,z_idx,:].astype(float)
# params_2d_resized = params_2d[:nx,:ny]
# #resize(params_2d, (nx, ny), mode="constant", anti_aliasing=True)
# init_par = params_2d_resized
# params1 = np.array(init_par)
# print(f"params_2d.shape:",params_2d.shape)
# print(type(WGM))  # 应输出 <class 'tidy3d.components.geometry.TriangularMesh'>
# if WGM is not None:
#     print("STL数据已成功加载！")
# else:
#     print("加载失败，请检查文件路径或格式。")
# WGM_structure=td.Structure(geometry=WGM,medium=mat_sio2)

# #GDS导入片状WGM
# file_path = r"C:\Users\24236\Desktop\WGM\WGM.gds"
# lib_loaded = gdstk.read_gds(r"C:\Users\24236\Desktop\WGM\WGM.gds")
# all_cells = {c.name: c for c in lib_loaded.cells}
# for cell in lib_loaded.cells:
#     print(cell.name)
# design_cell= gdstk.Cell("DESIGN")
# cells_to_merge1= ["CIRCLE$3", "ArcWaveguide","ArcWaveguide$3","ArcWaveguide$4"]
# for name in cells_to_merge1:
#     if name in all_cells:
#         print(f"✅ 添加 cell: {name}")
#         ref = gdstk.Reference(all_cells[name])
#         design_cell.add(ref)
# design_cell.flatten()
# print("📋 design_cell 中的 polygon 图层如下：")
# for p in design_cell.polygons:
#     print("Polygon layer:", p.layer)
# def gds_to_binary_mask(cell,layer,nx, ny, design_region_bounds): 
#     from shapely.geometry import Polygon, box
#     from shapely.ops import unary_union
#     # 提取 GDS 中 layer 上的 polygon
#     polys = [
#         Polygon(p.points)
#         for p in cell.polygons
#         if p.layer == layer
#     ]
#     for path in cell.paths:
#         if hasattr(path, "layer"):
#             path_layers = path.layer if isinstance(path.layer, list) else [path.layer]
#             if layer in path_layers:
#                 for poly in path.to_polygons():
#                     polys.append(Polygon(poly))
#     if len(polys) == 0:
#         raise ValueError(f"")
#     # 合并所有 polygon 为一个区域
#     union_poly = unary_union(polys)
#     # 创建网格
#     (x0, y0), (x1, y1) = design_region_bounds
#     xs = np.linspace(x0, x1, nx)
#     ys = np.linspace(y0, y1, ny)
#     xv, yv = np.meshgrid(xs, ys, indexing='ij')
#     mask = np.zeros((nx, ny), dtype=float)
#     # 遍历每个网格点是否落在 polygon 中
#     for i in range(nx):
#         for j in range(ny):
#             pt = (xv[i, j], yv[i, j])
#             if  union_poly.contains(box(pt[0], pt[1], pt[0], pt[1])):
#                 mask[i, j] = 1.0
#     return mask

# params1=gds_to_binary_mask(
#     cell=design_cell,
#     layer=1,
#     nx=nx,
#     ny=ny,
#     design_region_bounds=((-540,-540),(540,540))
# )
# print("非零掩模像素数:", np.count_nonzero(params1))
# print("掩模最大值:", params1.max(), "最小值:", params1.min())
# x = np.linspace(540, 540, nx)
# y = np.linspace(540, 540, ny)
# plt.figure()
# plt.imshow(params1.T, origin='lower', 
#           extent=[x.min(), x.max(), y.min(), y.max()])
# plt.scatter(250, 250, c='red', marker='x')
# plt.title('Mask Verification')
# plt.xlabel('x (μm)')
# plt.ylabel('y (μm)')
#basic_cell=gdstk.Cell("BASIC")
# cells_to_merge2= []
# for name in cells_to_merge2:
#     if name in all_cells:
#         ref = gdstk.Reference(all_cells[name])
#         basic_cell.add(ref)
# unmoved_guide = td.PolySlab.from_gds(
#     basic_cell,
#     gds_layer=1,
#     axis=2,
#     slab_bounds=(0, si_thick),
# )
#介电常数化
conic_filter = ConicFilter(radius=min_feature_size, design_region_dl=dr_grid_size)
def tanh_projection(x, beta, eta=0.5):
    tanhbn = jnp.tanh(beta * eta)
    num = tanhbn + jnp.tanh(beta * (x - eta))
    den = tanhbn + jnp.tanh(beta * (1 - eta))
    return num / den
def filter_project(x, beta, eta=0.5):
    x = conic_filter.evaluate(x)
    return tanh_projection(x, beta=beta, eta=eta)
def interface_buffer(params):
    """Introduce a buffer around design to enhance fabricability at the interfaces."""
    par = jnp.asarray(params)
    par = par.at[0:0 :].set(0)
    par = par.at[nx :, :].set(0)
    par = par.at[:, ny  :].set(0)
    par = par.at[0: 0 : int((si_width ) / dr_grid_size) + 1].set(1)
    return par
def pre_process(params, beta):
    """Get the permittivity values (1, eps_wg) array as a function of the parameters (0,1)"""
    params1 = interface_buffer(params)
    params2 = filter_project(params1, beta=beta)
    params3 = filter_project(params2, beta=beta)
    return params3
def get_eps(params, beta: float = 1.00,binarize=1) -> jnp.ndarray:#将参数线性映射到[eps_min, eps_max]区间
    """Returns the permittivities after filter and projection transformations"""
    params1 = pre_process(params, beta=beta)#参数beta控制投影函数的陡度（beta越大二值化越明显）
    eps = eps_min + (eps_max - eps_min) * params1
    eps = jnp.maximum(eps, eps_min)
    eps = jnp.minimum(eps, eps_max)
    return eps.reshape((nx, ny))

#高斯脉冲源设置
#z方向垂直入射电场偏振方向为x
#原高斯源
# gauss_source = td.GaussianBeam(
#     center=(size_x/2, size_y/2, src_pos_z),#x方向中心位置?
#     size=(size_x , size_y, 0),
#     source_time=td.GaussianPulse(freq0=freq, fwidth=freqw),#(mix=1.3,max=1.45,f0=1.35,fwidth=10e12*2.5/np.pi,offest=50*10e-15*2*np.pi*10e12*2.5/np.pi),
#     pol_angle=np.pi/2,
#     angle_theta=0,
#     direction="-",
#     num_freqs=20
# )
#WGM测试源
# freq=td.C_0 / 1.55
# tau = 5e-12  
# freqw = 1/(2 * np.pi * tau)  
# pulse = td.GaussianPulse(
#     freq0=freq,
#     fwidth= freqw       
# )
# #待修改
# source1 = td.ModeSource(
#     center=(pml_spacing,0.25, 0),
#     size=(0,0.5,0.5),
#     source_time=pulse,
#     mode_spec=td.ModeSpec(num_modes=1),
#     mode_index=0,
#     direction="+",
# )
c = td.constants.C_0
# 光源参数
wavelength = 1.55e-6             # 波长 1550 nm
freq0 = c / wavelength           # 中心频率
fwidth = freq0 * 0.01   
t_max = 50e-12    
t = np.linspace(0, t_max, 2**14)         # fwidth 控制源的“升起”时间，而 CW 模式频谱很窄
# 定义 CW 光源
cw_source = td.ContinuousWave(
    freq0=freq0,
    fwidth=fwidth,
    amplitude=0.5,
    phase=0.0
)
source1= td.ModeSource(
   center=(pml_spacing,40, 0),
   size=(0,0.5,0.5),
   direction="+",
   mode_spec=td.ModeSpec(num_modes=1),
   mode_index=0,
   source_time=cw_source,
   name="cw_mode_source"
)

#生成E_object

# 参数设置
center_wavelength = 1550  # 中心波长1550nm
fwhm_nm = 0.5  # 频谱宽度FWHM
n_points = 10000  # 采样点数
wavelength_range = 20  # 波长范围(1540-1560nm)
c=td.C_0
center_freq = c / (center_wavelength * 1e-9)  
wavelength = np.linspace(center_wavelength - wavelength_range/2, 
                         center_wavelength + wavelength_range/2, 
                         n_points)
frequency = c/ (wavelength * 1e-9)
frequency = np.sort(frequency)
delta_f = np.abs(frequency[1] - frequency[0])  
fwhm_freq = (c * fwhm_nm) / (center_wavelength**2 * 1e-9)  
sigma_freq = fwhm_freq / (2 * np.sqrt(2 * np.log(2))) 
# 生成高斯频谱
power_spectrum = np.exp(-0.5 * ((frequency - center_freq) / sigma_freq)** 2)+0.1#叠加射入光源强度0.1
complex_spectrum = power_spectrum.astype(complex)

# 将频域转换为时域
ifft_result = np.fft.ifft(complex_spectrum)
time = np.fft.fftfreq(n_points, delta_f)
print(time)
indexes = np.argsort(time)
print(indexes)
time = time[indexes]
dt=time[1]-time[0]
time_signal = np.abs(ifft_result[indexes])
max_amplitude = np.max(time_signal)
time_signal_norm = time_signal / max_amplitude+0.1


# #方块测试源
# pulse = td.GaussianPulse(
#     freq0=td.C_0 / 1.55,
#     fwidth=td.C_0 / 15.0        # ≈ 20 fs 脉宽
# )
# source_x_pos = pml_spacing 
# source_y_pos = rect_center_y
# source2 = td.ModeSource(
#     center=(source_x_pos,source_y_pos, 0),
#     size=(0,10,10),
#     source_time=pulse,
#     mode_spec=td.ModeSpec(num_modes=1),
#     mode_index=0,
#     direction="+",
# )

## 获取高斯源的频谱
# pulse = gauss_source.source_time  # 获取高斯脉冲对象  # 获取频率
# spectrum = pulse.spectrum  # 获取频谱（幅值）
# 绘制频谱图
# 边界设置
bspec_pml=td.BoundarySpec.pml(x=True,y=True,z=True)
#监视器设置（修改monitor!!!!）
mode_spec = td.ModeSpec(num_modes=1, target_neff=nSi)
T_monitor = td.FieldTimeMonitor(
    center=[mon_pos_x, mon_pos_y, -mon_pos_z],
    size=[mon_x, mon_y,0],
    name="T",
    start=0,
    stop=400e-15,
    interval=2,
    colocate=True,
    fields=['Ex', 'Ey', 'Ez']
)
# #WGM监视器
# monitor1 = td.FieldTimeMonitor(
#     center=(0.25,pml_spacing, 0.0),
#     size=(0, 0.5, 0.5),
#     fields=["Ex", "Ey", "Ez"],
#     interval=2,      # 每 2dt 存一次
#     name="test2",
#     start=0,
#     stop=100e-15
# )
#方块监测器
monitor2 = td.FieldTimeMonitor(
    center=(rect_center_x,pml_spacing, 0.0),
    size=(10, 0, 10),
    fields=["Ex", "Ey", "Ez"],
    interval=1,      # 每 2dt 存一次
    name="test2",
    start=0,
    stop=500e-15
)
monitor2_adjoint=td.FieldTimeMonitor(
    center=(pml_spacing,rect_center_y, 0.0),
    size=(0,10, 10),
    fields=["Ex", "Ey", "Ez"],
    interval=1,      # 每 2dt 存一次
    name="test2_adjoint",
    start=0,
    stop=500e-15
)
print(f"monitor2_adjoint: {monitor2_adjoint}")
print(f"monitor2_adjoint type: {type(monitor2_adjoint)}")

##原监视器
# mode_spec = td.ModeSpec(num_modes=1, target_neff=nSi)
# R_monitor = td.FieldTimeMonitor(
#     center=[mon_pos_x, mon_pos_y, mon_pos_z+src_pos_z],
#     size=[mon_x, mon_y,0],
#     name="R",
#     start=0,
#     stop=400e-15,
#     interval=2,
#     colocate=True,
#     fields=['Ex', 'Ey', 'Ez']
# )
# S_monitor=td.FieldTimeMonitor(
#     center=[mon_pos_x, mon_pos_y, src_pos_z-mon_pos_z],
#     size=[mon_x, mon_y,0],
#     name="S",
#     start=0,
#     stop=400e-15,
#     interval=2,
#     colocate=True,
#     fields=['Ex', 'Ey', 'Ez']
# )
# s_monitor = td.FluxMonitor(
#     center=[mon_pos_x, mon_pos_y, src_pos_z-mon_pos_z],
#     size=[mon_x, mon_y,0],
#     name="s",
#     freqs=freqs
# )
# t_monitor = td.FluxMonitor(
#     center=[mon_pos_x, mon_pos_y, -mon_pos_z],
#     size=[mon_x, mon_y,0],
#     name="t",
#     freqs=freqs
# )

# r_monitor = td.FluxMonitor(
#     center=[mon_pos_x, mon_pos_y, mon_pos_z+src_pos_z],
#     size=[mon_x, mon_y,0],
#     name="r",
#     freqs=freqs
# )
#透射率频谱监视器
'''
trans_monitor = td.DiffractionMonitor(
  center=[mon_pos_x, mon_pos_y, -mon_pos_z],
    size=[td.inf, td.inf,0],
    name="trans",
    freqs=freqs,
    normal_dir="-"
)
'''
#由介电常数更新为新的几何结构
def update_design(eps, unfold: bool = True) -> List[JaxStructure]:
    nyii = ny
    dr_s_y = dr_size_y
    dr_c_y = dr_center_y
    dr_c_x=dr_center_x
    eps_val = jnp.array(eps).reshape((nx, ny, 1, 1))
    all_structures = []
    '''
    # 定义偏移量
    offsets = [(0, 0), (si_width, 0), (0, si_length), (si_width, si_length)]
    for offset_x, offset_y in offsets:
            # 计算新的中心位置
            new_dr_c_x = dr_c_x + offset_x
            new_dr_c_y = dr_c_y + offset_y
            '''
    coords_x = [(dr_c_x - dr_size_x / 2) + ix * dr_grid_size for ix in range(nx)]
    coords_y = [(dr_c_y-dr_size_y/2) + iy * dr_grid_size for iy in range(nyii)]
    coords = dict(x=coords_x, y=coords_y, z=[0], f=[freq])
    # 生成 eps_components
            
    eps_components = {
                f"eps_{dim}{dim}": JaxDataArray(values=eps_val, coords=coords) for dim in "xyz"
            }
    eps_dataset = JaxPermittivityDataset(**eps_components)
    eps_medium = JaxCustomMedium(eps_dataset=eps_dataset)
    box = JaxBox(center=(dr_c_x, dr_c_y, 0), size=(dr_size_x, dr_s_y, si_thick))#厚度为si_thick不变
    design_structure = JaxStructure(geometry=box, medium=eps_medium)
    all_structures.append(design_structure)
    return all_structures
def foward_sim(
    design_param, beta: float = 0.1, unfold: bool = False, binarize: bool = False
)  -> JaxSimulation:
    # Builds the design region from the design parameters.
    eps = get_eps(design_param, beta, binarize)
    design_structure = update_design(eps, unfold=unfold)
    # Creates a uniform mesh for the design region.
    #adjoint_dr_mesh = td.MeshOverrideStructure(
        #geometry=td.Box(center=(si_width, si_length,si_thick), size=(dr_size_x*2, dr_size_y*2, si_thick)),
       # dl=[dr_grid_size, dr_grid_size, dr_grid_size],
        #enforce=True,
   # )
    #定义仿真区（采用自动非均匀网格）pip list
    return JaxSimulation(
        size=[size_x, size_y, size_z],
        center=[size_x/2,size_y/2, 0],
        grid_spec=td.GridSpec.auto(
            wavelength=wl_max,
            min_steps_per_wvl=6,
           # override_structures=[adjoint_dr_mesh],
        ),
        structures=[sio2_substrate,input_waveguide,output_waveguide],
        input_structures=design_structure,
        sources=[source1],
        monitors=[monitor2,monitor2_adjoint],
        output_monitors=[],
        boundary_spec = bspec_pml,
        run_time=run_time,
        subpixel=True,
    )
init_design=foward_sim(params2)
'''
#检查源设置
position = 0.0
axis = 2
f, (ax1, ax2) = plt.subplots(1, 2, tight_layout=True, figsize=(10, 4))
ax1 = source1.geometry.plot(z=0, facecolor="red", edgecolor="black", ax=ax1)
ax2 = source1.source_time.plot(times=t, ax=ax2)
plt.show()

#检查掩模形状
plt.figure()
plt.imshow(final_mask.T, origin='lower', 
          extent=[x.min(), x.max(), y.min(), y.max()])
plt.scatter(ring_center_x, center_y, c='red', marker='x')
plt.title('Mask Verification')
plt.xlabel('x (μm)')
plt.ylabel('y (μm)')
'''


fig, (ax1,ax2,ax3) = plt.subplots(1, 3, tight_layout=True, figsize=(10, 10))
init_design.plot_eps(z=0, ax=ax1)
init_design.plot_eps(y=0, ax=ax2)
init_design.plot_eps(x=0, ax=ax3)

'''
times = np.linspace(0, 200e-15, 1001)
f, (ax1, ax2) = plt.subplots(1, 2, tight_layout=True, figsize=(10, 4))
ax2 = source2.source_time.plot(times=times, ax=ax2)
plt.show()

#检查电场
f, axis = plt.subplots(1, 3, tight_layout=True, figsize=(10, 3))
for ax, axis in zip(axis, "xyz"):
    ax = init_design.plot(**{axis: 0}, ax=ax)
    ax.set_title(f"axis={axis}, position=0.0")

#ax3= T_monitor.geometry.plot(z=0, facecolor="blueviolet", edgecolor="black")
'''
##问题：1、目标函数过大？2、梯度过小?3、插值影响精细度？
obj_data=time_signal_norm
print(f'检查初设置obj_data:{obj_data}')
#定义FoM
def intensity(values:np.array):
    Intensity=(jnp.abs(jnp.array(values)))
    return jnp.sum(Intensity, axis=(0,1))

def hilbert(x):
    analytic_signal =  scipy_hilbert(x)
    amplitude_envelope = np.abs(analytic_signal)
    return amplitude_envelope
  # 输出形状 (2299,)
#计算FOM值
def fom(sim_data: JaxSimulationData) -> float:
  field_data=sim_data["test2"]
  E_fwd=field_data.Ey.sel(x=rect_center_x, method='nearest')
  print(E_fwd)#Data.array
  E_fwd=hilbert(E_fwd.values)#E(t)与E_obj(t)都需先希尔伯特变化
  origin_data=intensity(E_fwd)#返回强度(强度为所求包络形状)
  origin_data_len=len(origin_data)
  obj_data_len=len(obj_data)
  x_old = np.linspace(0, 1, obj_data_len) 
  x_new = np.linspace(0, 1, origin_data_len)
  interpolation_function = interp1d(x_old, obj_data, kind='linear')
# 对 obj_data 进行插值，得到新的长f'度为 E_fwd_env_len 的数据
  obj_data_resampled = interpolation_function(x_new)
  print(f'插值前{origin_data}')
  print(f'插值后{obj_data_resampled}')
  FOM= jnp.sum(( obj_data_resampled -origin_data)**2)
  print(f'FOM{FOM}')
  return FOM
 # return quad((E_fwd)**2-(E_obj)**2)**2,t_start,t_end)[object_data=E_obj.amp**2]
def penalty(params, beta) -> float:
    """Penalty function based on amount of change in parameters after erosion and dilation."""
    params_processed = pre_process(params, beta=beta)
    ed_penalty = ErosionDilationPenalty(length_scale=filter_radius, pixel_size=dr_grid_size)
    return ed_penalty.evaluate(params_processed)
#获得FOM值
def obj(sim_data,design_param, beta: float = 1.0, verbose: bool = False) -> float:
    fom_val = fom(sim_data)
    feature_size_penalty = penalty(design_param, beta=beta)
    J = fom_val - feature_size_penalty
    print(f'penalty计算不正确：{feature_size_penalty}')
    print(f'目标函数过大{J}')
    return J
#计算伴随源
def amp_adj(sim_data: JaxSimulationData) -> float:
    field_data=sim_data["test2"]
    E_fwd=field_data.Ey.sel(x=rect_center_x, method='nearest')
    E_fwd=hilbert(E_fwd.values)
    E_fwd_env = np.sum(E_fwd, axis=(0, 1))
    print(f'计算伴随源')
    print(f'E_fwd:{E_fwd}')
    print(f'E_fwd_env:{E_fwd_env}')
    E_fwd_env_len = len(E_fwd_env)
    obj_data_len = len(obj_data)
    x_old = np.linspace(0, 1, obj_data_len) 
    x_new = np.linspace(0, 1, E_fwd_env_len) 
    # 使用线性插值方法
    interpolation_function = interp1d(x_old, obj_data, kind='linear')
    # 对 obj_data 进行插值，得到新的长度为 E_fwd_env_len 的数据
    obj_data_resampled = interpolation_function(x_new)#插值后numpy.ndarray可直接反转
    residual = abs(E_fwd_env - obj_data_resampled)
    adj_source = 2 * residual
    return adj_source[::-1]

   # return (2*(E_fwd)**2-(E_obj))**2）*np.conj(E_fwd)
r =monitor2.center
# 源点位置
r_prime = source1.center
'''
#格林函数
def green_function(t_prime, t, r_prime, r, c=3e8):
    distance = np.linalg.norm(np.array(r) - np.array(r_prime))
    delta_t = t - t_prime - distance / c
    sigma = 1e-15
    return np.exp(-delta_t**2 / (2 * sigma**2)) / (4 * np.pi * distance)
#通过格林函数时间逆转
    
time_mesh = sim_data.tmesh 
field_data=sim_data["field_time"]
    #求得伴随场
E_adj=field_data.Ez
E_rev = np.zeros_like(E_adj)
for i, t in enumerate(time_mesh):
        for j, t_prime in enumerate(time_mesh):
            g = green_function(t, t_prime, r, r_prime)
            E_rev[i] += g * E_adj[j]
''' 

def make_adjoint_sim(sim: JaxSimulationData, sim_data_adj):
    # 创建伴随源
#     cw_source_adjoint = td.ContinuousWave(
#     freq0=freq,           # 主频
#     fwidth=freqw,         # 频宽
#     amplitude=amp_adj(sim_data_adj),  # 动态幅度
#     phase=0.0             # 相位
# ) 
    adj_source=amp_adj(sim_data_adj)
    print(f'伴随源太小adj_source:{adj_source}')
    xs,zs=np.linspace(-0.25,0.25,adj_source.shape[0]),np.linspace(-0.25,0.25,adj_source.shape[0])
    x_grid,z_grid = np.meshgrid(xs, zs)
    adj_source= adj_source[:, None] * np.ones_like(x_grid)
    adj_source[:, None, :, None]
    Ex = np.zeros_like(adj_source[:, None, :, None])
    Ez = np.zeros_like(adj_source[:, None, :, None])
    dataset_E = td.FieldDataset(
        Ex=td.ScalarFieldDataArray(
            adj_source[:, None, :, None],
            coords={  # 坐标设置
                "x": xs,       
                "y": [0],      
                "z": zs,       
                "f": [freq0],  
            },
        ),
        Ey=td.ScalarFieldDataArray(
            adj_source[:, None, :, None],
            coords={
                "x": xs,
                "y": [0],
                "z": zs,
                "f": [freq0],
            },
    ),
        Ez=td.ScalarFieldDataArray(
            adj_source[:, None, :, None],
            coords={  # 坐标设置
                "x": xs,       # x 坐标，1D 数组
                "y": [0],      # y 坐标为单一值，假设 y = 0
                "z": zs,       # z 坐标，1D 数组
                "f": [freq0],  # 频率，单一值
            },
    ))

    print(f'转换生成E太小dataset_E:{dataset_E}')
    pulse = td.ContinuousWave(freq0=freq0, fwidth=fwidth)
    src_adj=td.CustomFieldSource(
        source_time=pulse,
        center=r,
        size=(0.5,0,0.5),
        field_dataset=dataset_E,
    )

    # src_adj = td.ModeSource(
    #     center=r,
    #     size=(0.5, 0, 0.5),  # 可以根据需要修改大小
    #     direction="+",
    #     mode_spec=td.ModeSpec(num_modes=1),
    #     mode_index=0,
    #     source_time=cw_source_adjoint,
    #     name="source_adjoint"
    # )
    return sim.updated_copy(sources=[src_adj])

def compute_gradient(sim_data, sim_adj_data):
    E_fwd = intensity(hilbert(sim_data["test2"].Ey.sel(x=rect_center_x, method='nearest').values))
    E_adj = intensity(hilbert(sim_adj_data["test2_adjoint"].Ex.sel(y=rect_center_y,method='nearest').values))[::-1]  # 时间反转
    E_fwd_max = np.max(np.abs(E_fwd))
    print(f'E_fwd_max:{ E_fwd_max}')
    print(f'计算梯度：')
    print(f'type of E_fwd:{type(E_fwd)}')
    #E_fwdd的类型是否能反转
    print(f'E_fwd:{E_fwd}')
    print(f'E_adj:{E_adj}')
    dJ_deps = -2 *(E_fwd * E_adj) * dt
    dJ_deps_max = np.max(np.abs(dJ_deps)) 
    dJ_deps = dJ_deps / dJ_deps_max #归一化
    print(f'type of dJ_deps: {type(dJ_deps)}')
    print(f'J_deps_max:{dJ_deps }')
    return dJ_deps

# 初始化参数
step_size = 0.01
num_steps = 10#10
# 初始化优化器
params_init=params2
optimizer = optax.adam(learning_rate=step_size)#b1b2优化方法超参数，direction（maxime\minimize）
params_i = params_init.copy()
opt_state = optimizer.init(params_i)
sim_init=foward_sim(params_init)
#存储列表
param_vals = []
obj_fn_vals = []
grad_norm_vals = []
field_vals=[]
#优化过程
for i in range(num_steps):
    print(f'step = {i + 1}')
    # 正向模拟
    verbose=False
    sim_i = foward_sim(params_i)
    sim_data_i = run(sim_i, task_name="sim_foward", verbose=verbose, path='data/sim_foward.hdf5') #修改文件储藏位置
    # 伴随模拟
    adjoint_sim_i = make_adjoint_sim(sim_i, sim_data_i)
    adjoint_sim_data_i = run(adjoint_sim_i, task_name="sim_adjoint", verbose=verbose, path='data/lens_adjoint.hdf5') #修改文件储藏位置
    #计算目标值
    val_i=obj(sim_data_i,params_i)
    # 计算梯度(梯度自己算细节?/jax.value_and_grad(obj,has_aux=True))
    grad_i = compute_gradient(sim_data_i, adjoint_sim_data_i)
    # 更新参数

    print(grad_i)
    print(f'type of grad_i{type(grad_i)}')
    print(f'grad_i.shape{grad_i.shape}')
    grad_len=len(grad_i)
    params_len=len(params_i)
    x_old = np.linspace(0, 1, grad_len) 
    x_new = np.linspace(0, 1, params_len) 
    interpolation_function = interp1d(x_old,grad_i, kind='linear')
    grad_resampled = interpolation_function(x_new)
    print(f'grad_resampled:{grad_resampled}')
    updates, opt_state = optimizer.update(grad_resampled, opt_state, params_i)
    params_i = optax.apply_updates(params_i, updates)
    grad_norm_i = jnp.linalg.norm(grad_i)#存储梯度范数
    # 打印状态
    print(f'step={i}')
    print(f'\tval = {val_i:.3e}')
    print(f'\tnorm(grad) = {grad_norm_i:.3e}')
    # 存储历史
    field_vals.append(sim_data_i)
    param_vals.append(params_i.copy())
    grad_norm_vals.append(grad_norm_i)
    obj_fn_vals.append(val_i)

with h5py.File('data.hdf5', 'w') as f:
    f.create_dataset('gradients', data=grad_norm_vals)
    f.create_dataset('fields', data=field_vals)
    f.create_dataset('adjoint_fields', data=obj_fn_vals)
#绘制obj_data与final_data在同一时域坐标
def plot_intensity(params,ax=None,label=None,monitor=None):
    # 获取时间监控数据
    sim=foward_sim(params)
    sim_data = run(sim ,task_name="sim_foward", verbose=False)#, path='D:\时域重构datatest'
    time_data = sim_data[monitor]
    Ey = time_data.Ey.sel(x=rect_center_x, method='nearest')
    Ey_env = hilbert(Ey.values)
    env = np.sum(Ey_env, axis=(0, 1))
    print(f'np.sum Ey_env:{Ey_env}')
    #Intensity = intensity(Ey.values)
    # 获取时间轴
    t = 1e12* Ey.t.values  # 转换为皮秒单位
    ax.plot(t, jnp.sum(Ey.values,axis=(0,1)), label=label)  # 添加label参数以区分曲线
    print(f'jnp.sum:{jnp.sum(Ey.values,axis=(0,1))}')
    ax.set_xlabel("Time (fs)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title("Intensity Comparison")
    ax.grid(True)
    return env,ax
f, (ax1) = plt.subplots(1, 1,figsize=(10, 4))
#plot_intensity(param_vals[-1],ax=ax,label="Optimized Intensity",color="blue")
ax1=plot_intensity(params2,ax=ax1,label=" Intensity",monitor="test2")
plt.show()
import h5py
with h5py.File('/new/path/to/sim_foward.hdf5', 'r') as f:
    print(f'list(f.keys):{list(f.keys())}')  # 输出文件的主键（数据组）
    print(f'f.keys:{f.keys()}')

'''
#频谱计算
def plot_intensity_spectrum(params,ax=None,label=None,monitor=None):
    # 获取时间监控数据
    sim=foward_sim(params)
    sim_data = run(sim ,task_name="sim_foward", verbose=False)#, path='D:\时域重构datatest'
    time_data = sim_data[monitor]
    source_check=source_sim()
    source_data=run(source_check,task_name="source_check", verbose=False)
    s_data=source_data["S"]
    Ez_s=s_data.Ez.sel(z=center_z,method='nearest')
    Ez =time_data.Ez.sel(z=center_z, method='nearest')
    source_signal=jnp.sum(Ez_s.values,axis=(0,1))
    t=Ez_s.t.values
    plt.figure(figsize=(8, 6))
    plt.plot(t, source_signal, label="Source Signal")
    plt.xlabel("Time (s)")
    plt.ylabel("Signal Amplitude")
    plt.title("Source Signal vs Time")
    plt.legend()
    plt.grid(True)
    plt.show()
    transmitted_signal=jnp.sum(Ez.values,axis=(0,1))
    min_len = min(len(transmitted_signal), len(source_signal))
    print(transmitted_signal)
    transmission_spectrum = np.fft.fft((transmitted_signal[:min_len]) / np.abs(source_signal[:min_len]))
    # 计算透射信号强度
    print(transmission_spectrum)
    # 获取波长
   # data_points = np.linspace(wl_min, wl_max, min_len) 
    dt=t[1]-t[0]  
    freqs_range = np.fft.fftfreq(min_len, dt) 
    freqs_range = freqs_range[freqs_range > 0] 
    c = 3e8 
    wavelengths = c / freqs_range
    print(wavelengths)
    ax.plot( wavelengths,np.abs(transmission_spectrum), label=label)  # 添加label参数以区分曲线
    ax.set_xlabel("freqeunce (um)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title("Intensity Comparison")
    ax.grid(True)
    return ax
f, (ax1, ax2) = plt.subplots(1, 2,figsize=(10, 4))
#plot_intensity(param_vals[-1],ax=ax,label="Optimized Intensity",color="blue")
ax1=plot_intensity_spectrum(params_init,ax=ax1,label="T Intensity",monitor="T")
ax2=plot_intensity_spectrum(params_init,ax=ax2,label="R Intensity",monitor="R")
plt.show()

def plot_intensity_spectrum(params,label=None,monitor=None):
    sim=foward_sim(params)
    sim_data = run(sim ,task_name="sim_foward", verbose=False)#, path='D:\时域重构datatest'
    trans_data = sim_data[monitor]
    Intensity= np.abs(jnp.sum(np.array(trans_data.amps),axis=(0,1)))
    fig, ax = plt.subplots()
    ax.plot(wl_range,Intensity,label=label)
    ax.set_xlabel(" Wavelength(um)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title("Transmittance")
    ax.grid(True)
    ax.legend()
    return Intensity,ax
plt.figure(figsize=(8,6))
#ax=plot_intensity_spectrum(params_init,label="Transmittance",monitor="trans")
plt.show()
def plot_intensity_spectrum(params,ax=None,label=None,monitor=None):
    sim=foward_sim(params)
    sim_data = run(sim ,task_name="sim_foward", verbose=False)#, path='D:\时域重构datatest'
    time_data = sim_data[monitor]
    source_data=sim_data["s"]
    Intensity= time_data.flux/source_data.flux
    plt.figure(figsize=(8, 6))
    plt.plot(wl_range,source_data.flux, label="Source Signal")
    ax.plot(wl_range,time_data.flux,label=label)
    ax.set_xlabel(" Wavelength(um)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title("Intensity Comparison")
    ax.grid(True)
    return Intensity,ax
f, (ax1, ax2,ax3) = plt.subplots(1,3,figsize=(10, 4))
#plot_intensity(param_vals[-1],ax=ax,label="Optimized Intensity",color="blue")
ax1=plot_intensity_spectrum(params_init,ax=ax1,label="T Intensity",monitor="t")
ax2=plot_intensity_spectrum(params_init,ax=ax2,label="R Intensity",monitor="r")
ax3=plot_intensity_spectrum(params_init,ax=ax3,label="s Intensity",monitor="s")
plt.show()

'''