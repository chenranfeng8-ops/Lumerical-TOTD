import matplotlib.pylab as plt
import numpy as np
import tidy3d as td
try:
    import gdstk
except Exception as e:
    gdstk = None
    print(f"Optional dependency 'gdstk' not available: {e}. Continuing without GDS features.")
import os
print(os.getcwd())  # 打印当前工作目录
import sys
import os
import shutil
import time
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
    JaxStructure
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
try:
    import optax
except Exception as _optax_err:
    print(f"Optional dependency 'optax' not available: {_optax_err}. Using lightweight fallback optimizer for debugging.")
    # Provide a minimal fallback with the same interface used in this script:
    # - optax.adam(learning_rate) -> object with .init(params) and .update(grads, state, params)
    class _SimpleFallbackOptimizer:
        def __init__(self, lr: float):
            self.lr = float(lr)

        def init(self, params):
            # return a simple empty state
            return {}

        def update(self, grads, state, params=None):
            # grads -> updates (optax returns updates to add to params)
            try:
                updates = -self.lr * jnp.asarray(grads)
            except Exception:
                # fallback to numpy if jnp not available at runtime
                updates = -self.lr * np.asarray(grads)
            return updates, state

    class _FallbackModule:
        def adam(self, learning_rate=1e-3):
            return _SimpleFallbackOptimizer(learning_rate)

    optax = _FallbackModule()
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
run_time = 50e-12
fiber_tilt = 10.0  # Fiber tilt angle (degrees).
'''
设定初始几何结构
'''
si_thick = 0.5#0.22
# si_length =si_width = 0.75 
sio2_thick = 6
#设计区域设置
dr_grid_size =0.15
pml_spacing = 0.1#（z方向PML)
 
eta = 0.50  # Threshold value 
# 最小特征尺寸
min_feature_size = 0.1
filter_radius = min_feature_size
eff_inf = 1000
beta_min = 1.0
beta_max = 30.0
#间距
# ring_spacing= 0.75 # 圆环x方向圆心间距
# ring_rect_spacing=0.155#圆环与长方体间距
rect_length=20#长方长度0.72
rect_width =20 # 长方宽度0.15
# dr_size_x = 60
# dr_size_y = 60#1
#模拟边界带pmlbuff
size_x =60+2 * pml_spacing#1
size_y =60+2 * pml_spacing#1
size_z = si_thick+ 2 * pml_spacing+sio2_thick#size_z???
nx = int(rect_width / dr_grid_size)
ny = int(rect_length / dr_grid_size)
npar = int(nx * ny)
dr_size_x = nx*dr_grid_size
dr_size_y = ny*dr_grid_size
dr_center_x = dr_size_x/2+30+pml_spacing
dr_center_y=dr_size_y/2+30+pml_spacing
# 坐标化
x= jnp.linspace(dr_center_x-dr_size_x/2, dr_center_x+dr_size_x/2, nx)
y = jnp.linspace(dr_center_y-dr_size_y/2, dr_center_y+dr_size_y/2, ny)
X, Y = jnp.meshgrid(x, y, indexing='ij')
print(f'nx,ny:{nx},{ny}')
# 结构参数
# ring_radius = 0.1675 # 环形半径 (μm)
# ring_width = 0.115   # 环宽度 (μm)
center = (nx//2, ny//2) #???
center_z = size_z / 2 - pml_spacing - si_thick / 2
src_pos_z =  center_z + si_thick/2 + 0.05
#监视器位置
mon_pos_x = size_x / 2 
mon_pos_y=size_y/2
# mon_pos_z=(src_pos_z)/2
# mon_x = int(4 * si_width / dr_grid_size) * dr_grid_size
# mon_y = int(4 * si_width / dr_grid_size) * dr_grid_size

#材料
nSi = 3.48 # Silicon refractive index.
nSiO2 = 1.44  # Silica refractive index.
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
         X, Y, dr_center_x,dr_center_y, rect_length, rect_width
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
     geometry = td.Box(center = [15+pml_spacing, rect_center_y, si_thick/2], size = [30, 0.5, si_thick]), 
     name = 'input_waveguide', 
     medium =mat_si 
 )

output_waveguide = td.Structure(
     geometry = td.Box(center = [rect_center_x, 15+pml_spacing, si_thick/2], size = [0.5, 30, si_thick]), 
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
    par = par.at[0: 0 : int((0.5) / dr_grid_size) + 1].set(1)
    return par
def pre_process(params, beta):
    """Get the permittivity values (1, eps_wg) array as a function    of the parameters (0,1)"""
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
t_max = 50e-12   #50ps=50000fs 
t = np.linspace(0, t_max, 2**14)         # fwidth 控制源的“升起”时间，而 CW 模式频谱很窄
# 定义 CW 光源
# Use a time-domain Gaussian pulse as the primary source so the
# time-domain monitor and envelope objective observe actual pulse energy
# Construct GaussianPulse and try to set an explicit time-offset so the pulse
# peaks near 15 ps. Different tidy3d versions use different kwarg names
# (e.g. 't0' or 'offset'), so try them then fallback to default.
try:
    pulse_source = td.GaussianPulse(freq0=freq0, fwidth=fwidth, t0=15e-12)
    print("GaussianPulse created with t0=15ps")
except Exception as e:
    # Some tidy3d/pydantic versions raise ValidationError (not TypeError)
    print(f"GaussianPulse(t0=...) rejected: {type(e).__name__}: {e}")
    try:
        pulse_source = td.GaussianPulse(freq0=freq0, fwidth=fwidth, offset=15e-12)
        print("GaussianPulse created with offset=15ps")
    except Exception as e2:
        print(f"GaussianPulse(offset=...) rejected: {type(e2).__name__}: {e2}")
        # Fall back to constructing a GaussianPulse without explicit time offset
        pulse_source = td.GaussianPulse(freq0=freq0, fwidth=fwidth)
        print("GaussianPulse created without explicit time offset (version may not support t0/offset)")
# By default enable explicit CustomFieldSource to avoid tidy3d GaussianPulse
# t0/offset compatibility issues. Can still be disabled by setting
# USE_CUSTOM_FIELD=0 in the environment if desired.
USE_CUSTOM_FIELD = os.getenv('USE_CUSTOM_FIELD', '1') != '0'
if USE_CUSTOM_FIELD:
    print("USE_CUSTOM_FIELD default=1: will construct an explicit CustomFieldSource for the forward source")
# Build a CustomFieldSource with an explicit time-domain Gaussian envelope
# so we can guarantee the pulse peaks near 15 ps even if the tidy3d
# GaussianPulse constructor doesn't accept a time-offset.
def _make_envelope(t, peak_time=15e-12, fwhm=1e-12, baseline=0.05, scale=1.0):
    """Construct a simple normalized Gaussian envelope sampled at times t."""
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    env = np.exp(-0.5 * ((t - peak_time) / sigma) ** 2)
    env /= np.max(env) + 1e-16
    return (baseline + (1.0 - baseline) * env) * scale


def make_field_time_monitor(**kwargs):
    """Compatibility wrapper for td.FieldTimeMonitor that drops
    unsupported kwargs like `normalize_index` on older tidy3d versions.
    """
    try:
        return td.FieldTimeMonitor(**kwargs)
    except Exception:
        kw = dict(kwargs)
        kw.pop("normalize_index", None)
        return td.FieldTimeMonitor(**kw)

try:
    t_src = np.linspace(0.0, run_time, 200)
    env_src = _make_envelope(t_src, peak_time=15e-12, fwhm=1e-12, baseline=0.0, scale=1.0)
    # create a simple 1x1 spatial field (y single point) and broadcast as needed
    data_arr = env_src[:, None, None, None]
    dataset_src = td.FieldDataset(
        Ey=td.ScalarFieldDataArray(
            data_arr,
            coords={
                "t": list(t_src),
                "x": [0.0],
                "y": [0.0],
                "z": [0.0],
            },
        )
    )
    source1 = td.CustomFieldSource(
        source_time=pulse_source,
        center=(pml_spacing, rect_center_y, 0),
        size=(0, 1, 0.5),
        field_dataset=dataset_src,
        name="pulse_custom_source",
    )
    print("Using CustomFieldSource for forward source with explicit 15ps envelope")
except Exception as e:
    # Fallback to previous ModeSource if CustomFieldSource construction fails
    print(f"CustomFieldSource construction failed ({e}), falling back to ModeSource with GaussianPulse")
    source1 = td.ModeSource(
        center=(pml_spacing,40, 0),
        size=(0,0.5,0.5),
        direction="+",
        mode_spec=td.ModeSpec(num_modes=1),
        mode_index=0,
        source_time=pulse_source,
        name="pulse_mode_source_fallback",
    )

# If the environment requests forcing the explicit CustomFieldSource but the
# initial attempt failed (e.g. due to API mismatches), try a second, simpler
# construction that doesn't rely on td.ScalarFieldDataArray metadata
if USE_CUSTOM_FIELD and ('pulse_custom_source' not in locals()):
    try:
        print("USE_CUSTOM_FIELD set but previous CustomFieldSource attempt failed; trying simpler construction...")
        t_src = np.linspace(0.0, run_time, 200)
        env_src = _make_envelope(t_src, peak_time=15e-12, fwhm=1e-12, baseline=0.0, scale=1.0)
        data_arr = env_src[:, None, None, None]
        dataset_src = td.FieldDataset(Ey=td.ScalarFieldDataArray(data_arr))
        source1 = td.CustomFieldSource(
            source_time=pulse_source,
            center=(pml_spacing, rect_center_y, 0),
            size=(0, 1, 0.5),
            field_dataset=dataset_src,
            name="pulse_custom_source_simple",
        )
        print("Fallback simple CustomFieldSource created successfully")
    except Exception as e:
        print(f"Simple CustomFieldSource construction also failed: {e}; continuing with ModeSource/GaussianPulse fallback")

# Debug: report source_time object details so we can confirm pulse timing
try:
    st = source1.source_time
    print(f"source_time type: {type(st)}")
    for k in ("freq0", "fwidth", "t0", "delay", "offset"):
        if hasattr(st, k):
            print(f"source_time.{k} = {getattr(st, k)}")
except Exception:
    print("Could not introspect source_time object for timing info.")

#生成E_object

def generate_E_object(total_time=30e-12, n_points=10000, peak_time=15e-12, fwhm=8e-12, baseline=0.05):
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
    dt_obj=t[1]-t[0]
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    env = np.exp(-0.5 * ((t - peak_time) / sigma)**2)
    env /= np.max(env) + 1e-16
    envelope = baseline + (1.0 - baseline) * env
    return dt_obj,t, envelope

# 示例：中心 15 ps，FWHM 8 ps（按需增大为 12ps/20ps）
ptime = 15e-12
fwhm_time = 1e-12
dt, t_obj, time_signal_norm = generate_E_object(total_time=30e-12, n_points=10000, peak_time=ptime, fwhm=fwhm_time, baseline=0)

# 截取 10~20 ps 范围的信号
time_mask = (t_obj >= 10e-12) & (t_obj <= 20e-12)
t_obj = t_obj[time_mask]
time_signal_norm = time_signal_norm[time_mask]

# 修改监视器设置，仅监视 10~20 ps 的电场（使用兼容性包装器，避免向旧版本 tidy3d 传递不支持的参数）
monitor2 = make_field_time_monitor(
    center=(rect_center_x, 15 + pml_spacing, 0.0),
    size=(10, 0, 10),
    fields=["Ex", "Ey", "Ez"],
    interval=20,  # 每 2dt 存一次
    name="test2",
    start=10e-12,
    stop=20e-12,
    normalize_index=None,
)

monitor2_adjoint = make_field_time_monitor(
    center=(pml_spacing, rect_center_y, 0.0),
    size=(0, 10, 10),
    fields=["Ex", "Ey", "Ez"],
    interval=20,  # 每 2dt 存一次
    name="test2_adjoint",
    start=10e-12,
    stop=20e-12,
    normalize_index=None,
)
#方块测试源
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
# T_monitor = td.FieldTimeMonitor(
#     center=[mon_pos_x, mon_pos_y, -mon_pos_z],
#     size=[mon_x, mon_y,0],
#     name="T",
#     start=0,
#     stop=400e-15,
#     interval=2,
#     colocate=True,
#     fields=['Ex', 'Ey', 'Ez']
#)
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
def make_field_time_monitor(**kwargs):
    """Create a FieldTimeMonitor, but tolerate older tidy3d versions that
    don't accept the `normalize_index` kwarg. If the direct constructor
    raises, remove `normalize_index` and retry.
    """
    try:
        return td.FieldTimeMonitor(**kwargs)
    except Exception:
        kw = dict(kwargs)
        kw.pop("normalize_index", None)
        return td.FieldTimeMonitor(**kw)


# create monitors via the compatibility helper
monitor2 = make_field_time_monitor(
    center=(rect_center_x, 15 + pml_spacing, 0.0),
    size=(10, 0, 10),
    fields=["Ex", "Ey", "Ez"],
    interval=20,      # 每 2dt 存一次
    name="test2",
    start=10e-12,
    stop=20e-12,
    normalize_index=None,
)
monitor2_adjoint = make_field_time_monitor(
    center=(pml_spacing+15,rect_center_y, 0.0),
    size=(0,10, 10),
    fields=["Ex", "Ey", "Ez"],
    interval=20,      # 每 2dt 存一次
    name="test2_adjoint",
    start=10e-12,
    stop= 20e-12,
    normalize_index=None,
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
    dr_s_y = dr_size_y
    dr_c_y = dr_center_y
    dr_c_x=dr_center_x
    # Ensure eps array has no NaN/Inf before creating the dataset; replace NaN with eps_min
    eps_val = jnp.array(eps).reshape((nx, ny, 1, 1))
    # Sanitize any NaN/Inf values which would cause pydantic/CustomMedium validation to fail
    try:
        eps_val = jnp.nan_to_num(eps_val, nan=eps_min, posinf=eps_max, neginf=eps_min)
    except Exception:
        # Fallback for environments where jnp.nan_to_num is not available at runtime
        arr = np.asarray(eps_val)
        arr = np.nan_to_num(arr, nan=eps_min, posinf=eps_max, neginf=eps_min)
        eps_val = jnp.array(arr)
    '''
    # 定义偏移量
    offsets = [(0, 0), (si_width, 0), (0, si_length), (si_width, si_length)]
    for offset_x, offset_y in offsets:
            # 计算新的中心位置
            new_dr_c_x = dr_c_x + offset_x
            new_dr_c_y = dr_c_y + offset_y
            '''
    all_structure=[]
    coords_x = [(dr_c_x - dr_size_x / 2) + ix * dr_grid_size for ix in range(nx)]
    coords_y = [(dr_c_y-dr_size_y/2) + iy * dr_grid_size for iy in range(ny)]
    coords = dict(x=coords_x, y=coords_y, z=[0], f=[freq])
    # 生成 eps_components    
    eps_components = {
                f"eps_{dim}{dim}": JaxDataArray(values=eps_val, coords=coords) for dim in "xyz"
            }
    eps_dataset = JaxPermittivityDataset(**eps_components)
    eps_medium = JaxCustomMedium(eps_dataset=eps_dataset)
    box = JaxBox(center=(dr_center_x, dr_center_y, si_thick/2), size=(rect_length, rect_width, si_thick))#厚度为si_thick不变，中心对齐
    design_structure = JaxStructure(geometry=box, medium=eps_medium)
    all_structure.append(design_structure)
    return all_structure
def foward_sim(
    design_param, beta: float = 0.1, unfold: bool = False, binarize: bool = False
)  -> JaxSimulation:
    # Builds the design region from the design parameters.
    eps = get_eps(design_param, beta, binarize)
    design_structure = update_design(eps, unfold=unfold)
    # Creates a uniform mesh for the design region.
    adjoint_dr_mesh = td.MeshOverrideStructure(
        geometry=td.Box(center=(dr_center_x, dr_center_y, si_thick/2), size=(dr_size_x, dr_size_y, si_thick)),
        dl=[dr_grid_size, dr_grid_size, dr_grid_size],
        enforce=True,
    )
    #定义仿真区（采用自动非均匀网格）pip list
    return JaxSimulation(
        size=[size_x, size_y, size_z],
        center=[size_x/2,size_y/2, 0],
        grid_spec=td.GridSpec.auto(
            wavelength=wl_max,
            min_steps_per_wvl=6,
            override_structures=[adjoint_dr_mesh],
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


print(f'params2:{params2}')
init_design=foward_sim(params2)
fig, (ax1,ax2,ax3) = plt.subplots(1, 3, tight_layout=True, figsize=(10, 10))
init_design.plot_eps(z=0, ax=ax1)
init_design.plot_eps(y=0, ax=ax2)
init_design.plot_eps(x=0, ax=ax3)
os.makedirs("misc", exist_ok=True)
plt.savefig("misc/initial_design.png", dpi=200)
plt.close()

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
#定义FoM
def intensity(values: np.array):
    """对空间维聚合，保留最后一维(时间)。使用空间均值避免尺度随像素数放大。"""
    arr = jnp.asarray(values)
    # 除最后一维(时间)外的所有维度视为空间维
    axes = tuple(range(arr.ndim - 1))
    mag = jnp.abs(arr)
    summed = jnp.sum(mag, axis=axes) if axes else mag
    n_pix = int(np.prod([arr.shape[a] for a in axes])) if axes else 1
    return summed / max(n_pix, 1)
def hilbert(x):
    """沿最后一维(时间轴)做希尔伯特包络，返回幅值。"""
    arr = np.asarray(x)
    analytic_signal = scipy_hilbert(arr, axis=-1)
    amplitude_envelope = np.abs(analytic_signal)
    return amplitude_envelope

#计算FOM值
def fom(sim_data: JaxSimulationData) -> float:
  field_data=sim_data["test2"]
  E_fwd=field_data.Ey.sel(x=rect_center_x, method='nearest')
  print(E_fwd)#Data.array
  E_fwd=hilbert(E_fwd.values)#E(t)与E_obj(t)都需先希尔伯特变化
 # 对空间维做均值(非求和)，得到单通道时间序列；再做 max 归一化，便于与目标包络对齐
  origin_data=intensity(E_fwd)
  origin_data = origin_data 
 # 调试输出：长度与范围
  print(f"origin_data len={len(origin_data)}, min={np.min(origin_data):.3g}, max={np.max(origin_data):.3g}")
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
    E_fwd_env = intensity(E_fwd)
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
    adj_source = adj_source / (np.max(np.abs(adj_source)) + 1e-8) #归一化防止射入过小
    return adj_source[::-1]

   # return (2*(E_fwd)**2-(E_obj))**2）*np.conj(E_fwd)
r =monitor2.center
# 源点位置
r_prime = source1.center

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
    # Use a time-domain Gaussian pulse for the adjoint custom field source as well
    pulse = td.GaussianPulse(freq0=freq0, fwidth=fwidth)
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


# Lightweight local FAST_SIM mode for debugging without cloud credits.
# When FAST_SIM=1, run_sim will return a fake JaxSimulationData-like object
# that provides the minimal interface used by the rest of the script
# (sim_data["test2"].Ey.sel(...).values, sim_data["test2_adjoint"].Ex.sel(...).values, and .t.values).
FAST_SIM = os.getenv('FAST_SIM', '0') == '1'
import types

class _FakeSel:
    def __init__(self, values, t):
        self.values = np.asarray(values)
        # emulate xarray's .t.values attribute used later
        self.t = types.SimpleNamespace(values=np.asarray(t))

class _FakeField:
    def __init__(self, values, t):
        self._sel = _FakeSel(values, t)
    def sel(self, *args, **kwargs):
        return self._sel

class _FakeSimData(dict):
    """Dict-like object; keys like 'test2' map to objects with Ey/Ex attributes."""
    pass

def _make_envelope(t, peak_time=15e-12, fwhm=1e-12, baseline=0.05, scale=1.0):
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    env = np.exp(-0.5 * ((t - peak_time) / sigma) ** 2)
    env /= np.max(env) + 1e-16
    envelope = baseline + (1.0 - baseline) * env
    return envelope * scale

def run_sim(sim, task_name="sim", verbose=False, path=None, params=None):
    """Wrapper around tidy3d.plugins.adjoint.web.run.
    If FAST_SIM enabled, returns fake simulation data for forward/adjoint runs.
    Otherwise delegates to the real `run` function imported from tidy3d.
    """
    if not FAST_SIM:
        return run(sim, task_name=task_name, verbose=verbose, path=path)

    # FAST_SIM behaviour: produce a simple time series envelope whose amplitude
    # depends weakly on `params` (if provided). The returned object mimics the
    # minimal fields used by the rest of the script.
    # pick monitor time window (10..20 ps) for cheap simulation
    t_sim = np.linspace(10e-12, 20e-12, 200)
    # scale depends on mean(params) if available, else 0.5
    if params is None:
        scale = 0.5
    else:
        try:
            scale = float(np.mean(np.asarray(params)))
            # map mean in [0,1] shito a useful amplitude range
            scale = 0.3 + 0.7 * np.clip(scale, 0.0, 1.0)
        except Exception:
            scale = 0.5

    env = _make_envelope(t_sim, peak_time=15e-12, fwhm=1e-12, baseline=0.05, scale=scale)

    fake = _FakeSimData()
    # attach params for analytic FAST_SIM gradients
    fake['_params'] = np.asarray(params) if params is not None else None
    if 'adjoint' in (task_name or '').lower():
        # adjoint expects Ex on key 'test2_adjoint'
        fake['test2_adjoint'] = types.SimpleNamespace(Ex=_FakeField(env[::-1], t_sim))
    else:
        # forward returns Ey on key 'test2'
        fake['test2'] = types.SimpleNamespace(Ey=_FakeField(env, t_sim))
    if verbose:
        print(f"FAST_SIM: returning fake sim data for '{task_name}' (scale={scale:.3f})")
    return fake

def compute_gradient(sim_data, sim_adj_data):
    # FAST_SIM analytic gradient branch: compute gradient directly from params
    if FAST_SIM:
        try:
            params = sim_data.get('_params') if isinstance(sim_data, dict) else None
        except Exception:
            params = None
        if params is None:
            try:
                params = sim_adj_data.get('_params') if isinstance(sim_adj_data, dict) else None
            except Exception:
                params = None
        if params is not None:
            # params shape (nx, ny)
            p = jnp.asarray(params)
            # simple quadratic objective J = sum((p - rect_mask)^2)
            # choose a target different from initial params to produce non-zero gradient for testing
            target_mask = 1.0 - jnp.asarray(rect_mask)
            spatial_grad = 2.0 * (p - target_mask)
            # reduce to 1D along x by averaging over y (so length == nx)
            grad_1d_x = jnp.mean(spatial_grad, axis=1)
            print(f"FAST_SIM analytic spatial grad: mean={float(jnp.mean(grad_1d_x)):.3e}, max={float(jnp.max(grad_1d_x)):.3e}")
            return grad_1d_x

    # Diagnostics: check sim_data keys and existence of monitors
    try:
        keys_fwd = list(sim_data.keys()) if hasattr(sim_data, 'keys') else []
    except Exception:
        keys_fwd = []
    try:
        keys_adj = list(sim_adj_data.keys()) if hasattr(sim_adj_data, 'keys') else []
    except Exception:
        keys_adj = []
    print(f"compute_gradient: sim_data keys={keys_fwd}, sim_adj_data keys={keys_adj}")

    # Safely extract forward and adjoint time-series and print stats
    try:
        Ey_sel = sim_data["test2"].Ey.sel(x=rect_center_x, method='nearest')
        E_fwd_raw = np.asarray(Ey_sel.values)
        t_fwd = np.asarray(Ey_sel.t.values) if hasattr(Ey_sel, 't') else None
    except Exception as e:
        print(f"Failed to extract forward Ey time-series: {e}")
        E_fwd_raw = None
        t_fwd = None

    try:
        Ex_sel_adj = sim_adj_data["test2_adjoint"].Ex.sel(y=rect_center_y, method='nearest')
        E_adj_raw = np.asarray(Ex_sel_adj.values)
        t_adj = np.asarray(Ex_sel_adj.t.values) if hasattr(Ex_sel_adj, 't') else None
    except Exception as e:
        print(f"Failed to extract adjoint Ex time-series: {e}")
        E_adj_raw = None
        t_adj = None

    # Print basic stats
    def _arr_stats(name, arr, tarr=None):
        if arr is None:
            print(f"{name}: None")
            return
        arr = np.asarray(arr)
        print(f"{name}.shape={arr.shape}, min={arr.min():.3e}, max={arr.max():.3e}, mean={arr.mean():.3e}")
        if tarr is not None:
            print(f"{name}.t: len={len(tarr)}, tmin={tarr.min() if tarr is not None else None}, tmax={tarr.max() if tarr is not None else None}")

    _arr_stats('E_fwd_raw', E_fwd_raw, t_fwd)
    _arr_stats('E_adj_raw', E_adj_raw, t_adj)

    # Compute analytic envelopes and sensitivity if arrays are present
    if (E_fwd_raw is None) or (E_adj_raw is None):
        print("One of forward/adjoint arrays is missing; returning zero gradient")
        return jnp.zeros((1,))

    try:
        E_fwd_env = intensity(hilbert(E_fwd_raw))
        E_adj_env = intensity(hilbert(E_adj_raw))[::-1]
    except Exception as e:
        print(f"Hilbert/envelope computation failed: {e}")
        return jnp.zeros((1,))

    print(f"E_fwd_env: min={E_fwd_env.min():.3e}, max={E_fwd_env.max():.3e}, mean={E_fwd_env.mean():.3e}")
    print(f"E_adj_env: min={E_adj_env.min():.3e}, max={E_adj_env.max():.3e}, mean={E_adj_env.mean():.3e}")

    # 原始时间域灵敏度 (dJ/d eps)
    try:
        dJ_deps = -2.0 * (E_fwd_env * E_adj_env) * dt
        print(f"dJ_deps: min={dJ_deps.min():.3e}, max={dJ_deps.max():.3e}, mean={dJ_deps.mean():.3e}")
    except Exception as e:
        print(f"Failed to compute dJ_deps: {e}")
        return jnp.zeros((1,))

    # 链式法则：dJ/dparams = dJ/d eps * d eps/d params, 而 deps/dparams = eps_max - eps_min
    eps_range = float(eps_max - eps_min)
    print(f'Applying chain-rule factor eps_range={eps_range:.3e} to gradient')
    try:
        grad_out = dJ_deps * eps_range
        print(f"grad_out stats: min={grad_out.min():.3e}, max={grad_out.max():.3e}, mean={grad_out.mean():.3e}")
    except Exception as e:
        print(f"Failed to compute grad_out: {e}")
        return jnp.zeros((1,))

    # Sanitize gradient: replace NaN/Inf with safe finite numbers (NaN -> 0)
    try:
        grad_out = jnp.nan_to_num(grad_out, nan=0.0, posinf=1e6, neginf=-1e6)
        # report any sanitization performed
        n_nan = int(jnp.sum(jnp.isnan(grad_out)))
        # after nan_to_num there should be no NaNs, but keep a defensive check
        if n_nan > 0:
            print(f"Warning: grad_out contained {n_nan} NaNs after nan_to_num (unexpected)")
    except Exception:
        # Fallback to numpy-based sanitization if jnp.nan_to_num not available
        arr = np.asarray(grad_out)
        arr = np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6)
        grad_out = jnp.array(arr)

    return grad_out


# 初始化参数
step_size = 0.2
# Increased for debugging: run 20 optimization steps when requested
num_steps = 20
# 初始化优化器
params_init=params2
curr_lr = float(step_size)
optimizer = optax.adam(learning_rate=curr_lr)#b1b2优化方法超参数，direction（maxime\minimize）
params_i = params_init.copy()
opt_state = optimizer.init(params_i)
sim_init=foward_sim(params_init)
if os.getenv('FAST_RUN', '0') == '1':
    print("FAST_RUN enabled: reducing num_steps and run_time for a quick smoke test.")
    num_steps = 1
    # run_time 在仿真构建时引用，适度减小总时间窗
    run_time = min(run_time, 10e-12)
import pickle
import os
# If optax is available, report its version for debugging compatibility
try:
    import optax as _optax_check
    try:
        print(f"optax version: {_optax_check.__version__}")
    except Exception:
        pass
except Exception:
    pass
directory = 'misc'
if not os.path.exists(directory):
    os.makedirs(directory)
# where to store history
history_fname = "D:/grating_coupler_history.pkl"  
def save_history(history_dict: dict) -> None:
    
    with open(history_fname, "wb") as file:
        pickle.dump(history_dict, file)
def load_history() -> dict:
    
    with open(history_fname, "rb") as file:
        history_dict = pickle.load(file)
    return history_dict
# 如果需要清空历史以避免从损坏的 checkpoint 恢复（例如 params 含 NaN），
# 可在运行前设置环境变量 CLEAR_HISTORY=1 或在 PowerShell 中运行：
# $env:CLEAR_HISTORY = '1'; python TOTD_1.py
if os.getenv('CLEAR_HISTORY', '0') == '1' and os.path.exists(history_fname):
    # 将原历史备份到同目录的 .bak_<timestamp> 文件，然后删除原文件
    bak_name = history_fname + f".bak_{int(time.time())}"
    try:
        shutil.move(history_fname, bak_name)
        print(f"Existing history moved to {bak_name} due to CLEAR_HISTORY=1")
    except Exception as e:
        print(f"Failed to backup existing history file: {e}; will proceed and overwrite if needed.")

try:
    history_dict = load_history()
    opt_state = history_dict["opt_states"][-1]
    params = history_dict["params"][-1]
    # 同步恢复参数到当前优化变量，避免 opt_state 与 params_i 不一致
    params_i = jnp.asarray(params)
    field_data=history_dict["field_vals"][-1]
    grad=history_dict["gradients"][-1]
    num_iters_completed = len(history_dict["params"])
    print("Loaded optimization checkpoint from file.")
    print(f"Found {num_iters_completed} iterations previously completed out of {num_steps} total.")
    if num_iters_completed < num_steps:
        print("Will resume optimization.")
    else:
        print("Optimization completed, will return results.")
except FileNotFoundError:
    params = np.array(params2)
    opt_state = optimizer.init(params)
    history_dict = dict(
        values=[],
        params=[],
        gradients=[],
        opt_states=[opt_state],
        field_vals=[],
        data=[],
        param_delta_norms=[],
        param_changed_frac=[],
        
    )

# 确保 params_i 已正确初始化为 params2，且不包含 NaN/Inf
try:
    params_i  # check if exists from resume
except NameError:
    params_i = jnp.asarray(params2)

# 如果从历史恢复得到的参数包含 NaN/Inf，则回退到初始 params2 并重建 opt_state
if jnp.any(jnp.isnan(params_i)) or jnp.any(jnp.isinf(params_i)):
    print("Warning: loaded params_i contains NaN/Inf. Falling back to params2 and reinitializing optimizer state.")
    params_i = jnp.asarray(params2)
    opt_state = optimizer.init(params_i)
    # reset history to avoid repeatedly loading bad checkpoint
    history_dict = dict(
        values=[],
        params=[],
        gradients=[],
        opt_states=[opt_state],
        field_vals=[],
        data=[],
        param_delta_norms=[],
        param_changed_frac=[],
    )

# If the initial parameters are all at the 0/1 boundary, inject a tiny jitter so
# the optimizer and gradient can produce non-zero updates (prevents immediate
# saturation and zero-gradient deadlock). This is low-risk and only perturbs
# the initial design slightly.
try:
    all_zero = bool(jnp.all(params_i == 0))
    all_one = bool(jnp.all(params_i == 1))
except Exception:
    arr_tmp = np.asarray(params_i)
    all_zero = bool(np.all(arr_tmp == 0))
    all_one = bool(np.all(arr_tmp == 1))

if all_zero or all_one:
    print("Initial params are all on the boundary (all 0 or all 1). Injecting small jitter to escape boundary.")
    jitter = jnp.asarray(np.random.normal(scale=0.01, size=params_i.shape))
    params_i = jnp.clip(params_i + jitter, 0.0, 1.0)
    # Reinitialize optimizer state to avoid momentum from previous (invalid) state
    opt_state = optimizer.init(params_i)

# --- CLEAN START FOR LOGS: backup old CSV to avoid mixed/NaN records ---
log_path = os.path.join("misc", "opt_progress.csv")
if os.path.exists(log_path):
    try:
        bak = log_path + f".bak_{int(time.time())}"
        shutil.move(log_path, bak)
        print(f"Existing log backed up to {bak}")
    except Exception as _:
        print("Could not backup old opt_progress.csv; will overwrite.")

# conservative initial hyper-params for the first few iterations to avoid huge updates
CONSERVE_STEPS = int(os.getenv('CONSERVE_STEPS', '5'))
CONSERVE_MAX_STEP = float(os.getenv('CONSERVE_MAX_STEP', '0.02'))
CONSERVE_LR = float(os.getenv('CONSERVE_LR', '0.02'))
CONSERVE_GRAD_SCALE = float(os.getenv('CONSERVE_GRAD_SCALE', '1.0'))


def diagnose_issue(grad, obj_val, params, step):
    """
    自动检查优化问题的原因。
    
    参数：
    - grad: 当前梯度。
    - obj_val: 当前目标函数值。
    - params: 当前参数。
    - step: 当前优化步数。
    """
    print("\nDiagnosing optimization issue...")
    if jnp.linalg.norm(grad) < 1e-8:
        print("Issue: Gradient norm is very small. Parameters may have converged.")
    elif jnp.any(jnp.isnan(grad)) or jnp.any(jnp.isinf(grad)):
        print("Issue: Gradient contains NaN or Inf values. Check gradient computation.")
    elif step == 0:
        print("Issue: No optimization steps completed. Check initial conditions.")
    else:
        print("Issue: Learning rate may be too small or optimization is stuck.")
    print(f"Objective value: {obj_val:.6e}")
    print(f"Gradient norm: {jnp.linalg.norm(grad):.6e}")

#存储列表
param_vals = []
obj_fn_vals = []
grad_norm_vals = []
field_vals=[]
params_prev = None  
#优化过程
# Watchdog 阈值与状态
grad_norm_min = 1e-6
param_change_min = 1e-2
rel_improve_min = 1e-4
patience = 3
no_improve_count = 0
max_lr = 2e-1
min_lr = 1e-4





lr_scale_down = 0.5
max_auto_tune = 2
auto_tune_count = 0
grad_scale = 1
# cap for grad_scale to avoid runaway amplification during watchdog tuning
max_grad_scale = 3.0
best_val = np.inf
prev_val = None
enable_grad_flip = True
max_grad_flip = 1
grad_sign =1
grad_flip_count = 0

# 在优化过程中添加参数监控功能
for i in range(num_steps):
    print(f'step = {i + 1}')
    # 正向模拟
    verbose = True
    # For the first CONSERVE_STEPS iterations use a gentler projection (small beta)
    # Optionally allow forcing no projection during conserve steps via env var
    # By default, avoid strong projection during initial CONSERVE_STEPS to
    # prevent projection-induced zero gradients. Can be disabled by
    # FORCE_NO_PROJECTION=0 in the environment.
    FORCE_NO_PROJECTION = os.getenv('FORCE_NO_PROJECTION', '1') != '0'
    if (i < CONSERVE_STEPS) and FORCE_NO_PROJECTION:
        sim_beta = 0.0
    else:
        sim_beta = float(1.0) if i < CONSERVE_STEPS else float(beta_max)
    sim_i = foward_sim(params_i, beta=sim_beta)
    print("Launching forward simulation...")
    sim_data_i = run_sim(sim_i, task_name="sim_foward", verbose=verbose, path='data/sim_foward.hdf5', params=params_i)
    # 伴随模拟
    E_fwd_i = intensity(hilbert(sim_data_i["test2"].Ey.sel(x=rect_center_x, method='nearest').values))
    adjoint_sim_i = make_adjoint_sim(sim_i, sim_data_i)
    print("Launching adjoint simulation...")
    adjoint_sim_data_i = run_sim(adjoint_sim_i, task_name="sim_adjoint", verbose=verbose, path='data/lens_adjoint.hdf5', params=params_i)
    # 计算目标值
    val_i = obj(sim_data_i, params_i)
    # 计算梯度(时间域一维)并映射到空间(nx, ny)
    grad_i = compute_gradient(sim_data_i, adjoint_sim_data_i)  # shape ~ (Nt,)
    grad_1d = jnp.asarray(grad_i).reshape(-1)
    # 插值到 nx（x 方向），再在 y 方向复制，得到与参数同形状
    x_old = np.linspace(0.0, 1.0, grad_1d.shape[0])
    x_new = np.linspace(0.0, 1.0, params_i.shape[0])  # nx
    grad_interp = jnp.asarray(
        interp1d(x_old, np.asarray(grad_1d), kind='linear', bounds_error=False, fill_value='extrapolate')(x_new)
    )
    grad_spatial = jnp.tile(grad_interp.reshape(-1, 1), (1, params_i.shape[1])).astype(jnp.float32)
    # 先应用符号，再应用缩放；若过小则自动增益
    grad_spatial = grad_sign * grad_spatial
    grad_spatial = grad_spatial * grad_scale
    grad_norm_i = jnp.linalg.norm(grad_spatial)
    # Sanitize grad_spatial: replace NaN/Inf with finite safe values to avoid NaN updates
    try:
        grad_spatial = jnp.nan_to_num(grad_spatial, nan=0.0, posinf=1e6, neginf=-1e6)
    except Exception:
        # numpy fallback
        grad_spatial = jnp.array(np.nan_to_num(np.asarray(grad_spatial), nan=0.0, posinf=1e6, neginf=-1e6))
    # Recompute norm after sanitization
    try:
        grad_norm_i = jnp.linalg.norm(grad_spatial)
    except Exception:
        grad_norm_i = float('nan')
    # If grad_norm is not finite, zero out gradient and log diagnosis to avoid NaN updates
    try:
        if not np.isfinite(float(grad_norm_i)):
            print(f"Warning: grad_norm is not finite ({grad_norm_i}); zeroing gradient and running diagnosis.")
            diagnose_issue(grad_spatial, val_i if 'val_i' in locals() else float('nan'), params_i, i)
            grad_spatial = jnp.zeros_like(grad_spatial)
            grad_norm_i = 0.0
    except Exception:
        # If diagnosis fails, guard by zeroing gradient
        grad_spatial = jnp.zeros_like(grad_spatial)
        grad_norm_i = 0.0
    # Diagnostic: print gradient statistics (min/max/mean) to help debug zero-gradient cases
    try:
        gmin = float(jnp.min(grad_spatial))
        gmax = float(jnp.max(grad_spatial))
        gmean = float(jnp.mean(grad_spatial))
        print(f"grad_spatial stats: min={gmin:.3e}, max={gmax:.3e}, mean={gmean:.3e}")
    except Exception:
        print("Could not compute grad_spatial min/max/mean (non-array or failed conversion)")
    if float(grad_norm_i) < grad_norm_min:
        grad_scale *= 2.0
        grad_spatial = grad_spatial * 2.0
        # enforce cap
        if grad_scale > max_grad_scale:
            grad_scale = max_grad_scale
            grad_spatial = grad_spatial * (max_grad_scale / grad_scale)
        print(f"Gradient too small; scaled by 2x (capped at {max_grad_scale}). grad_scale={grad_scale:.2f}")
    # 更新参数并裁剪到 [0,1]
    # 记录更新前的参数，用于检查更新幅度
    params_before = params_i.copy()
    # 可选：使用符号/二值化更新模式（激进，适用于需要推动参数明确朝 0/1 方向移动）
    sign_updates = os.getenv('SIGN_UPDATES', '0') == '1'
    # initialize raw update stats so CSV logging has defined values in all branches
    u_min = float('nan')
    u_max = float('nan')
    if sign_updates:
        # step 大小以及只作用于 top-fraction 的像素
        sign_step = float(os.getenv('SIGN_STEP', '0.05'))
        top_frac = float(os.getenv('SIGN_TOPFRAC', '0.2'))
        print(f"SIGN_UPDATES active: step={sign_step}, top_frac={top_frac}")
        # 取绝对梯度并找到阈值
        try:
            grad_abs = np.abs(np.asarray(grad_spatial))
            thresh = float(np.quantile(grad_abs, 1.0 - top_frac))
        except Exception:
            grad_abs = np.abs(jnp.asarray(grad_spatial))
            thresh = float(jnp.max(grad_abs) * top_frac)
        mask = jnp.asarray(np.asarray(grad_abs) >= thresh).astype(jnp.float32)
        # 根据梯度符号推向相反方向以降低目标（params_new = params - sign(grad)*step）
        sign_term = jnp.sign(grad_spatial)
        updates_sign = - sign_term * sign_step * mask
        params_candidate = params_i + updates_sign
        # sanitize
        try:
            params_candidate = jnp.nan_to_num(params_candidate, nan=0.0, posinf=1.0, neginf=0.0)
        except Exception:
            params_candidate = jnp.array(np.nan_to_num(np.asarray(params_candidate), nan=0.0, posinf=1.0, neginf=0.0))
        num_lt0 = int(jnp.sum(params_candidate < 0.0))
        num_gt1 = int(jnp.sum(params_candidate > 1.0))
        num_clip_viols = num_lt0 + num_gt1
        params_i = jnp.clip(params_candidate, 0.0, 1.0)
        # ensure params_i contains no NaN/Inf
        try:
            params_i = jnp.nan_to_num(params_i, nan=0.0, posinf=1.0, neginf=0.0)
        except Exception:
            params_i = jnp.array(np.nan_to_num(np.asarray(params_i), nan=0.0, posinf=1.0, neginf=0.0))
        # 重新初始化 optimizer state 以避免动量等历史造成偏差
        opt_state = optimizer.init(params_i)
        print(f"Applied sign-based updates; clipped violations={num_clip_viols}")
    else:
        updates, opt_state = optimizer.update(grad_spatial, opt_state, params_i)
        # Sanitize updates: replace NaN/Inf with zeros or clipped finite vals
        try:
            updates = jnp.nan_to_num(updates, nan=0.0, posinf=1e6, neginf=-1e6)
        except Exception:
            updates = jnp.array(np.nan_to_num(np.asarray(updates), nan=0.0, posinf=1e6, neginf=-1e6))
        # 调试：打印 updates 的范围，确认更新方向（updates 应当约等于 -lr * grad）
        # record raw updates stats for diagnostics (before clipping)
        try:
            u_min = float(jnp.min(updates))
            u_max = float(jnp.max(updates))
            # If either bound is NaN or Inf, sanitize to nan for logging
            if not np.isfinite(u_min):
                u_min = float('nan')
            if not np.isfinite(u_max):
                u_max = float('nan')
            print(f"optax updates (raw): min={u_min:.3e}, max={u_max:.3e}")
        except Exception:
            u_min = float('nan')
            u_max = float('nan')
            print("Could not compute update stats (updates may be complex or non-array)")
        print(f'before optax:{params_i}')
        # 限制单步最大更新幅度，避免一次越界导致全部被裁剪
        # Allow conservative overrides for the first CONSERVE_STEPS iterations
        if i < CONSERVE_STEPS:
            max_step = CONSERVE_MAX_STEP
            curr_lr = CONSERVE_LR
            # re-create optimizer with conservative lr if needed
            optimizer = optax.adam(learning_rate=curr_lr)
            # ensure grad_scale conservative
            grad_scale = CONSERVE_GRAD_SCALE
        else:
            max_step = float(os.getenv('MAX_STEP', '0.1'))
        try:
            updates_clipped = jnp.clip(updates, -max_step, max_step)
        except Exception:
            updates_clipped = updates
        # Final safety: ensure updates_clipped are finite
        try:
            updates_clipped = jnp.nan_to_num(updates_clipped, nan=0.0, posinf=1e6, neginf=-1e6)
        except Exception:
            updates_clipped = jnp.array(np.nan_to_num(np.asarray(updates_clipped), nan=0.0, posinf=1e6, neginf=-1e6))
        # 先应用限制后的更新，然后裁剪到 [0,1]
        params_candidate = params_i + updates_clipped
        # Sanitize params_candidate to avoid propagating NaN/Inf into params
        try:
            params_candidate = jnp.nan_to_num(params_candidate, nan=0.0, posinf=1.0, neginf=0.0)
        except Exception:
            params_candidate = jnp.array(np.nan_to_num(np.asarray(params_candidate), nan=0.0, posinf=1.0, neginf=0.0))
        num_lt0 = int(jnp.sum(params_candidate < 0.0))
        num_gt1 = int(jnp.sum(params_candidate > 1.0))
        num_clip_viols = num_lt0 + num_gt1
        params_i = jnp.clip(params_candidate, 0.0, 1.0)
        # ensure params_i contains no NaN/Inf
        try:
            params_i = jnp.nan_to_num(params_i, nan=0.0, posinf=1.0, neginf=0.0)
        except Exception:
            params_i = jnp.array(np.nan_to_num(np.asarray(params_i), nan=0.0, posinf=1.0, neginf=0.0))
    # 计算参数更新统计信息
    delta = params_i - params_before
    diff_norm = float(jnp.linalg.norm(delta))
    mean_abs_delta = float(jnp.mean(jnp.abs(delta)))
    max_abs_delta = float(jnp.max(jnp.abs(delta)))
    changed_frac = float(jnp.mean((jnp.abs(delta) > 1e-6)))
    print(f'before clip params_i: min={float(jnp.min(params_candidate)):.3e}, max={float(jnp.max(params_candidate)):.3e}, viol={num_clip_viols}')
    print(f'after  clip params_i: min={float(jnp.min(params_i)):.3e}, max={float(jnp.max(params_i)):.3e}')
    # 若更新幅度非常小（参数几乎不变），注入少量随机扰动以跳出平坦区
    if changed_frac < 1e-3 and i > 0:
        jitter_scale = float(os.getenv('JITTER_SCALE', '0.02'))
        print(f"changed_frac {changed_frac:.3e} < 1e-3: applying jitter with scale={jitter_scale}")
        jitter = jnp.asarray(np.random.normal(scale=jitter_scale, size=params_i.shape)).astype(params_i.dtype)
        params_i = jnp.clip(params_i + jitter, 0.0, 1.0)

    # 将更新幅度打印出来，便于确认每一步是否真正更新
    print(f"\tparam update: ||Δ||={diff_norm:.3e}, mean|Δ|={mean_abs_delta:.3e}, max|Δ|={max_abs_delta:.3e}, changed_frac(>|1e-6|)={changed_frac:.2%}")

    # 写入 CSV 日志
    try:
        os.makedirs("misc", exist_ok=True)
        log_path = os.path.join("misc", "opt_progress.csv")
        # create CSV header and include raw updates min/max for diagnostics
        if (i == 0) and (not os.path.exists(log_path)):
            with open(log_path, 'w', encoding='utf-8') as f:
                f.write("iter,val,grad_norm,lr,grad_scale,grad_sign,updates_min,updates_max,delta_norm,mean_abs_delta,max_abs_delta,changed_frac,preclip_violations\n")
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(f"{i+1},{float(val_i):.6e},{float(grad_norm_i):.6e},{curr_lr:.3e},{grad_scale:.3e},{grad_sign:.0f},{u_min if u_min is not None else float('nan'):.6e},{u_max if u_max is not None else float('nan'):.6e},{diff_norm:.6e},{mean_abs_delta:.6e},{max_abs_delta:.6e},{changed_frac:.6f},{num_clip_viols}\n")
    except Exception as e:
        print(f"CSV logging failed: {e}")
   


    # 打印状态（含参数统计）
    print(f'step={i}')
    print(f'\tval = {val_i:.3e}')
    print(f'\tnorm(grad) = {grad_norm_i:.3e}')
    print(f"\tparams mean={jnp.mean(params_i):.3e}, std={jnp.std(params_i):.3e}, lr={curr_lr:.2e}, grad_scale={grad_scale:.2e}, grad_sign={grad_sign:+.0f}")

    # 存储历史
    field_vals.append(sim_data_i)
    param_vals.append(params_i.copy())
    grad_norm_vals.append(grad_norm_i)
    obj_fn_vals.append(val_i)
    history_dict["values"].append(val_i)
    history_dict["params"].append(params_i)
    history_dict["gradients"].append(grad_norm_i)
    history_dict["opt_states"].append(opt_state)
    history_dict["field_vals"].append(E_fwd_i)
    # 记录参数更新统计
    history_dict.setdefault("param_delta_norms", []).append(diff_norm)
    history_dict.setdefault("param_changed_frac", []).append(changed_frac)
    # 检查参数变化与目标改进
    if params_prev is not None:
        param_diff = float(jnp.linalg.norm(params_i - params_prev))
        print(f"Parameter change: {param_diff:.2e}")
        if prev_val is not None:
            rel_improve = (prev_val - float(val_i)) / (abs(prev_val) + 1e-12)
            improved = rel_improve > rel_improve_min
            no_improve_count = 0 if improved else no_improve_count + 1
            print(f"Relative improvement: {rel_improve:.2e} (>{rel_improve_min:.1e}? {improved}) | no_improve_count={no_improve_count}")

            # Watchdog: 自动调参尝试（优先尝试翻转梯度一次）
            if (param_diff < param_change_min and float(grad_norm_i) < grad_norm_min) or no_improve_count >= patience:
                print("Watchdog triggered: attempting auto-tune.")
                diagnose_issue(grad_spatial, val_i, params_i, i)
                auto_tune_count += 1
                flipped = False
                if enable_grad_flip and (not improved) and grad_flip_count < max_grad_flip:
                    grad_sign *= -1.0
                    grad_flip_count += 1
                    flipped = True
                    print(f"Auto-tune #{auto_tune_count}: flipped gradient sign once (grad_sign={grad_sign:+.0f}).")
                elif param_diff < param_change_min and float(grad_norm_i) < grad_norm_min:
                    # 放大梯度并略增学习率（受上限约束）
                    grad_scale *= 2.0
                    if grad_scale > max_grad_scale:
                        grad_scale = max_grad_scale
                    curr_lr = min(curr_lr * 2.0, max_lr)
                    print(f"Auto-tune #{auto_tune_count}: lr -> {curr_lr:.2e}, grad_scale -> {grad_scale:.2f} (boost small grad)")
                else:
                    # 下降学习率避免震荡
                    curr_lr = max(curr_lr * lr_scale_down, min_lr)
                    print(f"Auto-tune #{auto_tune_count}: lr -> {curr_lr:.2e} (reduce due to no improvement)")
                optimizer = optax.adam(learning_rate=curr_lr)
                opt_state = optimizer.init(params_i)
                no_improve_count = 0
                if auto_tune_count > max_auto_tune and not flipped:
                    print("Watchdog: max auto-tune attempts reached. Stopping optimization.")
                    break

    params_prev = params_i.copy()
    prev_val = float(val_i)
    if prev_val < best_val:
        best_val = prev_val
    # history_dict["data"].append(sim_data_i) # uncomment to store data, can create large files
    save_history(history_dict)

#画出最后的优化目标函数值、梯度、结构、电场
obj_vals = np.array(history_dict["values"])
final_par = history_dict["params"][-1]
grads = history_dict["gradients"]
fig, ax = plt.subplots(2, 2, figsize=(10, 10))
ax[0,0].plot(obj_vals, "ro")
ax[0,0].set_xlabel("iterations")
ax[0,0].set_ylabel("objective function")
ax[0,0].set_title(f"Final Objective Function Value: {obj_vals[-1]:.2f}")

ax[0, 1].plot(grads, "b.-", linewidth=1.2)
ax[0, 1].set_xlabel("Iterations")
ax[0, 1].set_ylabel("‖Gradient‖")
ax[0, 1].set_title(f"Final Gradient Norm: {grads[-1]:.3e}")

sim_final = foward_sim(final_par, beta=float(beta_max))
sim_final.plot_eps(z=0, source_alpha=0, monitor_alpha=0, ax=ax[1,0])

sim_data_final_i = run_sim(sim_final, task_name="sim_final", verbose=False, path='data/sim_foward.hdf5', params=final_par)
final_field_data=sim_data_final_i["test2"].Ey.sel(x=rect_center_x, method='nearest')
t = 1e12 * final_field_data.t.values
ax[1,1].plot(t, intensity(final_field_data.values))
ax[1,1].set_title("Electric Field ")
ax[1,1].set_xlabel('Time (fs)')
ax[1,1].set_ylabel('Intensity')
os.makedirs("misc", exist_ok=True)
plt.savefig("misc/optimization_summary.png", dpi=200)
plt.close()

sim_final.to_gds_file(
    fname="./misc/inverse_designed_result.gds",
    z=0,
    permittivity_threshold=(eps_max + eps_min) / 2,
    frequency=freq,
)



import h5py
try:
    with h5py.File('data/sim_foward.hdf5', 'r') as f:
        print(f'list(f.keys):{list(f.keys())}')  # 输出文件的主键（数据组）
        print(f'f.keys:{f.keys()}')
except FileNotFoundError:
    print("HDF5 file 'data/sim_foward.hdf5' not found; skipping inspection.")






