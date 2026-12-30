# -*- coding: utf-8 -*-
"""Panda + Panda Hand + 托盘小车的 MuJoCo 环境（原单文件第 4 节）。

模型在 panda_scene.xml，网格与许可在 assets/ 与 robot_soccer_kit/（均从原内嵌 ZIP 解出，
由 mj.MjModel.from_xml_path 直接加载，不再需要 base64 解码）。

qpos 顺序（nq=21）：0:7 七个臂关节 | 7:9 双指滑移 | 9:12 物体自由关节平移 |
12:16 物体四元数 | 16:18 托盘 XY 滑轨 | 18:21 三轮转角。
qvel 顺序（nv=20）：0:7 臂 | 7:9 指 | 9:15 物体线/角速度 | 15:17 托盘 | 17:20 轮。
执行器（nu=8）：0:7 七轴力矩电机 | 7 夹持腱（0 闭合、255 全开）。

七轴改为力矩执行器；原生双指保留 split 联动腱和等位移约束；物体六自由度，无焊接、
无跟随绑定。XML 基于 google-deepmind/mujoco_menagerie/franka_emika_panda/panda.xml，
Apache-2.0，修改了力矩驱动、夹持增益、接触参数与场景；许可全文见 LICENSE_PANDA.txt 与 robot_soccer_kit/LICENSE。
"""
import copy
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
XML_PATH = HERE / "panda_scene.xml"
ASSET_DIR = HERE / "assets"
WHEEL_RADIUS = .0285  # 原车轮半径 m，只影响演示轮速，不改变托盘轨迹或控制器输入


@lru_cache(None)
def base_model():
    """名义模型（未加质量/惯量/摩擦扰动），全进程只加载一次。"""
    model = mj.MjModel.from_xml_path(str(XML_PATH))
    assert model.nu==8 and model.nq==21 and model.nv==20
    return model


def scene(mt, mass, mu, hand_k, hand_d):
    """复制名义模型并施加被控对象扰动：连杆惯量倍率 mt、物体质量 mass、
    托盘摩擦系数 mu、夹持腱刚度/阻尼 hand_k/hand_d。"""
    model=copy.copy(base_model())
    # 惯量误差仅加在被控对象，名义逆动力学始终使用未扰动的 Panda。
    for i in range(7):
        model.body('link'+str(i+1)).inertia[:]*=mt[i]
    part=model.body('part')
    part.inertia[:]*=mass/part.mass[0]
    part.mass[0]=mass
    model.pair_friction[0,:2]=mu
    model.actuator('actuator8').gainprm[0]=hand_k*.04/255
    model.actuator('actuator8').biasprm[1:3]=[-hand_k,-hand_d]
    data=mj.MjData(model)
    mj.mj_setConst(model,data)
    return model,data


def reset_data(model, data, q0, v0, obj0, vel0, rail0, rv0):
    """写入初始状态并刷新运动学。qpos 布局见模块说明。"""
    data.qpos[:7],data.qvel[:7]=q0,v0
    data.qpos[7:9]=.01595
    data.qpos[9:12],data.qvel[9:12]=obj0,vel0
    data.qpos[12:16]=[1,0,0,0]
    data.qpos[16:18],data.qvel[15:17]=rail0[:2],rv0[:2]
    mj.mj_forward(model,data)


def step(model, data, tau, grip, qfrc):
    """推进一个物理步：七轴力矩 tau、夹持腱指令 grip（0 闭合、255 全开）、关节外力矩 qfrc。
    重力、惯量、关节阻尼、接触摩擦由 MuJoCo 统一积分。"""
    data.ctrl[:7],data.ctrl[7]=tau,grip
    data.qfrc_applied[:7]=qfrc
    mj.mj_step(model,data)


def wheel_drive(model, data, rv):
    """三轮滚动角速度（rad/s）与对应自由度。

    Robot Soccer Kit 原车网格、轮轴及惯量来自旧项目 models/robot_soccer_kit。
    车体按规定轨迹运动，轮子仅作运动学联动；被动滚子和踢球机构固定，不求解轮地摩擦。
    轮轴固定在底盘上，底盘无偏航。将 XY 速度投影到各轮滚动方向，再换算为 rad/s。
    依赖 data.xaxis，须在 reset_data()/mj_forward 之后调用。
    """
    wheel_ids=[model.joint(f'wheel{i}_speed').id for i in range(1,4)]
    axes=data.xaxis[wheel_ids]
    tangents=np.cross(axes,[0.,0.,1.])
    wheel_rates=-(tangents[:,:2]@rv[:2])/(WHEEL_RADIUS*np.sum(tangents**2,axis=1)[:,None])
    return model.jnt_dofadr[wheel_ids],wheel_rates


def camera():
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:]=[.18,0,.36]
    cam.distance=1.43
    cam.azimuth=215
    cam.elevation=-20
    return cam

def draw_trace(scene,points):
    # 仅向当前渲染场景添加金黄色曲线，不生成碰撞体，不向控制器反馈轨迹。
    radius=.0032  # 单位 m，增大使轨迹更粗
    color=np.array([1.,.64,.025,1.],dtype=np.float32)
    kind=mj.mjtGeom.mjGEOM_CAPSULE
    for a,b in zip(points,points[1:]):
        if np.array_equal(a,b):continue
        geom=scene.geoms[scene.ngeom]
        mj.mjv_initGeom(geom,kind,np.zeros(3),a,np.eye(3).ravel(),color)
        mj.mjv_connector(geom,kind,radius,a,b)
        geom.emission=.6
        geom.category=mj.mjtCatBit.mjCAT_DECOR
        scene.ngeom+=1

class Live:
    """由主线程管理 GLFW，直接使用 MuJoCo 场景和 OpenGL 绘制。方向键旋转，滚轮缩放。"""
    def __init__(self,model,title):
        import glfw
        self.g=glfw
        if not glfw.init():raise RuntimeError('无法初始化 GLFW')
        if not glfw.get_monitors():
            glfw.terminate()
            raise RuntimeError('没有可连接的显示器')
        self.window=glfw.create_window(960,720,title,None,None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError('窗口创建失败')
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        self.cam=camera()
        self.options=mj.MjvOption()
        self.options.geomgroup[3]=0
        self.scene=mj.MjvScene(model,maxgeom=2000)
        self.context=mj.MjrContext(model,mj.mjtFontScale.mjFONTSCALE_150)
        def zoom(win,x,y):
            self.cam.distance=float(np.clip(self.cam.distance*.93**y,.25,4))
        glfw.set_scroll_callback(self.window,zoom)
    def draw(self,model,data,points):
        g,w=self.g,self.window
        if g.window_should_close(w):return
        g.poll_events()
        self.cam.azimuth+=2*(g.get_key(w,g.KEY_RIGHT)-g.get_key(w,g.KEY_LEFT))
        self.cam.elevation=float(np.clip(self.cam.elevation+g.get_key(w,g.KEY_UP)-g.get_key(w,g.KEY_DOWN),-89,0))
        mj.mjv_updateScene(model,data,self.options,None,self.cam,mj.mjtCatBit.mjCAT_ALL,self.scene)
        draw_trace(self.scene,points)
        rect=mj.MjrRect(0,0,*g.get_framebuffer_size(w))
        mj.mjr_render(rect,self.scene,self.context)
        # MuJoCo 3.16 的 mjr_overlay 签名是 (font, gridpos, viewport, overlay, overlay2, con)。
        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL,mj.mjtGridPos.mjGRID_TOPLEFT,
                       rect,f'Panda Hand   {data.time:.2f} s',f'Jaw gap   {1000*sum(data.qpos[7:9]):.1f} mm',self.context)
        g.swap_buffers(w)
    def close(self):
        self.context.free()
        self.g.destroy_window(self.window)
        self.g.terminate()


def show(model, data, k, obj, screen, dt):
    # 指爪外观直接由仿真手指关节驱动。显示不改物理状态。
    if screen is None:return
    mj.mj_forward(model,data)
    # 取物体自由关节的实际世界坐标，每 20 ms 采样并补上当前点，开爪后继续记录。
    stride=max(1,round(.020/dt))
    points=np.ascontiguousarray(obj[:,np.r_[0:k:stride,k]].T)
    if isinstance(screen,tuple):
        renderer,frames,cam=screen
        opt=mj.MjvOption()
        opt.geomgroup[3]=0
        renderer.update_scene(data,camera=cam,scene_option=opt)
        draw_trace(renderer.scene,points)
        from PIL import Image
        frames.append(Image.fromarray(renderer.render()).resize((560,420)))
    else:screen.draw(model,data,points)


def contacts(model,data):
    # 分开记录指尖抓持力、托盘支撑力和异常碰撞。求和取法向力，单位 N。
    grip=normal=0.
    hit=False
    f=np.zeros(6)
    for i in range(data.ncon):
        c=data.contact[i]
        if c.efc_address<0:continue
        a,b=(model.body(model.geom_bodyid[g]).name for g in c.geom)
        pair={a,b}
        mj.mj_contactForce(model,data,i,f)
        if pair=={'part','tray'}:normal+=f[0]
        elif 'part' in pair and pair.intersection(('left_finger','right_finger')):grip+=f[0]
        elif f[0]>.01:hit=True
    return grip,normal,hit
