"""从绘图所用的首组配对记录回放，不重复求解控制器。"""
import csv
from contextlib import ExitStack
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont
from mujoco_env.panda_env import base_model, camera, draw_trace
from .controllers import METHODS


def export(folder, methods=METHODS, fmt="mp4"):
    with (folder/'trials.csv').open() as f:
        rows=list(csv.DictReader(f))
    seed,x=rows[0]['seed'],rows[0]['dx_mm']
    tag=folder.name
    model=base_model()
    data=mj.MjData(model)
    opt=mj.MjvOption()
    opt.geomgroup[3]=0
    cam=camera()
    font=ImageFont.load_default(size=17)
    with mj.Renderer(model,height=480,width=640) as renderer:
        for method in methods:
            dest=folder/f'{tag}_{method}.{fmt}'
            print('导出',dest,flush=True)
            with np.load(folder/'raw'/f'{seed}_{x}_{method}.npz') as rec, ExitStack() as stack:
                # 顺序与 panda_scene.xml 一致。重放物体真实姿态和轮角，保留释放后的运动。
                obj=rec['obj']
                qpos=np.vstack([rec['q'],rec['fingers'],obj,rec['quat'],rec['rail'][:2],rec['wheels']])
                t=rec['t']
                pos=np.linalg.norm(obj-rec['rail'],axis=0)*1000
                vel=np.linalg.norm(rec['velocity']-rec['railVelocity'],axis=0)*1000
                assert qpos.shape==(model.nq,8001) and np.isclose(t[-1],8)
                if fmt=='mp4':
                    import imageio_ffmpeg as ff
                    writer=ff.write_frames(str(dest),(640,480),fps=20,codec='libx264',
                        quality=8,output_params=['-movflags','+faststart'])
                    writer.send(None)
                    stack.callback(writer.close)
                else:
                    frames=[]
                title=('PEMRG-DCQ' if method=='DCQ' else method)+'   |   '+tag.capitalize()
                for k in range(0,len(t),50):
                    data.qpos[:]=qpos[:,k]
                    data.time=t[k]
                    mj.mj_forward(model,data)
                    renderer.update_scene(data,camera=cam,scene_option=opt)
                    draw_trace(renderer.scene,np.ascontiguousarray(obj[:,np.r_[0:k:20,k]].T))
                    im=Image.fromarray(renderer.render())
                    pen=ImageDraw.Draw(im)
                    pen.rectangle((0,0,639,29),fill='#102638')
                    pen.text((12,4),title,font=font,fill='white')
                    pen.text((540,4),f'{t[k]:.2f} s',font=font,fill='#ffd365')
                    pen.rectangle((0,452,639,479),fill='#102638')
                    pen.text((12,455),f'Position error   {pos[k]:.3f} mm',font=font,fill='white')
                    pen.text((315,455),f'Relative speed   {vel[k]:.3f} mm/s',font=font,fill='white')
                    if fmt=='mp4':
                        writer.send(im.tobytes())
                    else:
                        frames.append(im)
                if fmt=='gif':
                    frames[0].save(dest,save_all=True,append_images=frames[1:],duration=50,loop=0)


def play(folder, methods):
    """按方法依次打开实时窗口。关闭窗口后继续下一种方法，MP4 已保存在磁盘。"""
    import time
    from mujoco_env.panda_env import Live
    with (folder/'trials.csv').open() as f:
        row=next(csv.DictReader(f))
    model=base_model()
    data=mj.MjData(model)
    for method in methods:
        with np.load(folder/'raw'/f"{row['seed']}_{row['dx_mm']}_{method}.npz") as rec:
            obj=rec['obj']
            qpos=np.vstack([rec['q'],rec['fingers'],obj,rec['quat'],rec['rail'][:2],rec['wheels']])
            try:
                window=Live(model,f'Panda | {method} | {folder.name}')
            except RuntimeError as exc:
                print(exc,'请查看输出目录中已保存的视频')
                return
            try:
                start=time.perf_counter()
                for k,s in enumerate(rec['t'][::20]):
                    if window.g.window_should_close(window.window):break
                    data.qpos[:]=qpos[:,20*k]
                    data.time=s
                    mj.mj_forward(model,data)
                    time.sleep(max(0,start+s-time.perf_counter()))
                    window.draw(model,data,np.ascontiguousarray(obj[:,:20*k+1:20].T))
            finally:
                window.close()


def initial_snapshot(folder, dest):
    """每次实验仅导出一张首组初始状态图，不叠加轨迹和字幕。"""
    import copy
    with (folder/'trials.csv').open() as f:
        first = next(csv.DictReader(f))
    record = "{seed}_{dx_mm}_{method}.npz".format(**first)
    model = copy.copy(base_model())
    width, height = 1600, 1200
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    data = mj.MjData(model)
    with np.load(folder/'raw'/record) as rec:
        data.qpos[:] = np.concatenate([rec['q'][:,0], rec['fingers'][:,0],
            rec['obj'][:,0], rec['quat'][:,0], rec['rail'][:2,0], rec['wheels'][:,0]])
    mj.mj_forward(model, data)
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    cam = camera()
    cam.azimuth = 115
    cam.distance = 1.25
    cam.elevation = -17
    with mj.Renderer(model, height=height, width=width) as renderer:
        renderer.update_scene(data, camera=cam, scene_option=opt)
        Image.fromarray(renderer.render()).save(dest)
