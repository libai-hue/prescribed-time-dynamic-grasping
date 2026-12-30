#!/usr/bin/env python3
"""
连续八字放置实验 | MuJoCo 物理步进 + 四法独立图表与视频
安装依赖  python -m pip install -r requirements.txt
macOS 交互演示  python PEMRG_MuJoCo.py --case both --view live --method DCQ
四法演示与保存  python PEMRG_MuJoCo.py --case both
无窗口导出动图  python PEMRG_MuJoCo.py --view gif --case both
四法快速对比  python PEMRG_MuJoCo.py --batch --quick
完整配对统计  python PEMRG_MuJoCo.py --batch --workers 5
单独开关  --case nominal 无扰，--case disturbed 有扰，--case both 两组
默认输出新目录；所有图的时间单位为秒.快速对比只用一个种子和一个偏移.
七轴 Panda 配 Panda Hand 双指，物体由指垫摩擦抓持.
MuJoCo 3.16.0 测试.模型 XML 基于 google-deepmind/mujoco_menagerie/franka_emika_panda/panda.xml.
Apache-2.0，修改了力矩驱动、夹持增益、接触参数与场景.许可全文见 mujoco_env/LICENSE_PANDA.txt.
保留关节空间适配控制器，不宣称与论文全阶模型或实机等价.

代码结构
  pemrg/config.py        可调参数区(CASE/METHOD/SEED/PARAM 等)与固定时钟常量
  pemrg/controllers.py   四种控制器的关节空间适配(与对象无关)
  pemrg/task.py          运动学、轨迹、PEMRG–DCQ 反馈律、发送/接收优化
  pemrg/experiment.py    闭环 place()、单次试验 trial()、配对统计 run()
  pemrg/plots.py         四法对比曲线、三维轨迹与增益时程
  mujoco_env/panda_env.py        MuJoCo 环境：模型加载、场景扰动、物理步、渲染、接触
  mujoco_env/disturbances.py     随机输入、振动、外力矩、干摩擦、传感器噪声
  mujoco_env/panda_scene.xml     场景与机器人 XML
  mujoco_env/assets/             网格文件与许可
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import mujoco as mj

from pemrg.config import (
    CASE,
    DROP,
    INERTIA_ERR,
    MASS_ERR,
    METHOD,
    POS_TOL,
    VEL_TOL,
)
from pemrg.controllers import METHODS
from pemrg.experiment import run
from pemrg.plots import gains, render, trajectory
from pemrg.videos import export, initial_snapshot, play

ROOT = Path(__file__).resolve().parent


# ── 8. 命令行入口.四法配对出图，再回放同一批数据. ──
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case',choices=['both','nominal','disturbed'],default=CASE)
    ap.add_argument('--method',choices=['all',*METHODS],default=METHOD,help='选择演示方法，图表始终包含四法')
    ap.add_argument('--view',choices=['live','mp4','gif','none'],default='mp4',help='默认保存 MP4，live 先保存再显示')
    ap.add_argument('--batch',action='store_true',help='运行多种子、多偏移配对统计')
    ap.add_argument('--figures', choices=['all','core'], default='all', help='全部图表及选图页，或每组原有六图')
    ap.add_argument('--quick',action='store_true',help='批处理只运行首个工况')
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--out',type=Path,default=ROOT/datetime.now().strftime('MuJoCo_%Y%m%d_%H%M%S'))
    args=ap.parse_args()
    if not (0<=DROP<=1 and 0<=MASS_ERR<1 and 0<=INERTIA_ERR<1 and POS_TOL>0 and VEL_TOL>0):
        ap.error('检查丢帧率、质量/惯量偏差和开爪阈值范围')
    methods=METHODS if args.method=='all' else [args.method]
    args.out.mkdir(parents=True,exist_ok=False)
    print('MuJoCo',mj.__version__,args.out,flush=True)
    tags=['nominal','disturbed'] if args.case=='both' else [args.case]
    # 默认每种工况一组配对，--batch 才执行全样本统计.先保存所有图表和数据.
    with ProcessPoolExecutor(args.workers) as pool:
        for tag in tags:
            folder=args.out/tag
            run(pool,folder,tag,args.quick or not args.batch)
            render(folder)
            trajectory(folder)
            gains(folder)
    if args.figures == 'all':
        from pemrg.gallery import gallery
        gallery(args.out, tags)
    if args.view!='none':
        initial_snapshot(args.out/tags[0], args.out/'initial_state.png')
        for tag in tags:
            export(args.out/tag,methods,'gif' if args.view=='gif' else 'mp4')
    if args.view=='live':
        for tag in tags:
            play(args.out/tag,methods)


if __name__ == "__main__":
    main()
