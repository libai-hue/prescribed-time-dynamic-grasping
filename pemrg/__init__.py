# -*- coding: utf-8 -*-
"""PEMRG 连续八字放置实验：控制算法、任务模型与实验流程。

模块划分（对应原单文件章节）：
  config       可调参数与固定时钟常量（第 1 节）
  controllers  四种控制器的关节空间适配，与对象无关（第 2 节）
  task         正逆运动学、轨迹、PEMRG–DCQ 反馈律与收发优化（第 3 节）
  experiment   闭环仿真 place()、单次试验 trial() 与配对统计 run()（第 6–7 节）
  plots        四法对比曲线与三维轨迹（第 7 节绘图）

MuJoCo 环境位于顶层包 mujoco_env/：panda_env.py（模型/场景/渲染/接触）、
disturbances.py（随机输入、振动、外力矩、传感器噪声）、panda_scene.xml 与 assets/。
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
__version__ = "0.2.0"
