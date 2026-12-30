# -*- coding: utf-8 -*-
"""MuJoCo 环境：Panda + Panda Hand + 托盘小车。

panda_env.py      模型加载（panda_scene.xml + assets/）、场景扰动、初始状态、物理步、
                  三轮运动学、接触力、实时窗口与离屏渲染
disturbances.py   视觉残差数据、随机输入 generate8、托盘振动、关节外力矩、干摩擦、速度噪声
panda_scene.xml   场景与机器人 XML（原内嵌字符串）
assets/           网格文件与许可（原内嵌 base64 ZIP 解出）
"""
