# PEMRG 连续控制仿真

**Version 0.2.0**

测试环境为 Python 3.12.14。macOS 上请在项目目录运行。已有 .venv 时直接执行下方启动命令。

```sh
./.venv/bin/python PEMRG_MuJoCo.py --case both
```

默认对比实验保持经快速端到端验证的关节参考适配。论文任务空间 PEMRG、两帧相对误差重构和
`Gamma` 伪逆力矩映射已实现为显式试验模式。将 `pemrg/config.py` 中的 `TASK_SPACE_MODE`
设为 `True` 后运行单组验证，再决定是否把该模式纳入论文统计。当前放大后的八字轨迹会在部分初始条件下离开局部正则工作域，程序对此保留数值发散检查，不会静默替换成另一种控制律。

在 PyCharm 中选择本项目的 `.venv/bin/python` 作为解释器。终端可先执行 `source .venv/bin/activate` 以使用 `python` 简写。

首次解压或移动项目后，如果缺少 .venv，请先创建独立环境并安装依赖。已安装 uv 时使用以下命令。

```sh
uv venv --python 3.12 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

若已安装 Python 3.12，也可用 `python3.12 -m venv .venv` 和 `./.venv/bin/python -m pip install -r requirements.txt` 完成安装。

默认运行无扰和有扰两组，每组四种方法共用同一种子及初始偏移。结果保存在新的 MuJoCo_日期_时间 目录。Results_Coefficients 是已导出的快速配对示例，种子 29151，偏移 −4 mm。

- 运行 `./.venv/bin/python PEMRG_MuJoCo.py --case both --view none` 导出两组图表。打开结果目录的 index.html 可筛选图表、勾选并导出清单。选图页直接加载 PNG，不生成 JPG 缩略图。每组 25 张 PNG 与配套 PDF，双工况另有 1 张截止时间对照图。移动选图页时请保留各子目录。
- 每个对比指标在同一坐标轴绘制 DCQ、EP22、Z25、Y22，四条曲线使用等宽实线，仅用颜色区分。七个关节各一张图，每张分别比较角度、速度和实际力矩。跨工况对照图的连线连接同一方法的两个 6 s 测量值。
- 用 `--figures core` 仅生成原有六图。多次试验时，四张核心性能图及跨工况对照按偏移取均值后再按种子取中位数。增益图核对每次试验，其余时程和轨迹取首组配对。限幅图按指令时钟比较 tau_raw 和 cmd，实际力矩图使用 tau_applied。
- 名义系数图显示 DCQ 固定记忆与修正量时的直接反馈系数、EP22 实际调用的反馈系数、Z25 显式线性项和 Y22 预测位置级联系数与内环速度系数。它们不能直接解释为完整闭环灵敏度。Y22 外环每 20 ms 更新，曲线按 2 ms 内环时钟记录系数。
- 各工况 parameters.json 保存配置和默认值。raw 文件含 gain_time、kp_nominal、kd_nominal。每组目录内的 nominal_coefficients.npz 或 disturbed_coefficients.npz 按 methods 顺序汇总，时间单位为秒。每组独立读取本工况原始记录，核对本组各次试验的系数。旧数据缺少快照时不会套用新参数。
- 默认 EP22 在 0 ≤ t < 5.98 s 使用未冻结增益，最后一次采样为 5.978 s。箭头表示左极限发散。自 5.98 s 起切换到以 post_ratio=0.8 计算的有限反馈，竖线标记切换。原始记录包含两个阶段，汇总文件中 freeze=NaN 表示未提前冻结。执行器仍按关节力矩上限裁剪。Results_Coefficients 为旧版示例，复现时将 config.py 的 EP22 参数 freeze 设为 0.8。
- 最早在 6 s 开爪，检测到物体脱离后，四种方法统一切换为空载归位控制。七个关节用 1.2 s 五次插值回到各自初始姿态，夹爪保持张开，平台继续运动。若释放延迟，归位相应推迟，仿真仍在 8 s 结束。
- 导出视频或动图时，结果根目录只保存一张 initial_state.png（1600 × 1200），取首组试验 0 s 时的机械臂和平台。--view none 保持无渲染模式。
- 每种方法分别保存 MP4，显示 0–8 s 实际运动，20 帧/秒，含首尾帧。视频和三维轨迹均使用首组配对记录。
- 添加 --view live 可保存视频后依次回放。--view none 仅输出数据和图表。--view gif 改存动图。视频渲染需要可用的 OpenGL 环境。
- --case nominal 或 --case disturbed 仅选一组。--method DCQ 仅选择演示视频，曲线仍包含四法。
- --batch 执行完整配对统计，曲线先对偏移取均值，再跨种子取中位数。--batch --quick 仅运行一组配对。
- pemrg/videos.py 负责从 raw 中已记录的关节、车轮及物体姿态回放。

## 目录结构

原单文件已拆分为「控制/实验」与「MuJoCo 环境」两部分。

- `PEMRG_MuJoCo.py`：命令行入口（参数解析与流程调度）
- `pemrg/`：控制与实验（`controllers.py` 不依赖 MuJoCo；`task.py` 的 `fk()`/`dynamics()` 只借 MuJoCo 算名义运动学与逆动力学）
  - `config.py`：可调参数区（CASE、METHOD、SEED、PARAM 等）与固定时钟常量
  - `controllers.py`：四种控制器的关节空间适配（EP22 / Z25 / Y22 / Controller，与对象无关）
  - `task.py`：正逆运动学、轨迹、PEMRG–DCQ 反馈律、终端权重与发送/接收优化
  - `experiment.py`：闭环 `place()`、单次试验 `trial()`、配对统计 `run()`
  - `plots.py`：四法对比曲线、三维轨迹与增益时程
- `mujoco_env/`：MuJoCo 环境
  - `panda_env.py`：模型加载、场景扰动、初始状态、物理步、三轮运动学、接触力、实时窗口与渲染
  - `disturbances.py`：视觉残差数据、随机输入 `generate8()`、托盘振动、关节外力矩、干摩擦、编码器噪声
  - `panda_scene.xml`：场景与机器人 XML（原内嵌字符串）
  - `assets/`、`robot_soccer_kit/LICENSE`、`LICENSE_PANDA.txt`：网格与许可（原内嵌 base64 ZIP）
- `Results_Coefficients/`：图表、视频、统计与原始记录

环境可单独导入使用：

```python
from mujoco_env.panda_env import base_model, scene, reset_data, step, contacts, wheel_drive
```
