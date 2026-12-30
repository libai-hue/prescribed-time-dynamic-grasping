# -*- coding: utf-8 -*-
"""论文图件：四法对比曲线、三维轨迹与增益时程（原单文件第 7 节绘图部分）。"""
import csv
import json

import numpy as np

from .controllers import METHODS

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullFormatter
# MATLAB 浅色配色，四法对比与七轴曲线共用同一色序。
MATLAB_COLORS = (
    "#0072BD", "#D95319", "#EDB120", "#7E2F8E",
    "#77AC30", "#4DBEEE", "#A2142F",
)
names = ["PEMRG–DCQ", "EP22", "Z25", "Y22"]
colors = MATLAB_COLORS[:4]
DISPLAY_END = 6.0

MATLAB_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "figure.titleweight": "bold",
    "axes.prop_cycle": plt.cycler(color=MATLAB_COLORS),
    "axes.facecolor": "white",
    "axes.edgecolor": "#262626",
    "axes.linewidth": 0.75,
    "axes.labelsize": 11,
    "axes.titleweight": "bold",
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": "#262626",
    "grid.alpha": 0.15,
    "grid.linewidth": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.color": "#262626",
    "ytick.color": "#262626",
    "legend.frameon": True,
    "legend.fancybox": False,
    "legend.shadow": False,
    "legend.edgecolor": "#262626",
    "legend.facecolor": "white",
    "legend.framealpha": 1,
    "legend.borderpad": 0.35,
    "legend.fontsize": 9,
}


def method_style(i, width=1.25):
    """四种方法仅用颜色区分。"""
    return dict(color=colors[i], ls="-", lw=width, marker="None")


def plot_methods(ax, t, values, labels=names):
    if np.shape(values) != (len(METHODS), len(t)):
        raise ValueError("每个指标必须包含同一时间轴上的四种方法")
    for i in reversed(range(len(METHODS))):
        ax.plot(t, values[i], label=labels[i], **method_style(i))


def draw(ax,t,a,small=False):
    plot_methods(ax,t,a)
    ax.tick_params(direction='in',labelsize=9 if small else 11)
    ax.set_xlim(t[0],t[-1])
    ax.yaxis.set_major_locator(MaxNLocator(4 if small else 6))
@plt.rc_context(MATLAB_STYLE)
def render(folder):
    tag=folder.name
    with np.load(folder/'curves.npz') as data:
        if tuple(data['methods']) != METHODS:
            raise ValueError('曲线方法顺序与图例不一致')
        t,y=data['t'],data['median']
    for j,(key,label) in enumerate(zip(['a_position','b_speed','c_torque','d_variation'],
       [r'Relative position error (mm)',r'Relative speed (mm/s)',r'Applied torque norm (N$\,\cdot\,$m)',r'Cumulative torque variation (N$\,\cdot\,$m)'])):
        fig,ax=plt.subplots(figsize=(5.8,3.8))
        fig.subplots_adjust(left=.15,right=.967,top=.865,bottom=.166)
        a=y[:,j]
        draw(ax,t,a)
        ax.set(xlabel='Time (s)',ylabel=label,xticks=np.arange(7))
        if j!=2:ax.set_ylim(bottom=0)
        h,l=ax.get_legend_handles_labels()
        fig.legend(h[::-1],l[::-1],ncol=4,loc='upper center',columnspacing=1.0,handlelength=2.25,handletextpad=.45,fontsize=9)
        if j<3:
            bounds=[[.57,.56,.395,.38],[.49,.52,.43,.41],[.31,.59,.38,.35]][j]
            ins=ax.inset_axes(bounds)
            draw(ins,t[-201:],a[:,-201:],True)
            ins.set_xticks([5.8,5.9,6])
            if j!=2:ins.set_ylim(bottom=0)
        for ext in ('png','pdf'):
            fig.savefig(folder/f'{tag}_{key}.{ext}',dpi=300, bbox_inches='tight', pad_inches=.1)
        plt.close(fig)

from matplotlib.lines import Line2D
@plt.rc_context(MATLAB_STYLE)
def trajectory(folder):
    rows = list(csv.DictReader((folder / 'trials.csv').open()))
    seed, dx = rows[0]['seed'], rows[0]['dx_mm']
    paths, errors = {}, {m: [] for m in METHODS}
    for row in rows:
        s, x, m = row['seed'], row['dx_mm'], row['method']
        with np.load(folder / 'raw' / f'{s}_{x}_{m}.npz') as data:
            # 原始记录覆盖 0--8 s，论文中的 MuJoCo 对比图显示 0--6 s。
            full_obj, full_rail = (data[k]*1000 for k in ('obj', 'rail'))
            obj, rail = full_obj[:, :6001], full_rail[:, :6001]
            assert data['t'][6000] == 6
        err = np.linalg.norm(full_obj[:, 6000] - full_rail[:, 6000])
        assert np.isclose(err, float(row['P6_mm']), atol=1e-10, rtol=0)
        errors[m].append(err)
        if (s, x) == (seed, dx):
            paths[m] = obj
            platform = rail
    assert all(len(e) == len(rows)//4 for e in errors.values())
    fig = plt.figure(figsize=(8.4, 5.3))
    ax = fig.add_axes([-.01, .095, .67, .84], projection='3d', proj_type='ortho')
    ax.view_init(elev=23, azim=-32)
    ax.set_box_aspect((90, 200, 250), zoom=.94)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 1))
        axis._axinfo['grid'].update(color='#D9D9D9', linewidth=.5)
    ax.plot(*platform, color='#333333', lw=1.35, ls='-')
    for i in reversed(range(4)):
        a = paths[METHODS[i]]
        ax.plot(*a, label=names[i], **method_style(i))
    # 根据当前平台和各控制器的实际轨迹计算 XY 显示范围。
    # 固定范围在放大平台移动半径后会裁切俯视图中的轨迹。
    xy = np.concatenate([platform[:2]] + [paths[m][:2] for m in METHODS], axis=1)
    xy_lo = xy.min(axis=1)
    xy_hi = xy.max(axis=1)
    xy_pad = np.maximum(5., .08 * (xy_hi - xy_lo))
    xlim = (xy_lo[0] - xy_pad[0], xy_hi[0] + xy_pad[0])
    ylim = (xy_lo[1] - xy_pad[1], xy_hi[1] + xy_pad[1])
    a = paths['DCQ']
    for k, label, dx, dz in [(0, '0 s', 0, 14), (3000, '3 s', 19, 17),
                             (6000, '6 s', -22, 2)]:
        ax.text(a[0,k]+dx, a[1,k], a[2,k]+dz, label, ha='center', fontsize=10)
    ax.set(xlim=xlim, zlim=(260,510),
           zticks=[300,350,400,450,500], xlabel='X (mm)', ylabel='Y (mm)', zlabel='Z (mm)')
    ax.set(ylim=ylim)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(labelsize=9, pad=0)
    ax.yaxis.labelpad=1
    ax.xaxis.labelpad=2
    ax.zaxis.labelpad=3
    handles = ax.get_legend_handles_labels()[0][::-1]
    handles.append(Line2D([],[],color='#333333',ls='-',label='Platform'))
    fig.legend(handles=handles,loc='upper center',ncol=5,fontsize=10,columnspacing=1.2)
    side = fig.add_axes([.66,.18,.30,.63])
    side.plot(*platform[:2],color='#333333',lw=1.7)
    for i in reversed(range(len(METHODS))):
        side.plot(*paths[METHODS[i]][:2], **method_style(i))
    for i in (1100, 2250, 3650, 4770):
        side.annotate('', xy=platform[:2,i+80], xytext=platform[:2,i],
                      arrowprops=dict(arrowstyle='-|>', color='#333333', mutation_scale=12))
    side.plot(*a[:2,0], ls='none',marker='o',ms=6,color='#697887',label='Object at 0 s')
    side.plot(*platform[:2,0], ls='none',marker='o',ms=6,color='#333333',label='Tray at 0 s')
    side.plot([a[0,0],platform[0,0]],[a[1,0],platform[1,0]],ls=':',color='#697887',lw=1.1)
    side.set(xlabel='X (mm)',ylabel='Y (mm)', xlim=xlim,ylim=ylim)
    side.xaxis.set_major_locator(MaxNLocator(5))
    side.yaxis.set_major_locator(MaxNLocator(5))
    side.legend(loc='lower center',bbox_to_anchor=(.5,-.31),ncol=2,fontsize=8.5,handlelength=1,columnspacing=1)
    side.set_aspect('equal')
    side.set_title('Paths · top view',fontsize=12,pad=10)
    side.tick_params(labelsize=9)
    side.set_axisbelow(True)
    fig.text(.315,.021, f'Seed {seed}   /   Initial offset (X, Y) = ({int(dx)-20}, +25) mm',ha='center',fontsize=10)
    for ext in ['pdf','png']:
        fig.savefig(folder/f'{folder.name}_e_trajectory.{ext}',dpi=320, bbox_inches='tight', pad_inches=.1)
    plt.close(fig)

def gain_schedules(folder):
    """逐条检查配对运行的名义系数。历史数据缺字段时禁止用当前配置补画。"""
    path=folder/'parameters.json'
    if not path.exists():
        raise FileNotFoundError(f'{folder} 缺少运行参数快照，无法核实历史系数')
    cfg=json.loads(path.read_text(encoding='utf-8'))
    if cfg['case']!=folder.name:
        raise ValueError(f'{folder} 目录与运行参数中的工况不一致')
    ep=cfg['controllers']['EP22']
    freeze=np.nan if ep['freeze'] is None else ep['freeze']*(cfg['horizon']+ep['h']*int(ep['freeze_with_h']))
    t=np.arange(round(cfg['config']['DEADLINE']/cfg['control_dt'])+1)*cfg['control_dt']
    coeff={}
    with (folder/'trials.csv').open() as f:
        for row in csv.DictReader(f):
            m=row['method']
            raw=folder/'raw'/f"{row['seed']}_{row['dx_mm']}_{m}.npz"
            with np.load(raw) as data:
                if not np.allclose(data['gain_time'],t,rtol=0,atol=1e-12):
                    raise ValueError(f'{raw} 控制时钟不一致')
                a=np.stack([data['kp_nominal'],data['kd_nominal']])
            if a.shape!=(2,len(t)) or not np.isfinite(a).all():
                raise ValueError(f'{raw} 系数无效')
            if not np.array_equal(coeff.setdefault(m,a),a):
                raise ValueError(f'{m} 各次运行系数不同，不能共用单条曲线')
    return t,np.stack([coeff[m] for m in METHODS],axis=1),freeze,cfg['horizon']


@plt.rc_context(MATLAB_STYLE)
def gains(folder):
    """每个工况独立读取本组原始记录，保存名义反馈系数和图表。"""
    tag=folder.name
    title={'nominal':'Without disturbances','disturbed':'With disturbances'}[tag]
    t,values,freeze,horizon=gain_schedules(folder)
    kp,kd=values
    np.savez_compressed(folder/f'{tag}_coefficients.npz',gain_time=t,kp_nominal=kp,
                        kd_nominal=kd,methods=METHODS,cases=[tag],freeze=freeze,horizon=horizon)
    labels=['PEMRG–DCQ','EP22','Z25 (linear)','Y22 (cascade)']
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.35))
    fig.subplots_adjust(left=.09, right=.985, top=.80, bottom=.235, wspace=.27)
    # 对数纵轴：按实际曲线范围留边，候选刻度按 1-2-5 序列过滤，PARAM 改动后仍可用。
    candidates = [[10.**k for k in range(0, 6)], [m*10.**k for k in range(0, 5) for m in (1, 2, 5)]]
    panels = [(kp, r'Nominal position coefficient $k_p$ (s$^{-2}$)', '(a)'), (kd, r'Nominal velocity coefficient $k_d$ (s$^{-1}$)', '(b)')]
    singular = np.isnan(freeze)
    before = t < horizon
    for ax, (curves, ylabel, panel), cand in zip(axs, panels, candidates):
        for i in (3, 2, 1, 0):
            line = method_style(i)
            if i == 1 and singular:
                ax.plot(t[before], curves[i, before], label=labels[i], **line)
                # 切换后的有限反馈单独标记，避免跨越奇点连线。
                ax.plot(t[~before], curves[i, ~before], **line)
            else:
                ax.plot(t, curves[i], label=labels[i], **line)
        marker = horizon if singular else freeze
        ax.axvline(marker, color='#8895a3', lw=.8, ls=(0, (3, 2)), zorder=0)
        lo = min(float(np.min(c)) for c in curves)
        hi = max(float(np.max(c)) for c in curves)
        if lo<=0:
            ax.margins(y=.10)
        else:
            ax.set_yscale('log')
            ax.set_ylim(lo/1.3, hi*1.45)
        ticks = [v for v in cand if lo/1.3 <= v <= hi*1.45]
        if singular:
            ax.set_xlim(t[0], DISPLAY_END)
            ax.annotate(r'$k_p\to+\infty$' if ax is axs[0] else r'$k_d\to+\infty$',
                        xy=(horizon, hi), xytext=(.71,.87), textcoords='axes fraction',
                        color=colors[1], fontsize=10,
                        arrowprops=dict(arrowstyle='->', color=colors[1], lw=.85))
            # 局部窗口展示常规量级，主图保留最后一次采样的完整幅度。
            inset = ax.inset_axes([.115,.50,.48,.43])
            early = t <= .84*horizon
            for i in (3,2,1,0):
                inset.plot(t[early],curves[i,early],**method_style(i, width=.95))
            inset.set_yscale('log')
            inset.yaxis.set_minor_formatter(NullFormatter())
            if ax is axs[1]:
                low, high = inset.get_ylim()
                marks = [v for v in (2, 5, 10, 20, 50, 100) if low <= v <= high]
                inset.set_yticks(marks, labels=[str(v) for v in marks])
            inset.set_xlim(0, .84*horizon)
            inset.tick_params(labelsize=7,direction='in',which='both')
            inset.set_xlabel('Time (s)',fontsize=7,labelpad=0)
        elif lo>0 and len(ticks)>1:
            ax.set_yticks(ticks)
            ax.set_yticklabels([f'{v:g}' for v in ticks])
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(direction='in', labelsize=10, which='both')
        if not singular:
            ax.set_xlim(t[0], DISPLAY_END)
        ax.set_xticks(np.arange(0, DISPLAY_END + .01, 1.5))
        ax.set_xlabel('Time (s)')
        ax.set_ylabel(ylabel)
        ax.text(-.005, 1.02, panel, transform=ax.transAxes, ha='left', va='bottom', fontsize=10)
    fig.text(.50,.864,title,ha="center",va="bottom",fontsize=11,fontweight="bold")
    if singular:
        note = rf'EP22 diverges as $t\to T_p^-$ ($T_p={horizon:g}$ s). Finite feedback resumes at $T_p$.'
    else:
        note = rf'$T_p={horizon:g}$ s. EP22 gains freeze at {freeze:.3f} s.'
    fig.text(.5,.068,note,ha='center',fontsize=9)
    fig.text(.5,.022,'Z25 shows linear terms only.   Y22 uses predicted position and inner-loop velocity.',
             ha='center',fontsize=9)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], ncol=4, loc='upper center', 
               columnspacing=1.0, handlelength=2.25, handletextpad=.45, fontsize=9)
    for ext in ('png', 'pdf'):
        fig.savefig(folder/f'{tag}_f_gains.{ext}', dpi=300, bbox_inches='tight', pad_inches=.1)
    plt.close(fig)

