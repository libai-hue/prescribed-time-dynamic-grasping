"""Additional figures and a portable offline selection page for paired runs."""

import csv
import json
from pathlib import Path

import numpy as np

from .plots import MATLAB_STYLE, METHODS, colors, names, plt, plot_methods

CASES = {"nominal": "无扰动", "disturbed": "有扰动"}
CASES_EN = {"nominal": "Without disturbances", "disturbed": "With disturbances"}
BASE = {
    "a_position": ("误差", "相对位置误差"),
    "b_speed": ("误差", "相对速度误差"),
    "c_torque": ("力矩", "实际力矩范数"),
    "d_variation": ("力矩", "累积力矩总变差"),
    "e_trajectory": ("轨迹", "三维轨迹与托盘俯视图"),
    "f_gains": ("增益", "增益全貌与局部放大"),
}
GAIN_LABELS = [r"Nominal $k_p$ (s$^{-2}$)", r"Nominal $k_d$ (s$^{-1}$)"]
GAIN_NAMES = [*names[:2], "Z25 (linear)", "Y22 (cascade)"]
DISPLAY_END = 6.0


def save(fig, folder, entries, key, group, title, note):
    stem = f"{folder.name}_{key}"
    for fmt in ("png", "pdf"):
        fig.savefig(
            folder / f"{stem}.{fmt}", dpi=300, bbox_inches="tight", pad_inches=0.09
        )
    plt.close(fig)
    entries.append((folder.name, stem, group, title, note))


def panels(count, cols=1, height=2.05):
    fig, axes = plt.subplots(
        count // cols,
        cols,
        squeeze=False,
        layout="constrained",
        figsize=(8.3 if cols == 2 else 6.2, height * (count // cols) + 0.45),
    )
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9, direction="in")
        ax.margins(x=0, y=0.09)
    return fig, list(axes.flat)


def legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        labels[::-1],
        loc="outside upper center",
        ncol=4,
        fontsize=9,
        columnspacing=1.0,
    )


def compare(ax, t, values, ylabel, labels=names):
    plot_methods(ax, t, values, labels)
    ax.set(xlabel="Time (s)", ylabel=ylabel)


def gain_views(folder, entries):
    with np.load(folder / f"{folder.name}_coefficients.npz") as data:
        t = data["gain_time"]
        horizon = float(data["horizon"])
        gains = [data["kp_nominal"], data["kd_nominal"]]
        singular = np.isnan(data["freeze"]).item()
    pre = t < horizon
    note = "Z25 取显式线性项，Y22 取级联系数。"
    if singular:
        note += f"EP22 截止前最后采样为 {t[pre][-1]:g} s，箭头表示左极限。"
    for label, values, key, title in zip(
        GAIN_LABELS, gains, ["kp", "kd"], ["位置增益", "速度增益"]
    ):
        fig, (ax,) = panels(1, height=3)
        compare(ax, t[pre], values[:, pre], label, labels=GAIN_NAMES)
        ax.set_yscale("log")
        if singular:
            ax.set_xlim(0, DISPLAY_END)
            ax.annotate(
                rf"$t\to {horizon:g}^-$,  $k_{key[-1]}\to+\infty$",
                xy=(t[pre][-1], values[1, pre][-1]),
                xytext=(0.38, 0.83),
                textcoords="axes fraction",
                color=colors[1],
                arrowprops={"arrowstyle": "->", "color": colors[1]},
            )
        legend(fig, ax)
        save(fig, folder, entries, key, "增益", title + " · 截止前", note)
    fig, axes = panels(2, 2, 2.85)
    tail = pre & (t >= horizon - 1)
    for ax, values, label in zip(axes, gains, GAIN_LABELS):
        plot_methods(ax, horizon - t[tail], values[:, tail], GAIN_NAMES)
        ax.set(xscale="log", yscale="log", xlabel=r"Time remaining $T_p-t$ (s)", ylabel=label)
        ax.invert_xaxis()
    legend(fig, axes[0])
    save(fig, folder, entries, "gain_tail", "增益", "四法增益 · 最后 1 秒",
         "双对数坐标，横轴从左至右为递减的剩余时间。")


def case_figures(folder, entries):
    tag = folder.name
    with (folder / "trials.csv").open() as stream:
        first = next(csv.DictReader(stream))
    pair = f"{first['seed']}_{first['dx_mm']}"
    note = f"首组配对 · 种子 {first['seed']}，偏移 {first['dx_mm']} mm"
    with (folder / "parameters.json").open() as stream:
        cfg = json.load(stream)["config"]
    for key, (group, title) in BASE.items():
        caption = note if key == "e_trajectory" else "按偏移取均值，再按种子取中位数。"
        if key == "f_gains":
            caption = "控制器记录的名义系数，竖线标记增益切换时刻。"
        entries.append((tag, f"{tag}_{key}", group, title, caption))
    gain_views(folder, entries)
    records = []
    for method in METHODS:
        with np.load(folder / "raw" / f"{pair}_{method}.npz") as data:
            records.append(dict(data))
    t = records[0]["t"]

    def stack(key):
        return np.stack([record[key] for record in records])

    position = 1000 * (stack("obj") - stack("rail"))
    velocity = 1000 * (stack("velocity") - stack("railVelocity"))
    applied = stack("tau_applied")
    torque = np.linalg.norm(applied, axis=1)
    metrics = [
        (np.linalg.norm(position, axis=1), "Position error (mm)"),
        (np.linalg.norm(velocity, axis=1), "Speed error (mm/s)"),
        (torque, r"Applied torque (N$\cdot$m)"),
        (
            np.linalg.norm(
                np.diff(applied, axis=2, prepend=applied[:, :, :1]), axis=1
            ).cumsum(axis=1),
            r"Torque variation (N$\cdot$m)",
        ),
    ]
    for start, end, key, title in [
        (0, DISPLAY_END, "overview", "四项性能总览"),
        (5.7, 6, "terminal", "截止前 300 ms"),
        (5.8, 8, "release", "释放与稳定阶段"),
    ]:
        mask = (t >= start) & (t <= end)
        fig, axes = panels(4, 2)
        for ax, (values, label) in zip(axes, metrics):
            compare(ax, t[mask], values[:, mask], label)
            if end == DISPLAY_END:
                ax.set_xlim(0, DISPLAY_END)
                ax.set_xticks(np.arange(0, DISPLAY_END + .01, 1.5))
            if end > 6:
                ax.axvline(6, color="#718096", ls=":", lw=0.9)
        legend(fig, axes[0])
        save(fig, folder, entries, key, "综合", title, note)
    fig, axes = panels(4, 2)
    for ax, (values, label) in zip(axes, metrics):
        compare(ax, t[5700:6001], values[:, 5700:6001], label)
        ax.set_yscale("symlog", linthresh=1)
    legend(fig, axes[0])
    save(
        fig,
        folder,
        entries,
        "terminal_detail",
        "综合",
        "四法末段细节 · 对称对数坐标",
        note,
    )
    for key, data, unit, title in [
        ("xyz", position, "mm", "物体相对托盘的位置分量"),
        ("vxyz", velocity, "mm/s", "物体相对托盘的速度分量"),
        (
            "tracking",
            (stack("obj") - stack("target")) * 1000,
            "mm",
            "物体相对参考轨迹的偏差",
        ),
    ]:
        fig, axes = panels(3, height=1.75)
        for j, ax in enumerate(axes):
            mask = t <= DISPLAY_END
            compare(ax, t[mask], data[:, j, mask], f"Δ{'XYZ'[j]} ({unit})")
            ax.set_xlim(0, DISPLAY_END)
            ax.set_xticks(np.arange(0, DISPLAY_END + .01, 1.5))
        legend(fig, axes[0])
        save(fig, folder, entries, key, "轨迹", title, note)
    fig, axes = panels(4, 2)
    for ax, (data, label) in zip(
        axes,
        [
            (stack("finger") * 1000, "Finger opening (mm)"),
            (stack("grip"), "Grip force (N)"),
            (stack("normal"), "Support force (N)"),
            (position[:, 2], "Vertical gap (mm)"),
        ],
    ):
        compare(ax, t[5700:], data[:, 5700:], label)
    legend(fig, axes[0])
    save(fig, folder, entries, "contact", "接触", "开爪、抓持、支撑与间隙", note)
    fig, axes = panels(2)
    limits = np.asarray(cfg["LIMIT"])[None, :, None]
    request = np.max(abs(stack("tau_raw")) / limits, axis=1)
    command = np.max(abs(stack("cmd")[:, :7]) / limits, axis=1)
    for ax, values, label in zip(
        axes, [request, command], ["Requested / limit", "Clipped / limit"]
    ):
        mask = (t >= 5.5) & (t <= DISPLAY_END)
        compare(ax, t[mask][::2], values[:, mask][:, ::2], label)
        ax.axhline(1, color="#525d68", ls=":", lw=0.9)
    axes[0].set_yscale("log")
    legend(fig, axes[0])
    save(
        fig,
        folder,
        entries,
        "limit",
        "力矩",
        "请求力矩与限幅指令",
        note + "。各关节绝对值除以各自上限后取最大值，按指令时钟绘制。",
    )
    joint_data = [(stack("q"), "Angle (rad)"), (stack("dq"), "Rate (rad/s)"),
                  (applied, r"Torque (N$\cdot$m)")]
    for j in range(7):
        fig, axes = panels(3, height=1.85)
        for ax, (values, label) in zip(axes, joint_data):
            compare(ax, t, values[:, j], f"J{j+1} · {label}")
            ax.axvline(6, color="#718096", ls=":", lw=.9)
        legend(fig, axes[0])
        save(fig, folder, entries, f"joint_{j+1}", "关节",
             f"关节 {j+1} · 角度、速度与实际力矩", note)


@plt.rc_context(MATLAB_STYLE)
def gallery(root, tags):
    entries = []
    for tag in tags:
        case_figures(root / tag, entries)
    if len(tags) == 2:
        folder = root / "paired"
        folder.mkdir(exist_ok=True)
        fig, axes = panels(4, 2, 2.35)
        endpoints = []
        for tag in tags:
            with np.load(root / tag / "curves.npz") as data:
                if tuple(data["methods"]) != METHODS:
                    raise ValueError("工况对照的方法顺序与图例不一致")
                endpoints.append(data["median"][:, :, -1])
        labels = ["Position (mm)", "Speed (mm/s)", r"Torque (N$\cdot$m)", r"Variation (N$\cdot$m)"]
        for ax, values, label in zip(axes, np.stack(endpoints, axis=-1).transpose(1,0,2), labels):
            plot_methods(ax, np.arange(2), values)
            ax.set_xticks([0, 1], [CASES_EN[tag] for tag in tags], fontsize=8)
            ax.set(xlim=(-.2, 1.2), ylabel=label)
            if np.all(values > 0):
                ax.set_yscale("log")
        legend(fig, axes[0])
        save(
            fig,
            folder,
            entries,
            "endpoint",
            "综合",
            "6 秒时的两工况对照",
            "按偏移取均值，再按种子取中位数。各项采用独立纵轴。",
        )
    items = []
    for tag, stem, group, title, note in entries:
        items.append([CASES.get(tag, "工况对照"), f"{tag}/{stem}", group, title, note])
    template = Path(__file__).with_name("gallery.html").read_text(encoding="utf-8")
    index = root / "index.html"
    index.write_text(
        template.replace("__DATA__", json.dumps(items, ensure_ascii=False)),
        encoding="utf-8",
    )
    print(f"{len(items)} 张图，选图页 {index}", flush=True)
