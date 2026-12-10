"""Vector figure for the scripted failure and final scene."""

from html import escape


def write_comparison(path, case, initial, repair):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 340" role="img" aria-labelledby="title">',
        '<title id="title">搬运计划修订前后</title>',
        '<rect width="900" height="340" fill="#eef3ee"/>',
        '<g font-family="Microsoft YaHei, sans-serif" fill="#172d2a">',
    ]

    def label(x, y, value, size, fill="#172d2a"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}">{escape(value)}</text>')

    def rect(x, y, width, height, fill, radius=8):
        parts.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{radius}" fill="{fill}"/>')

    label(28, 43, "桌面搬运计划修订前后", 25)
    label(28, 69, "任务：红箱移到目标区，蓝盒仍放在红箱上。", 15)
    colors = dict(zip((item for stack in case.initial.values() for item in stack), ("#a33733", "#1b6280", "#525763")))
    names = {"red_box": "红箱", "blue_box": "蓝盒", "gray_box": "灰盒"}
    zones = {"source": "起始区", "buffer": "暂存位", "target": "目标区"}
    panels = (
        (28, initial["state"], "初稿 · 执行失败", "第 1 步：红箱被蓝盒压住。", "#9e3729"),
        (464, repair["state"], "修订 · 目标达成", "暂存蓝盒 → 搬红箱 → 放回蓝盒", "#28624d"),
    )
    for x, state, title, note, accent in panels:
        rect(x, 93, 408, 202, "#ffffff", 12)
        label(x + 16, 124, title, 19, accent)
        label(x + 16, 149, note, 14)
        for i, (zone, zone_name) in enumerate(zones.items()):
            left = x + 15 + 128 * i
            rect(left, 164, 122, 112, "#eef3ee")
            label(left + 13, 184, zone_name, 13)
            for level, item in enumerate(state[zone]):
                top = 248 - level * 23
                rect(left + 8, top, 106, 20, colors[item], 4)
                label(left + 17, top + 15, names[item], 13, "#ffffff")
    label(28, 322, "手写计划的机制演示 · 模型实验另有独立执行轨迹", 13, "#426057")
    parts.extend(("</g>", "</svg>"))
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
