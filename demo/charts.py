"""Biểu đồ Plotly dùng chung cho các trang phân tích.

Nguyên tắc trình bày (thay cho st.line_chart / st.bar_chart mặc định):
- Trục X số luôn được sắp tăng dần theo giá trị thật (không sắp theo chữ cái).
- Mọi trục có tiêu đề và đơn vị; metric dạng tỷ lệ hiển thị theo %.
- Có error bar (± std) khi dữ liệu có nhiều seed.
- Bar chart bắt đầu từ 0; line chart có thể zoom trục Y để thấy chênh lệch nhỏ.
- Không tự gộp (mean) các điều kiện khác nhau.
"""
from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from demo.analysis.common import axis_format, natural_sort

# Bảng màu Okabe–Ito: phân biệt được với người mù màu.
PALETTE = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#666666", "#B8A100",
]
DASHES = ["solid", "dash", "dot", "dashdot"]
PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def color_for(index: int) -> str:
    return PALETTE[index % len(PALETTE)]


def dash_for(index: int) -> str:
    return DASHES[(index // len(PALETTE)) % len(DASHES)]


def tick_text(value: float, kind: str) -> str:
    if kind == "fraction":
        return f"{value * 100:g}%"
    if kind == "percent":
        return f"{value:g}%"
    return f"{value:g}"


def _hover_value(kind: str) -> str:
    return {"fraction": "%{y:.2%}", "percent": "%{y:.2f}%"}.get(kind, "%{y:.4g}")


def _finite(values) -> list[float]:
    return [float(v) for v in values if v is not None and not pd.isna(v) and math.isfinite(float(v))]


def y_range(values, kind: str, zoom: bool, std=None):
    """Khoảng trục Y: metric bị chặn [0,1]/[0,100] mặc định hiển thị đủ thang."""
    top = {"fraction": 1.0, "percent": 100.0}.get(kind)
    data = _finite(values)
    if not data:
        return None
    err = _finite(std) if std is not None else []
    lo = min(data) - (max(err) if err else 0)
    hi = max(data) + (max(err) if err else 0)
    if top is None:
        return None
    if not zoom:
        return [0, top * 1.03]
    pad = max((hi - lo) * 0.15, top * 0.01)
    return [max(0.0, lo - pad), min(top * 1.03, hi + pad)]


def _base_layout(fig: go.Figure, title: str | None, height: int, legend_below: bool = True):
    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 16}} if title else None,
        height=height,
        margin={"l": 60, "r": 20, "t": 60 if title else 24, "b": 70},
        hovermode="closest",
        legend={
            "orientation": "h", "yanchor": "top", "y": -0.2, "x": 0, "title": {"text": ""},
        } if legend_below else {},
        font={"size": 13},
    )
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.25)", zeroline=False, automargin=True)
    return fig


def empty_figure(message: str, height: int = 300) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font={"size": 14})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=height)
    return fig


def _series_iter(frame: pd.DataFrame, series: str | None):
    if series is None:
        yield None, frame
        return
    order = list(dict.fromkeys(frame[series].tolist()))
    for name in order:
        yield name, frame[frame[series] == name]


# --------------------------------------------------------------------------- #
# Line chart theo trục X số (rate, seed, ...) hoặc nhãn (category)
# --------------------------------------------------------------------------- #
def line_figure(
    frame: pd.DataFrame,
    x: str,
    y: str,
    *,
    series: str | None = None,
    y_std: str | None = None,
    x_kind: str = "raw",
    y_kind: str = "raw",
    x_title: str | None = None,
    y_title: str | None = None,
    category_x: bool = False,
    zoom_y: bool = False,
    title: str | None = None,
    height: int = 430,
) -> go.Figure:
    data = frame.copy()
    data[x] = pd.to_numeric(data[x], errors="coerce")
    data = data.dropna(subset=[x, y]).sort_values(x, kind="stable")
    fig = go.Figure()
    if data.empty:
        return empty_figure("Không có dữ liệu hợp lệ để vẽ", height)

    xs_all = sorted(data[x].unique().tolist())
    for i, (name, part) in enumerate(_series_iter(data, series)):
        xs = part[x]
        if category_x:
            xs = xs.map(lambda v: tick_text(v, x_kind))
        err = None
        if y_std is not None and part[y_std].notna().any():
            err = {"type": "data", "array": part[y_std].fillna(0).tolist(),
                   "visible": True, "thickness": 1.4, "width": 4}
        fig.add_trace(go.Scatter(
            x=xs, y=part[y], mode="lines+markers",
            name=str(name) if name is not None else (y_title or y),
            showlegend=series is not None,
            line={"color": color_for(i), "width": 2.4, "dash": dash_for(i)},
            marker={"size": 8, "color": color_for(i)},
            error_y=err,
            hovertemplate=f"{'%{fullData.name}<br>' if series else ''}"
                          f"{x_title or x}: %{{x}}<br>{y_title or y}: {_hover_value(y_kind)}<extra></extra>",
        ))

    if category_x:
        fig.update_xaxes(type="category", categoryorder="array",
                         categoryarray=[tick_text(v, x_kind) for v in xs_all])
    elif len(xs_all) <= 14:
        fig.update_xaxes(tickmode="array", tickvals=xs_all,
                         ticktext=[tick_text(v, x_kind) for v in xs_all])
    fig.update_xaxes(title_text=x_title or x)
    fig.update_yaxes(title_text=y_title or y, **axis_format(y_kind),
                     range=y_range(data[y], y_kind, zoom_y, data[y_std] if y_std else None))
    return _base_layout(fig, title, height, legend_below=series is not None)


# --------------------------------------------------------------------------- #
# Grouped bar (x là nhãn)
# --------------------------------------------------------------------------- #
def bar_figure(
    frame: pd.DataFrame,
    x: str,
    y: str,
    *,
    series: str | None = None,
    y_std: str | None = None,
    y_kind: str = "raw",
    x_title: str | None = None,
    y_title: str | None = None,
    title: str | None = None,
    height: int = 430,
) -> go.Figure:
    data = frame.dropna(subset=[x, y]).copy()
    if data.empty:
        return empty_figure("Không có dữ liệu hợp lệ để vẽ", height)
    order = natural_sort(data[x].unique().tolist())
    fig = go.Figure()
    for i, (name, part) in enumerate(_series_iter(data, series)):
        err = None
        if y_std is not None and part[y_std].notna().any():
            err = {"type": "data", "array": part[y_std].fillna(0).tolist(), "visible": True}
        fig.add_trace(go.Bar(
            x=part[x].astype(str), y=part[y],
            name=str(name) if name is not None else (y_title or y),
            showlegend=series is not None,
            marker_color=color_for(i), error_y=err,
            hovertemplate=f"{'%{fullData.name}<br>' if series else ''}"
                          f"{x_title or x}: %{{x}}<br>{y_title or y}: {_hover_value(y_kind)}<extra></extra>",
        ))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text=x_title or x, type="category",
                     categoryorder="array", categoryarray=[str(v) for v in order])
    fig.update_yaxes(title_text=y_title or y, **axis_format(y_kind),
                     range=y_range(data[y], y_kind, False, data[y_std] if y_std else None))
    return _base_layout(fig, title, height, legend_below=series is not None)


# --------------------------------------------------------------------------- #
# Horizontal bar cho nhiều lớp (38 class): sắp theo giá trị, không theo chữ cái
# --------------------------------------------------------------------------- #
def hbar_figure(
    frame: pd.DataFrame,
    label: str,
    value: str,
    *,
    std: str | None = None,
    value_kind: str = "raw",
    ascending: bool = True,
    highlight=None,
    value_title: str | None = None,
    title: str | None = None,
) -> go.Figure:
    data = frame.dropna(subset=[label, value]).copy()
    if data.empty:
        return empty_figure("Không có dữ liệu hợp lệ để vẽ")
    data = data.sort_values(value, ascending=ascending, kind="stable")
    labels = data[label].astype(str).tolist()
    colors = [
        "#D55E00" if highlight is not None and str(l) == str(highlight) else "#0072B2"
        for l in labels
    ]
    err = None
    if std is not None and data[std].notna().any():
        err = {"type": "data", "array": data[std].fillna(0).tolist(), "visible": True}
    fig = go.Figure(go.Bar(
        x=data[value], y=labels, orientation="h", marker_color=colors, error_x=err,
        hovertemplate=f"%{{y}}<br>{value_title or value}: "
                      f"{_hover_value(value_kind).replace('%{y', '%{x')}<extra></extra>",
    ))
    # Plotly vẽ phần tử đầu ở dưới cùng; đảo để dòng đầu bảng nằm trên cùng.
    fig.update_yaxes(type="category", categoryorder="array",
                     categoryarray=labels[::-1], automargin=True, title_text="")
    fig.update_xaxes(title_text=value_title or value, **axis_format(value_kind),
                     range=y_range(data[value], value_kind, False, data[std] if std else None))
    height = max(320, 26 * len(labels) + 110)
    return _base_layout(fig, title, height, legend_below=False)


# --------------------------------------------------------------------------- #
# Backdoor: ASR | Clean Accuracy cạnh nhau theo poisoning rate
# --------------------------------------------------------------------------- #
def rate_panels(
    summary: pd.DataFrame,
    series: str,
    panels: list[dict],
    *,
    category_x: bool = False,
    show_error: bool = True,
    height: int = 460,
) -> go.Figure:
    """`summary` có cột rate (đơn vị %), series (nhãn) và các metric (đơn vị %).

    panels: [{"y": "asr", "std": "asr_std", "title": "ASR (%)", "zoom": False}, ...]
    """
    data = summary.dropna(subset=["rate"]).sort_values("rate", kind="stable")
    if data.empty or not panels:
        return empty_figure("Không có dữ liệu để vẽ", height)
    fig = make_subplots(rows=1, cols=len(panels), subplot_titles=[p["title"] for p in panels],
                        horizontal_spacing=0.09)
    rates = sorted(data["rate"].unique().tolist())
    names = list(dict.fromkeys(data[series].tolist()))
    for col, panel in enumerate(panels, start=1):
        for i, name in enumerate(names):
            part = data[data[series] == name]
            part = part.dropna(subset=[panel["y"]])
            if part.empty:
                continue
            xs = part["rate"].map(lambda v: tick_text(v, "percent")) if category_x else part["rate"]
            err = None
            std_col = panel.get("std")
            if show_error and std_col in part and part[std_col].notna().any():
                err = {"type": "data", "array": part[std_col].fillna(0).tolist(),
                       "visible": True, "thickness": 1.4, "width": 4}
            fig.add_trace(go.Scatter(
                x=xs, y=part[panel["y"]], mode="lines+markers", name=str(name),
                legendgroup=str(name), showlegend=(col == 1),
                line={"color": color_for(i), "width": 2.4, "dash": dash_for(i)},
                marker={"size": 8, "color": color_for(i)}, error_y=err,
                hovertemplate=f"%{{fullData.name}}<br>Poisoning rate: %{{x}}"
                              f"<br>{panel['title']}: %{{y:.2f}}%<extra></extra>",
            ), row=1, col=col)
        values = data[panel["y"]]
        stds = data[panel["std"]] if show_error and panel.get("std") in data else None
        fig.update_yaxes(range=y_range(values, "percent", panel.get("zoom", False), stds),
                         ticksuffix="%", row=1, col=col)
        fig.update_xaxes(title_text="Poisoning rate (%)", row=1, col=col)
        if category_x:
            fig.update_xaxes(type="category", categoryorder="array",
                             categoryarray=[tick_text(v, "percent") for v in rates], row=1, col=col)
        else:
            fig.update_xaxes(tickmode="array", tickvals=rates if len(rates) <= 14 else None,
                             ticktext=[tick_text(v, "percent") for v in rates] if len(rates) <= 14 else None,
                             row=1, col=col)
    return _base_layout(fig, None, height)


# --------------------------------------------------------------------------- #
# Backdoor: đánh đổi ASR vs Clean Accuracy (mỗi điểm = một rate)
# --------------------------------------------------------------------------- #
def tradeoff_figure(summary: pd.DataFrame, series: str, *, height: int = 460) -> go.Figure:
    data = summary.dropna(subset=["asr", "ca"]).sort_values("rate", kind="stable")
    if data.empty:
        return empty_figure("Cần cả ASR và Clean Accuracy để vẽ biểu đồ này", height)
    fig = go.Figure()
    for i, name in enumerate(dict.fromkeys(data[series].tolist())):
        part = data[data[series] == name]
        labels = part["rate"].map(lambda v: tick_text(v, "percent")) if part["rate"].notna().any() else None
        fig.add_trace(go.Scatter(
            x=part["ca"], y=part["asr"], mode="lines+markers+text", name=str(name),
            text=labels, textposition="top center",
            line={"color": color_for(i), "width": 1.6, "dash": "dot"},
            marker={"size": 10, "color": color_for(i)},
            hovertemplate="%{fullData.name}<br>Clean Acc: %{x:.2f}%<br>ASR: %{y:.2f}%"
                          "<br>Rate: %{text}<extra></extra>",
        ))
    fig.update_xaxes(title_text="Clean Accuracy (%) — càng cao càng khó bị phát hiện", ticksuffix="%")
    fig.update_yaxes(title_text="ASR (%) — càng cao tấn công càng hiệu quả", ticksuffix="%",
                     range=[0, 103])
    return _base_layout(fig, None, height)


# --------------------------------------------------------------------------- #
# Heatmap (ví dụ trigger size × rate)
# --------------------------------------------------------------------------- #
def heatmap_figure(
    pivot: pd.DataFrame,
    *,
    x_title: str,
    y_title: str,
    z_title: str,
    zmin: float | None = 0,
    zmax: float | None = 100,
    suffix: str = "%",
    height: int = 380,
) -> go.Figure:
    if pivot.empty:
        return empty_figure("Không có dữ liệu để vẽ", height)
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=[str(c) for c in pivot.columns], y=[str(i) for i in pivot.index],
        zmin=zmin, zmax=zmax, colorscale="Blues", colorbar={"title": z_title, "ticksuffix": suffix},
        texttemplate="%{z:.1f}" + suffix, hoverongaps=False,
        hovertemplate=f"{x_title}: %{{x}}<br>{y_title}: %{{y}}<br>{z_title}: %{{z:.2f}}{suffix}<extra></extra>",
    ))
    fig.update_xaxes(title_text=x_title, type="category", categoryorder="array",
                     categoryarray=[str(c) for c in pivot.columns])
    fig.update_yaxes(title_text=y_title, type="category", categoryorder="array",
                     categoryarray=[str(i) for i in pivot.index])
    return _base_layout(fig, None, height, legend_below=False)


# --------------------------------------------------------------------------- #
# Phân tán theo seed (box + từng điểm)
# --------------------------------------------------------------------------- #
def seed_box_figure(
    raw: pd.DataFrame,
    metric: str,
    series: str,
    *,
    y_title: str,
    height: int = 430,
) -> go.Figure:
    data = raw.dropna(subset=["rate", metric])
    if data.empty:
        return empty_figure("Không có dữ liệu per-run để vẽ", height)
    fig = go.Figure()
    rates = sorted(data["rate"].unique().tolist())
    for i, name in enumerate(dict.fromkeys(data[series].tolist())):
        part = data[data[series] == name]
        fig.add_trace(go.Box(
            x=part["rate"].map(lambda v: tick_text(v, "percent")), y=part[metric], name=str(name),
            boxpoints="all", jitter=0.4, pointpos=0, marker={"color": color_for(i), "size": 6},
            line={"color": color_for(i)}, fillcolor="rgba(0,0,0,0)",
            hovertemplate=f"%{{fullData.name}}<br>Rate: %{{x}}<br>{y_title}: %{{y:.2f}}%<extra></extra>",
        ))
    fig.update_layout(boxmode="group")
    fig.update_xaxes(title_text="Poisoning rate (%)", type="category", categoryorder="array",
                     categoryarray=[tick_text(v, "percent") for v in rates])
    fig.update_yaxes(title_text=y_title, ticksuffix="%")
    return _base_layout(fig, None, height)
