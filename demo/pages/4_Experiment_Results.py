import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from demo import charts
from demo.analysis.common import scale_kind
from demo.analysis.loss_based_filtering import classify_pipeline_tag, relative_to_project
from demo.components import render_elf_naming_notice
from demo.core.cloud_storage import ensure_cloud_data_or_stop
from demo.core.results_loader import discover_result_files, read_result, flatten_json

ensure_cloud_data_or_stop()

st.title("Experiment Results")
st.write("Duyệt các file kết quả CSV/JSON có sẵn trong project (đã gắn nhãn phân biệt nhánh Attack và Defense).")
files = discover_result_files()
if not files:
    st.warning("Chưa tìm thấy file kết quả. Kiểm tra RESULTS_ROOTS trong demo/config.py.")
    st.stop()

tags = [classify_pipeline_tag(p) for p in files]
labels = [f"{tag['badge']}  {relative_to_project(p)}" for p, tag in zip(files, tags)]
selected = st.selectbox("Chọn file kết quả", labels)
selected_idx = labels.index(selected)
path = files[selected_idx]
selected_tag = tags[selected_idx]

if selected_tag["is_elf_ambiguous"]:
    render_elf_naming_notice(context="explorer", expanded=False)


def draw_quick_chart(result: pd.DataFrame) -> None:
    numeric = [c for c in result.select_dtypes(include="number").columns
               if not pd.api.types.is_bool_dtype(result[c])]
    if not numeric:
        return
    st.subheader("Biểu đồ nhanh")
    c1, c2, c3 = st.columns(3)
    metric = c1.selectbox("Cột giá trị (trục Y)", numeric)
    x_options = [c for c in result.columns if c != metric]
    if not x_options:
        return
    x_col = c2.selectbox("Trục X", x_options)
    group_options = ["(không)"] + [c for c in result.columns
                                   if c not in (metric, x_col) and 1 < result[c].nunique(dropna=True) <= 12]
    group = c3.selectbox("Tách thành nhiều nhóm", group_options)
    group = None if group == "(không)" else group

    columns = [x_col, metric] + ([group] if group else [])
    data = result[columns].dropna().copy()
    if data.empty:
        st.info("Không có dòng hợp lệ để vẽ.")
        return

    keys = [x_col] + ([group] if group else [])
    std_col = None
    if data.duplicated(keys, keep=False).any():
        how = st.radio(
            "Nhiều dòng có cùng giá trị trục X" + (" và nhóm" if group else "") + " — xử lý thế nào?",
            ["Lấy mean ± std", "Lấy median", "Giữ từng dòng (chấm rời)"], horizontal=True,
        )
        if how == "Giữ từng dòng (chấm rời)":
            fig = charts.line_figure(
                data.assign(**{x_col: pd.to_numeric(data[x_col], errors="coerce")}), x_col, metric,
                series=group, y_kind=scale_kind(data[metric], metric), x_title=x_col, y_title=metric,
            ) if pd.api.types.is_numeric_dtype(data[x_col]) else None
            if fig is None:
                st.info("Chế độ này cần trục X là số; hãy chọn mean hoặc median.")
                return
            fig.update_traces(mode="markers")
            st.plotly_chart(fig, width="stretch", config=charts.PLOT_CONFIG)
            return
        grouped = data.groupby(keys, dropna=False)[metric]
        if how == "Lấy mean ± std":
            data = grouped.mean().reset_index()
            data["std"] = grouped.std(ddof=1).values
            std_col = "std"
        else:
            data = grouped.median().reset_index()
        st.caption(f"Mỗi điểm là {how.split(' ')[1]} của tối đa {int(grouped.size().max())} dòng gốc.")

    kind = scale_kind(result[metric], metric)
    if pd.api.types.is_numeric_dtype(data[x_col]) and data[x_col].nunique() > 1:
        fig = charts.line_figure(
            data, x_col, metric, series=group, y_std=std_col, y_kind=kind,
            x_kind=scale_kind(result[x_col], x_col), x_title=x_col, y_title=metric,
            title=f"{metric} theo {x_col}",
        )
    elif group is None and data[x_col].nunique() > 12:
        fig = charts.hbar_figure(data, x_col, metric, std=std_col, value_kind=kind,
                                 ascending=False, value_title=metric, title=f"{metric} theo {x_col}")
    else:
        fig = charts.bar_figure(data, x_col, metric, series=group, y_std=std_col, y_kind=kind,
                                x_title=x_col, y_title=metric, title=f"{metric} theo {x_col}")
    st.plotly_chart(fig, width="stretch", config=charts.PLOT_CONFIG)


try:
    result = read_result(path)
    st.caption(f"File: {path}")
    if isinstance(result, pd.DataFrame):
        st.write(f"Kích thước: {result.shape[0]} dòng × {result.shape[1]} cột")
        st.dataframe(result, width="stretch", hide_index=True)
        draw_quick_chart(result)
    elif isinstance(result, dict):
        st.json(result)
        flat = pd.DataFrame(flatten_json(result), columns=["Metric / Field", "Value"])
        st.dataframe(flat, width="stretch", hide_index=True)
    elif isinstance(result, list):
        st.write(f"Danh sách JSON gồm **{len(result):,}** phần tử (hiển thị tối đa 100 phần tử đầu):")
        st.dataframe(pd.DataFrame({"Item": result[:100]}), width="stretch", hide_index=True)
    else:
        st.write(result)
except Exception as exc:
    st.error(f"Không đọc được file: {exc}")
