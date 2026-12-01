import pandas as pd
import streamlit as st


def show_prediction(title, prediction, class_names):
    st.subheader(title)
    if not prediction:
        st.info("Không có kết quả dự đoán.")
        return
    first = prediction[0]
    name = class_names.get(first["class_idx"], f"Class {first['class_idx']}")
    st.metric("Top prediction", name, f"{first['confidence']:.2%}")
    frame = pd.DataFrame([
        {
            "Rank": i + 1,
            "Class": class_names.get(item["class_idx"], f"Class {item['class_idx']}"),
            "Confidence": item["confidence"],
        }
        for i, item in enumerate(prediction)
    ])
    st.dataframe(frame.style.format({"Confidence": "{:.2%}"}), width="stretch", hide_index=True)


def show_metric_columns(df: pd.DataFrame, candidates: tuple[str, ...]):
    columns = [c for c in df.columns if c.lower() in {x.lower() for x in candidates}]
    if columns:
        st.dataframe(df[columns], width="stretch", hide_index=True)
