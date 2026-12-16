
import streamlit as st
import cv2
import os

def count_figures(image_path, threshold1=50, threshold2=150):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError("figures.png не найден")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, threshold1, threshold2)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    contours = [c for c in contours if cv2.contourArea(c) > 50]

    result = image.copy()
    cv2.drawContours(result, contours, -1, (0, 255, 0), 2)

    return len(contours), gray, blurred, edges, result


st.set_page_config(page_title="Підрахунок фігур", layout="wide")
st.title("🔍 Computer Vision — Підрахунок геометричних фігур")

t1 = st.sidebar.slider("Threshold 1", 0, 255, 50)
t2 = st.sidebar.slider("Threshold 2", 0, 255, 150)

if os.path.exists("figures.png"):
    count, gray, blurred, edges, result = count_figures(
        "figures.png", t1, t2
    )

    st.metric("Кількість знайдених фігур", count)

    tab1, tab2 = st.tabs(["Результат", "Етапи обробки"])

    with tab1:
        col1, col2 = st.columns(2)
        col1.image(cv2.cvtColor(cv2.imread("figures.png"), cv2.COLOR_BGR2RGB),
                   caption="Оригінал")
        col2.image(cv2.cvtColor(result, cv2.COLOR_BGR2RGB),
                   caption="Знайдені контури")

    with tab2:
        cols = st.columns(4)
        stages = [
            ("Відтінки сірого", gray),
            ("Розмиття Гауса", blurred),
            ("Межі Canny", edges),
            ("Контури", cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        ]

        for col, (name, img) in zip(cols, stages):
            col.write(name)
            col.image(img)
else:
    st.error("Завантажте файл figures.png")
