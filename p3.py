from pathlib import Path
import argparse

import cv2
import streamlit as st


IMAGE_PATH = Path(__file__).with_name("figures.png")


def count_figures(image_path="figures.png", threshold1=50, threshold2=150):
    """Підраховує зовнішні контури площею понад 50 пікселів."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(
            f"Не вдалося відкрити {image_path}. Переконайтеся, що figures.png "
            "лежить поруч із p3.py."
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, threshold1, threshold2)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = [contour for contour in contours if cv2.contourArea(contour) > 50]

    result = image.copy()
    cv2.drawContours(result, contours, -1, (0, 255, 0), 2)

    return len(contours), gray, blurred, edges, result


def run_streamlit():
    st.set_page_config(page_title="Підрахунок фігур", layout="wide")
    st.title("🔍 Computer Vision — підрахунок геометричних фігур")
    st.write("Виявлення контурів за допомогою детектора Canny та OpenCV.")

    threshold1 = st.sidebar.slider("Threshold 1", 0, 255, 50)
    threshold2 = st.sidebar.slider("Threshold 2", 0, 255, 150)

    try:
        count, gray, blurred, edges, result = count_figures(
            IMAGE_PATH, threshold1, threshold2
        )
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    st.metric("Кількість знайдених фігур", count)

    tab_result, tab_steps = st.tabs(["Результат", "Етапи обробки"])

    with tab_result:
        original = cv2.imread(str(IMAGE_PATH))
        col1, col2 = st.columns(2)
        col1.image(
            cv2.cvtColor(original, cv2.COLOR_BGR2RGB),
            caption="Оригінальне зображення",
            use_container_width=True,
        )
        col2.image(
            cv2.cvtColor(result, cv2.COLOR_BGR2RGB),
            caption="Знайдені зовнішні контури",
            use_container_width=True,
        )

    with tab_steps:
        cols = st.columns(4)
        stages = [
            ("Відтінки сірого", gray),
            ("Розмиття Гауса", blurred),
            ("Межі Canny", edges),
            ("Виділені контури", cv2.cvtColor(result, cv2.COLOR_BGR2RGB)),
        ]
        for col, (name, stage_image) in zip(cols, stages):
            col.write(name)
            col.image(stage_image, use_container_width=True)


def run_terminal():
    parser = argparse.ArgumentParser(description="Підрахунок геометричних фігур")
    parser.add_argument("--image", default=str(IMAGE_PATH), help="Шлях до figures.png")
    parser.add_argument("--threshold1", type=int, default=50)
    parser.add_argument("--threshold2", type=int, default=150)
    args = parser.parse_args()

    count, _, _, _, result = count_figures(
        args.image, args.threshold1, args.threshold2
    )
    print(f"Кількість знайдених фігур: {count}")
    output_path = Path("result.png")
    cv2.imwrite(str(output_path), result)
    print(f"Зображення з контурами збережено: {output_path.resolve()}")


if __name__ == "__main__":
    # Під час запуску через Streamlit (у тому числі Stlite) runtime вже активний.
    if st.runtime.exists():
        run_streamlit()
    else:
        run_terminal()
