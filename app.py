
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------

st.set_page_config(
    page_title="MICROTRACE",
    page_icon="🧬",
    layout="wide"
)

# ------------------------------------------
# DESIGN
# ------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #101820;
    color: #E8EDF2;
}

section[data-testid="stSidebar"] {
    background-color: #182630;
}

h1, h2, h3 {
    color: #7DD3FC;
}

div[data-testid="stMetric"] {
    background-color: #1D303D;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #345064;
}

.stButton > button {
    background-color: #0284C7;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 22px;
}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------
# HEADER
# ------------------------------------------

st.markdown("""
# 🧬 MICROTRACE

### AI-assisted bacterial response analysis

A computational research prototype for exploring
cell-response patterns using machine learning.
""")

st.divider()

# ------------------------------------------
# SAMPLE SELECTION
# ------------------------------------------

profiles = {
    "Escherichia coli": 120,
    "Staphylococcus aureus": 95,
    "Pseudomonas aeruginosa": 110
}

st.sidebar.header("Sample configuration")

selected_sample = st.sidebar.selectbox(
    "Choose a demo sample",
    list(profiles.keys())
)

cell_count = st.sidebar.slider(
    "Number of simulated cells",
    min_value=50,
    max_value=300,
    value=profiles[selected_sample]
)

st.sidebar.info(
    "Demo mode: all measurements are synthetic."
)

# ------------------------------------------
# MICROSCOPY IMAGE UPLOAD
# ------------------------------------------

st.divider()
st.subheader("Microscopy Image Explorer")

st.caption(
    "Upload a microscopy image to begin "
    "the image-processing workflow."
)

uploaded_image = st.file_uploader(
    "Choose a microscopy image",
    type=["png", "jpg", "jpeg", "tif", "tiff"]
)


if uploaded_image is not None:
    from PIL import Image
    import cv2

    image = Image.open(uploaded_image).convert("RGB")

    st.image(
        image,
        caption="Uploaded microscopy image",
        use_container_width=True
    )

    st.success("Image loaded successfully.")

    # ------------------------------------------
    # AUTOMATED CELL-LIKE OBJECT DETECTION
    # ------------------------------------------

    image_rgb = np.array(image)

    gray = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    _, binary_mask = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    detected_contours = []

    for contour in contours:
        area = cv2.contourArea(contour)

        x, y, width, height = cv2.boundingRect(contour)

        if area < 8 or area > 600:
            continue

        ratio = max(width, height) / max(
            min(width, height), 1
        )

        if ratio < 1.2:
            continue

        detected_contours.append(contour)

    outlined_image = image_rgb.copy()

    cv2.drawContours(
        outlined_image,
        detected_contours,
        -1,
        (56, 189, 248),
        2
    )

    st.divider()
    st.subheader("Image segmentation results")

    st.caption(
        "Cyan outlines indicate candidate cell-like objects "
        "detected by image processing."
    )

    st.image(
        outlined_image,
        caption="Detected object boundaries",
        use_container_width=True
    )

    st.metric(
        "Candidate objects detected",
        len(detected_contours)
    )
    
    # ------------------------------------------
    # OBJECT SHAPE MEASUREMENTS
    # ------------------------------------------

    measurement_rows = []

    for index, contour in enumerate(detected_contours, start=1):
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        x, y, width, height = cv2.boundingRect(contour)

        # Estimate the object's long and short dimensions
        rectangle = cv2.minAreaRect(contour)
        dimension_a, dimension_b = rectangle[1]

        length_px = max(dimension_a, dimension_b)
        width_px = min(dimension_a, dimension_b)

        aspect_ratio = (
            length_px / width_px
            if width_px > 0
            else 0
        )

        circularity = (
            4 * np.pi * area / (perimeter ** 2)
            if perimeter > 0
            else 0
        )

        measurement_rows.append({
            "Object": index,
            "Area (px²)": round(area, 2),
            "Length (px)": round(length_px, 2),
            "Width (px)": round(width_px, 2),
            "Aspect ratio": round(aspect_ratio, 2),
            "Circularity": round(circularity, 2)
        })

    st.subheader("Object measurements")

    if measurement_rows:
        measurements_df = pd.DataFrame(measurement_rows)

        st.dataframe(
            measurements_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Dimensions are in pixels because no microscope "
            "calibration has been provided."
        )
    else:
        st.warning(
            "No objects passed the current detection filters."
        )


    st.image(
        binary_mask,
        caption="Binary segmentation mask",
        use_container_width=True
    )

    st.info(
        "These are image-processing candidates, "
        "not confirmed bacterial cells or resistance predictions."
    )

else:
    st.info(
        "No image uploaded yet. "
        "You can still use the existing demo analysis."
    )

# ==========================================
# MICROTRACE — PRESET TIME-LAPSE SIMULATOR
# ==========================================

import io
import random
from PIL import Image, ImageDraw

st.divider()
st.header("Time-lapse Simulation Lab")

st.caption(
    "Explore schematic bacterial morphology and movement. "
    "This simulation is independent of uploaded-image analysis."
)

simulation_presets = {
    "Escherichia coli": {
        "shape": "short rods",
        "length": 18,
        "width": 8,
        "color": (56, 189, 248)
    },
    "Staphylococcus aureus": {
        "shape": "round cocci",
        "length": 12,
        "width": 12,
        "color": (167, 139, 250)
    },
    "Pseudomonas aeruginosa": {
        "shape": "long rods",
        "length": 27,
        "width": 7,
        "color": (45, 212, 191)
    }
}

simulation_species = st.selectbox(
    "Choose a morphology preset",
    list(simulation_presets.keys()),
    key="simulation_species"
)

simulation_duration = st.slider(
    "Simulation length (frames)",
    min_value=20,
    max_value=60,
    value=36,
    step=4
)

if st.button("Generate time-lapse", type="primary"):

    preset = simulation_presets[simulation_species]

    random.seed(24)
    np.random.seed(24)

    canvas_width = 720
    canvas_height = 400

    cell_count = 32
    maximum_cells = 58

    cells = []

    for i in range(cell_count):
        cells.append({
            "x": random.uniform(35, canvas_width - 35),
            "y": random.uniform(35, canvas_height - 35),
            "vx": random.uniform(-1.8, 1.8),
            "vy": random.uniform(-1.4, 1.4),
            "angle": random.uniform(0, 360),
            "trail": []
        })

    frames = []

    for frame_number in range(simulation_duration):

        frame = Image.new(
            "RGB",
            (canvas_width, canvas_height),
            "#101820"
        )

        draw = ImageDraw.Draw(frame)

        # Subtle microscopy-style background
        for dot in range(90):
            dx = random.randint(0, canvas_width - 1)
            dy = random.randint(0, canvas_height - 1)

            draw.point(
                (dx, dy),
                fill=(28, 48, 60)
            )

        # Move cells and draw their trails
        for cell in cells:

            cell["x"] += cell["vx"]
            cell["y"] += cell["vy"]
            cell["angle"] += random.uniform(-5, 5)

            # Bounce gently from field boundaries
            if cell["x"] < 20 or cell["x"] > canvas_width - 20:
                cell["vx"] *= -1

            if cell["y"] < 20 or cell["y"] > canvas_height - 20:
                cell["vy"] *= -1

            cell["x"] = max(
                20,
                min(canvas_width - 20, cell["x"])
            )

            cell["y"] = max(
                20,
                min(canvas_height - 20, cell["y"])
            )

            cell["trail"].append(
                (int(cell["x"]), int(cell["y"]))
            )

            cell["trail"] = cell["trail"][-7:]

            if len(cell["trail"]) > 1:
                draw.line(
                    cell["trail"],
                    fill=(35, 85, 105),
                    width=1
                )

            # Draw each cell on a small transparent layer
            cell_layer = Image.new(
                "RGBA",
                (40, 40),
                (0, 0, 0, 0)
            )

            cell_draw = ImageDraw.Draw(cell_layer)

            color = preset["color"]

            if preset["shape"] == "round cocci":

                cell_draw.ellipse(
                    (13, 13, 27, 27),
                    fill=color + (230,),
                    outline=(220, 240, 255, 220)
                )

            else:

                cell_draw.rounded_rectangle(
                    (
                        20 - preset["length"] // 2,
                        20 - preset["width"] // 2,
                        20 + preset["length"] // 2,
                        20 + preset["width"] // 2
                    ),
                    radius=preset["width"] // 2,
                    fill=color + (230,),
                    outline=(220, 240, 255, 220)
                )

            rotated_cell = cell_layer.rotate(
                cell["angle"],
                resample=Image.Resampling.BICUBIC
            )

            frame.paste(
                rotated_cell,
                (
                    int(cell["x"] - 20),
                    int(cell["y"] - 20)
                ),
                rotated_cell
            )

        # Illustrative division events
        if (
            frame_number > 0
            and frame_number % 9 == 0
            and len(cells) < maximum_cells
        ):

            parent = random.choice(cells)

            cells.append({
                "x": parent["x"] + random.uniform(-8, 8),
                "y": parent["y"] + random.uniform(-8, 8),
                "vx": -parent["vx"],
                "vy": -parent["vy"],
                "angle": parent["angle"],
                "trail": []
            })

        # Add a small frame label
        draw = ImageDraw.Draw(frame)

        draw.text(
            (18, 15),
            f"MICROTRACE | FRAME {frame_number + 1:02d}",
            fill="#7DD3FC"
        )

        draw.text(
            (18, canvas_height - 25),
            f"Illustrative population: {len(cells)}",
            fill="#9FB3C8"
        )

        frames.append(frame)

    # Export the animation as a GIF
    gif_buffer = io.BytesIO()

    frames[0].save(
        gif_buffer,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
        optimize=True
    )

    gif_bytes = gif_buffer.getvalue()

    st.subheader("Generated time-lapse")

    st.image(
        gif_bytes,
        caption=f"{simulation_species} — schematic simulation",
        use_container_width=True
    )

    st.download_button(
        "Download time-lapse GIF",
        data=gif_bytes,
        file_name="microtrace_time_lapse.gif",
        mime="image/gif"
    )

    st.success(
        "Time-lapse generated. "
        "This is a visual simulation, not experimental footage."
    )

# ------------------------------------------
# MODEL TRAINING FUNCTION
# ------------------------------------------

def train_model():

    rng = np.random.default_rng(42)

    size = 1500

    sizes = rng.normal(2.0, 0.3, size)
    responses = rng.normal(0.7, 0.2, size)

    labels = (responses > 0.85).astype(int)

    X = np.column_stack((sizes, responses))
    y = labels

    indices = rng.permutation(size)

    train_indices = indices[:1200]
    test_indices = indices[1200:]

    X_train = X[train_indices]
    y_train = y[train_indices]

    X_test = X[test_indices]
    y_test = y[test_indices]

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)

    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    weights = np.zeros(2)
    bias = 0.0
    learning_rate = 0.1

    for epoch in range(1000):

        scores = X_train @ weights + bias

        probabilities = 1 / (
            1 + np.exp(-np.clip(scores, -500, 500))
        )

        error = probabilities - y_train

        weights -= (
            learning_rate
            * (X_train.T @ error)
            / len(y_train)
        )

        bias -= learning_rate * error.mean()

    test_scores = X_test @ weights + bias

    test_probabilities = 1 / (
        1 + np.exp(-np.clip(test_scores, -500, 500))
    )

    predictions = (test_probabilities >= 0.5).astype(int)

    accuracy = np.mean(predictions == y_test) * 100

    return weights, bias, mean, std, accuracy


# ------------------------------------------
# ANALYSIS
# ------------------------------------------

if st.button("▶ Run Analysis", use_container_width=True):

    with st.spinner("Training model and analysing demo data..."):

        weights, bias, mean, std, accuracy = train_model()

        rng = np.random.default_rng(100 + cell_count)

        cell_sizes = rng.normal(
            2.0, 0.3, cell_count
        )

        cell_responses = rng.normal(
            0.7, 0.2, cell_count
        )

        sample_X = np.column_stack(
            (cell_sizes, cell_responses)
        )

        sample_X = (sample_X - mean) / std

        scores = sample_X @ weights + bias

        probabilities = 1 / (
            1 + np.exp(-np.clip(scores, -500, 500))
        )

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        higher_patterns = int(predictions.sum())

        other_patterns = (
            cell_count - higher_patterns
        )

        st.success("Analysis completed")

        # ----------------------------------
        # METRICS
        # ----------------------------------

        st.subheader("Analysis overview")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Model test accuracy",
            f"{accuracy:.2f}%"
        )

        col2.metric(
            "Cells represented",
            cell_count
        )

        col3.metric(
            "Higher-response patterns",
            higher_patterns
        )
        
        # ----------------------------------
        # SIMULATED MICROSCOPY FIELD
        # ----------------------------------

        import time
        from matplotlib.patches import Ellipse

        st.divider()
        st.subheader("Live cell-field visualization")

        st.caption(
            "Animated synthetic cell field — "
            "orange marks model-flagged higher-response patterns, "
            "not confirmed resistant bacteria."
        )

        # Keep the animation lightweight
        visual_count = min(cell_count, 90)

        rng_visual = np.random.default_rng(2026)

        x_positions = rng_visual.uniform(0, 10, visual_count)
        y_positions = rng_visual.uniform(0, 6, visual_count)

        x_speed = rng_visual.uniform(-0.035, 0.035, visual_count)
        y_speed = rng_visual.uniform(-0.025, 0.025, visual_count)

        # Use the model's existing predictions
        visual_labels = predictions[:visual_count]

        fig, ax = plt.subplots(figsize=(10, 5))

        fig.patch.set_facecolor("#101820")
        ax.set_facecolor("#101820")

        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.set_xticks([])
        ax.set_yticks([])

        ax.set_title(
            "MICROTRACE | Synthetic microscopy simulation",
            color="#7DD3FC",
            pad=15
        )

        for spine in ax.spines.values():
            spine.set_color("#345064")

        cells = []

        for i in range(visual_count):
            if visual_labels[i] == 1:
                cell_color = "#FBBF24"
            else:
                cell_color = "#38BDF8"

            cell = Ellipse(
                (x_positions[i], y_positions[i]),
                width=0.22,
                height=0.09,
                angle=rng_visual.uniform(0, 180),
                facecolor=cell_color,
                edgecolor="white",
                linewidth=0.35,
                alpha=0.9
            )

            ax.add_patch(cell)
            cells.append(cell)

        animation_area = st.empty()

        for frame in range(30):
            x_positions += x_speed
            y_positions += y_speed

            # Wrap cells around the field edges
            x_positions %= 10
            y_positions %= 6

            for i, cell in enumerate(cells):
                cell.center = (
                    x_positions[i],
                    y_positions[i]
                )

                cell.angle += 2

            animation_area.pyplot(
                fig,
                clear_figure=False
            )

            time.sleep(0.08)

        plt.close(fig)

        st.success(
            f"Visual scan complete — "
            f"{int(predictions.sum())} model-flagged "
            f"higher-response patterns in the full demo sample."
        )

        # ----------------------------------
        # VISUALIZATIONS
        # ----------------------------------

        st.divider()

        left, right = st.columns(2)

        with left:

            st.subheader("Response distribution")

            fig, ax = plt.subplots()

            ax.hist(
                cell_responses,
                bins=18,
                color="#38BDF8",
                edgecolor="#101820"
            )

            ax.set_xlabel("Illustrative response")
            ax.set_ylabel("Cell count")

            fig.patch.set_facecolor("#182630")
            ax.set_facecolor("#182630")

            ax.tick_params(colors="white")
            ax.xaxis.label.set_color("white")
            ax.yaxis.label.set_color("white")
            ax.title.set_color("white")

            st.pyplot(fig)
            plt.close(fig)

        with right:

            st.subheader("Predicted patterns")

            fig, ax = plt.subplots()

            ax.bar(
                ["Other pattern", "Higher-response"],
                [other_patterns, higher_patterns],
                color=["#64748B", "#38BDF8"]
            )

            ax.set_ylabel("Number of cells")

            fig.patch.set_facecolor("#182630")
            ax.set_facecolor("#182630")

            ax.tick_params(colors="white")
            ax.yaxis.label.set_color("white")

            st.pyplot(fig)
            plt.close(fig)

        # ----------------------------------
        # RESULTS TABLE
        # ----------------------------------

        st.divider()

        st.subheader("Cell-level results")

        results = pd.DataFrame({
            "Cell ID": np.arange(1, cell_count + 1),
            "Illustrative size": cell_sizes,
            "Illustrative response": cell_responses,
            "Model probability": probabilities,
            "Predicted pattern": predictions
        })

        st.dataframe(
            results.round(3),
            use_container_width=True
        )

        # ----------------------------------
        # DOWNLOAD
        # ----------------------------------

        csv_data = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download results as CSV",
            data=csv_data,
            file_name="microtrace_demo_results.csv",
            mime="text/csv"
        )

        # ----------------------------------
        # SCIENTIFIC DISCLAIMER
        # ----------------------------------

        st.warning("""
        **Prototype limitation**

        This demonstration uses synthetic measurements
        and artificial labels. The model learns an
        illustrative pattern, not real bacterial
        resistance or clinical behaviour.

        MICROTRACE is not a diagnostic tool.
        """)

else:

    st.info(
        "Choose a demo sample in the sidebar, "
        "then press Run Analysis to begin."
    )

# ------------------------------------------
# FOOTER
# ------------------------------------------

st.divider()

st.caption(
    "MICROTRACE | AI-assisted research prototype"
)
