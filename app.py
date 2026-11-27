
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
