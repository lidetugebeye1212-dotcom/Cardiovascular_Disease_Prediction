"""Streamlit application for cardiovascular disease prediction."""


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="Cardiovascular Disease Prediction", layout="wide")
    st.title("Cardiovascular Disease Prediction")
    st.info("Configure the application to load a trained model and collect patient inputs.")


if __name__ == "__main__":
    main()
