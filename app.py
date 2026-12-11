"""Streamlit frontend entry point for PDF Q&A Copilot."""

import streamlit as st


def main() -> None:
    """Render the initial Streamlit application shell."""
    st.set_page_config(page_title="PDF Q&A Copilot", page_icon="📄", layout="centered")
    st.title("PDF Q&A Copilot")
    st.info(
        "Project skeleton initialized. Upload, indexing, and Q&A features will be "
        "added milestone by milestone."
    )


if __name__ == "__main__":
    main()
