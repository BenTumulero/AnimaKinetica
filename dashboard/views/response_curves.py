"""Response curves of the kinetic model used by one batch."""

import streamlit as st


def render(model, batch_number: int) -> None:
    """Draw the response curves with the range one batch visited.

    Parameters
    ----------
    model : object
        Data backend selected in the sidebar.
    batch_number : int
        Batch to shade, starting at 1 (-).
    """
    data = model.simulation_data
    if data is None or not hasattr(data, "plot_response_curves"):
        st.info("Response curves need the kinetic model, which an Excel export "
                "does not contain. Load a SimulationData pickle instead.")
        return
    try:
        figure = data.plot_response_curves(batch_number)
    except (AttributeError, KeyError, ValueError) as error:
        st.info(f"Response curves are not available for this result: {error}")
        return
    st.plotly_chart(figure, width="stretch")
