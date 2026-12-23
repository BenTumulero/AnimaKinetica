"""Response curves of the kinetic model used by one batch."""

import streamlit as st

from animakinetica.analysis.kinetic_visualization import plot_model_response_curves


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
    # A simulation knows the inhibition models it ran with; the data alone does
    # not, and its curves are drawn with the default models.
    simulation = model.simulation_object
    has_kinetics = hasattr(simulation, "kinetic_model")
    if not has_kinetics and (data is None or not hasattr(data, "plot_response_curves")):
        st.info("Response curves need the kinetic model, which this result "
                "does not contain.")
        return
    try:
        figure = (plot_model_response_curves(simulation, batch_number) if has_kinetics
                  else data.plot_response_curves(batch_number))
    except (AttributeError, KeyError, ValueError) as error:
        st.info(f"Response curves are not available for this result: {error}")
        return
    st.plotly_chart(figure, width="stretch")
