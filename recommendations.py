"""Agricultural recommendations for each drought-risk class."""


def generate_recommendations(risk) -> dict:
    """Return recommended crops and actions for a drought-risk label."""
    risk = str(risk).lower()

    if "severe" in risk:
        return {
            "Recommended_Crops": "Drought-tolerant crops such as sorghum and millet",
            "Recommended_Actions": (
                "Prioritize water conservation, soil moisture protection, "
                "and local agricultural extension support."
            ),
        }
    if "moderate" in risk:
        return {
            "Recommended_Crops": "Sorghum, millet, and other locally suitable crops",
            "Recommended_Actions": (
                "Use water-efficient irrigation, mulching, and timely planting."
            ),
        }
    return {
        "Recommended_Crops": "Select crops suitable for the local agro-ecological zone",
        "Recommended_Actions": (
            "Maintain soil conservation, monitor rainfall, "
            "and follow recommended farming practices."
        ),
    }
