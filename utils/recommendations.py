
RECOMMENDATIONS = {

    "Healthy": [
        "Monitor the plant regularly.",
        "Maintain suitable watering conditions.",
        "Ensure adequate sunlight and airflow."
    ],

    "Early Blight": [
        "Avoid overhead watering.",
        "Monitor lower leaves for spreading spots.",
        "Keep the surrounding area free of infected debris.",
        "Consult an agricultural expert."
    ],

    "Late Blight": [
        "Inspect nearby plants promptly.",
        "Avoid keeping leaves wet for long periods.",
        "Seek agricultural expert advice promptly."
    ],

    "Septoria Leaf Spot": [
        "Improve airflow around the plant.",
        "Avoid splashing water onto leaves.",
        "Monitor nearby leaves for new spots.",
        "Consult an agricultural expert."
    ]
}


def get_recommendations(disease):

    return RECOMMENDATIONS.get(
        disease,
        ["Consult an agricultural expert."]
    )
