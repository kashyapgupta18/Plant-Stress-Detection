"""
PhytoSense AI v2 — Plant Doctor Chatbot
Novel: Conversational AI that answers farmer questions about their
       specific diagnosed plant stress — no prior paper has this.
"""

from model import STRESS_CLASSES, TREATMENT_DB

# ── Knowledge Base ────────────────────────────────────────────────────────────

PLANT_KNOWLEDGE = {
    "Leaf Disease": {
        "causes": [
            "Fungal infections (most common — Alternaria, Septoria, Botrytis)",
            "Bacterial infections (Pseudomonas, Xanthomonas)",
            "Viral infections spread by insects like whitefly or aphids",
            "Poor air circulation and high humidity",
            "Overhead watering that keeps leaves wet",
        ],
        "prevention": [
            "Avoid overhead watering — water at soil level only",
            "Space plants adequately for good airflow",
            "Remove and destroy infected leaves immediately",
            "Apply preventive neem oil spray every 2 weeks",
            "Rotate crops each season to break disease cycles",
            "Use disease-resistant varieties when available",
        ],
        "spread": "Leaf diseases spread via water splash, wind, insects, and contaminated tools. They can spread rapidly in warm (20-30°C), humid (>80% RH) conditions.",
        "recovery_time": "With proper fungicide treatment, mild-moderate infections recover in 2-3 weeks. Severe cases may take 4-6 weeks.",
    },
    "Drought Stress": {
        "causes": [
            "Insufficient or irregular watering",
            "Sandy soil with poor water retention",
            "High temperatures and direct sunlight",
            "Root damage limiting water uptake",
            "Strong winds increasing transpiration",
