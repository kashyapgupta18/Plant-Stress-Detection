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
        ],
        "prevention": [
            "Install drip irrigation for consistent moisture",
            "Apply thick mulch layer (5-8cm) to retain soil moisture",
            "Water deeply but infrequently — encourages deep roots",
            "Add organic matter to improve soil water retention",
            "Use shade cloth (30-50%) during peak summer heat",
        ],
        "spread": "Drought stress does not spread — it affects individual plants or areas with poor irrigation. However, stressed plants become vulnerable to secondary pest and disease attacks.",
        "recovery_time": "With immediate deep watering, mild drought stress recovers in 3-5 days. Severe cases with wilting may take 1-2 weeks.",
    },
    "Nutrient Deficiency": {
        "causes": [
            "Incorrect soil pH locking out nutrients",
            "Depleted soil from over-cropping without amendment",
            "Waterlogged soil reducing nutrient uptake",
            "Applying single nutrients without balance",
            "Using chemical fertilisers that damage soil biology",
        ],
        "prevention": [
            "Test soil every 6 months — adjust pH to 6.0-6.5",
            "Apply balanced compost (NPK + micronutrients) regularly",
            "Use foliar sprays as fast-acting supplements",
            "Avoid over-watering which leaches nutrients",
            "Introduce mycorrhizal fungi to improve nutrient uptake",
        ],
        "spread": "Nutrient deficiency does not spread between plants. However, it weakens plants making them susceptible to diseases and pests.",
        "recovery_time": "Foliar feeding shows results in 5-7 days. Soil amendments take 2-4 weeks for full recovery.",
    },
    "Pest Damage": {
        "causes": [
            "Spider mites in hot, dry conditions",
            "Whitefly and aphids attracted to new growth",
            "Caterpillars and beetles feeding on leaves",
            "Root nematodes damaging underground systems",
            "Lack of natural predators in monoculture",
        ],
        "prevention": [
