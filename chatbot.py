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
            "Introduce beneficial insects — ladybirds, lacewings",
            "Use yellow sticky traps to monitor pest populations",
            "Interplant with pest-repelling plants (basil, marigold)",
            "Apply neem oil spray weekly as a deterrent",
            "Avoid over-fertilising with nitrogen (attracts pests)",
        ],
        "spread": "Pests spread rapidly — flying insects can infest an entire field within days. Early detection and isolation is critical.",
        "recovery_time": "Pest damage stops spreading within 24-48 hours of treatment. Leaf damage may remain visible for weeks but new growth will be healthy.",
    },
    "Healthy": {
        "maintenance": [
            "Continue current watering schedule",
            "Apply balanced fertiliser monthly during growing season",
            "Monitor weekly for early signs of stress",
            "Keep soil pH between 6.0-7.0",
            "Ensure good air circulation around plants",
        ],
        "tips": "Your plant looks healthy! Regular monitoring is key. Even healthy plants should be inspected weekly, especially after rain or extreme temperatures.",
    }
}

# ── Chatbot Response Engine ───────────────────────────────────────────────────

def get_chatbot_response(user_message: str, diagnosis: dict = None) -> str:
    """
    Generate a contextual response based on the user's question
    and the current plant diagnosis.
    """
    msg = user_message.lower().strip()
    stress = diagnosis.get("stress_type", "Healthy") if diagnosis else None
    severity = diagnosis.get("severity", "None") if diagnosis else None
    confidence = diagnosis.get("confidence", 0) if diagnosis else None
    knowledge = PLANT_KNOWLEDGE.get(stress, {})

    # ── Intent detection ──────────────────────────────────────────────
    # Greetings
    if any(w in msg for w in ["hello", "hi", "hey", "namaste", "vanakkam"]):
        if diagnosis:
            return (f"Hello! 👋 I'm your PhytoSense Plant Doctor. I can see your plant has been "
                    f"diagnosed with **{stress}** ({severity} severity). "
                    f"How can I help you today? You can ask me about causes, treatment, prevention, "
                    f"or how long recovery will take.")
        return ("Hello! 👋 I'm PhytoSense Plant Doctor. Upload a leaf image first and I'll diagnose "
                "your plant, then you can ask me anything about it!")

    # What is this / diagnosis questions
    if any(w in msg for w in ["what is", "what does", "explain", "tell me about", "what kind"]):
        if not diagnosis:
            return "Please upload a leaf image first so I can diagnose your plant! 🍃"
        if stress == "Healthy":
            return f"Great news! Your plant is **Healthy** with {confidence}% confidence. No stress detected. {knowledge.get('tips', '')}"
        return (f"Your plant has **{stress}** with **{severity}** severity and {confidence}% confidence.\n\n"
                f"This means the AI detected clear visual signs of {stress.lower()} on the leaf. "
                f"The Grad-CAM heatmap on your screen shows exactly which areas are affected.\n\n"
                f"The {severity.lower()} severity means {'immediate action is required' if severity == 'Severe' else 'you should treat this soon' if severity == 'Moderate' else 'early treatment will prevent worsening'}.")

    # Cause questions
    if any(w in msg for w in ["cause", "why", "reason", "how did", "what caused"]):
        if not stress or stress == "Healthy":
            return "Your plant is healthy, so no stress causes to report! Keep up the good care. 🌱"
        causes = knowledge.get("causes", [])
        response = f"**Common causes of {stress}:**\n\n"
        for i, c in enumerate(causes, 1):
            response += f"{i}. {c}\n"
        response += f"\nGiven your plant's condition ({severity} severity), the most likely cause is {causes[0].lower()} — but a physical inspection would confirm this."
        return response

    # Treatment / cure questions
    if any(w in msg for w in ["treat", "cure", "fix", "help", "medicine", "what should i do", "how to fix", "solution"]):
        if not diagnosis:
            return "Please upload a leaf image first! 🍃"
        if stress == "Healthy":
            return "Your plant is healthy — no treatment needed! Just maintain your current care routine. 🌿"
        treatments = diagnosis.get("treatments", TREATMENT_DB.get(stress, []))
        response = f"**Treatment plan for {stress} ({severity} severity):**\n\n"
        for t in treatments:
            if isinstance(t, dict):
                urgency = t.get("urgency", "Medium")
                response += f"🔴 **[{urgency}]** {t['title']}\n{t['description']}\n\n"
            else:
                response += f"• {t[0]}: {t[1]}\n"
        return response

    # Prevention questions
    if any(w in msg for w in ["prevent", "avoid", "stop", "future", "again", "recur"]):
        if not stress or stress == "Healthy":
            tips = knowledge.get("maintenance", [])
            response = "**Maintenance tips to keep your plant healthy:**\n\n"
            for t in tips:
                response += f"✅ {t}\n"
            return response
        prevention = knowledge.get("prevention", [])
        response = f"**How to prevent {stress} in future:**\n\n"
        for p in prevention:
            response += f"✅ {p}\n"
        return response

    # Spread questions
    if any(w in msg for w in ["spread", "contagious", "infect", "other plant", "neighbor"]):
        if not stress or stress == "Healthy":
            return "Your plant is healthy — no risk of spreading anything! 🌿"
        spread_info = knowledge.get("spread", "")
        return f"**Will it spread?**\n\n{spread_info}\n\n**Tip:** {'Isolate infected plants immediately to protect others!' if 'spread' in spread_info.lower() else 'You can keep plants together safely.'}"

    # Recovery time
    if any(w in msg for w in ["how long", "recover", "time", "days", "weeks", "when"]):
        if not stress or stress == "Healthy":
            return "Your plant is already healthy — no recovery needed! 🌱"
        recovery = knowledge.get("recovery_time", "Recovery time depends on severity and treatment consistency.")
        return f"**Expected recovery time:**\n\n{recovery}\n\n⚠️ Note: Recovery depends on how quickly and consistently you apply treatment. {severity} severity cases may take longer."

    # Severity questions
    if any(w in msg for w in ["severe", "serious", "bad", "dangerous", "critical", "how bad"]):
        if not diagnosis:
            return "Please upload a leaf image first! 🍃"
        severity_advice = {
            "None": "Your plant is completely healthy! 🌿 No action needed.",
            "Mild": f"**Mild {stress}** — Early stage. Act now to prevent worsening. Simple home remedies may be sufficient.",
            "Moderate": f"**Moderate {stress}** — Significant infection present. Start treatment immediately. Commercial fungicide/pesticide recommended.",
            "Severe": f"**Severe {stress}** — ⚠️ Critical condition! Immediate professional-grade treatment required. Isolate the plant to prevent spread.",
        }
        return severity_advice.get(severity, "Unable to assess severity.")

    # Water / irrigation questions
    if any(w in msg for w in ["water", "irrigat", "how much", "when to water"]):
        general = {
            "Leaf Disease": "Reduce watering frequency. Water at soil level only — never on leaves. Morning watering is best so leaves dry during the day.",
            "Drought Stress": "Water deeply and immediately! Aim for 2-3cm soil moisture depth. Water every 2-3 days until recovered, then maintain regular schedule.",
            "Nutrient Deficiency": "Maintain consistent watering — irregular watering affects nutrient uptake. Water when top 2cm of soil feels dry.",
            "Pest Damage": "Normal watering is fine. Slightly water-stressed plants attract more pests, so maintain consistent moisture.",
            "Healthy": "Continue your current watering schedule. A general rule: water when the top 2-3cm of soil feels dry.",
        }
        return f"**Watering advice for your plant:**\n\n{general.get(stress, 'Maintain consistent soil moisture. Water when the top 2cm of soil feels dry.')}"

    # Fertiliser questions
    if any(w in msg for w in ["fertiliz", "fertilis", "npk", "compost", "feed", "nutrient"]):
        general = {
            "Leaf Disease": "Avoid heavy nitrogen fertilisation — it promotes lush growth that diseases love. Use balanced NPK (equal parts) or potassium-heavy mix to boost immunity.",
            "Drought Stress": "Hold off on fertilising until the plant recovers from drought. Then apply a balanced fertiliser with added potassium for stress resistance.",
            "Nutrient Deficiency": "Start with a complete soil test first. Apply a balanced NPK foliar spray (20-20-20) weekly while results are pending. Adjust based on test results.",
            "Pest Damage": "Reduce nitrogen fertiliser — high nitrogen attracts aphids and other pests. Use balanced fertiliser with added silica to strengthen cell walls.",
            "Healthy": "Apply balanced NPK fertiliser monthly during growing season. Supplement with compost for micronutrients.",
        }
        return f"**Fertilisation advice:**\n\n{general.get(stress, 'Use a balanced NPK fertiliser and maintain soil health with regular compost additions.')}"

    # General farming tips
    if any(w in msg for w in ["tip", "advice", "suggest", "recommend", "best practice"]):
        return ("**PhytoSense Top Farming Tips:**\n\n"
                "1. 📸 Scan your plants weekly — catch stress early\n"
                "2. 🌡️ Monitor temperature and humidity daily\n"
                "3. 🪱 Healthy soil = healthy plants — add compost monthly\n"
                "4. 💧 Drip irrigation saves 30-50% water vs overhead\n"
                "5. 🐞 Introduce beneficial insects for natural pest control\n"
                "6. 📊 Use the progression timeline to track recovery\n"
                "7. 🌿 Rotate crops each season to break disease cycles\n\n"
                "Upload a leaf photo anytime for instant AI diagnosis!")

    # Thank you
    if any(w in msg for w in ["thank", "thanks", "great", "good", "helpful", "nice"]):
        return "You're welcome! 🌿 Remember to scan your plant again in a few days to track recovery. I'm always here if you have more questions!"

    # Default fallback
    if diagnosis and stress != "Healthy":
        return (f"I can help you with your **{stress}** ({severity} severity). Try asking me:\n\n"
                f"• 'What caused this?'\n"
                f"• 'How do I treat it?'\n"
                f"• 'How long to recover?'\n"
                f"• 'Will it spread to other plants?'\n"
                f"• 'How do I prevent this in future?'\n"
                f"• 'How should I water my plant?'")

    return ("I'm your PhytoSense Plant Doctor! 🌿 I can help with:\n\n"
            "• Diagnosing plant stress (upload a photo!)\n"
            "• Treatment and cure advice\n"
            "• Prevention tips\n"
            "• Watering and fertilising guidance\n"
            "• Recovery time estimates\n\n"
            "Upload a leaf image first, then ask me anything!")
