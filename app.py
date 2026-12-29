import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Paths relative to this script
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
PLOTS_DIR = BASE_DIR / "plots"
MODEL_PATH = MODEL_DIR / "sleep_disorder_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

OPTIONAL_OCCUPATION_LABEL = "Prefer not to say / Other (optional)"

VITALS_UNKNOWN = "I don't know them (use typical healthy defaults)"
VITALS_ESTIMATE = "Roughly pick based on what I've heard from a doctor"
VITALS_EXACT = "Yes, I measured them (watch / cuff / clinic)"

BP_PRESETS = {
    "Low / Very healthy (~115/75 mmHg)": (115, 75),
    "Normal (~120/80 mmHg)": (120, 80),
    "Slightly elevated (~128/82 mmHg)": (128, 82),
    "High / Hypertension (~138/90 mmHg)": (138, 90),
}

HR_PRESETS = {
    "Low / Athletic (~60 bpm)": 60,
    "Typical adult (~70 bpm)": 70,
    "Slightly fast (~80 bpm)": 80,
    "Fast (~90 bpm)": 90,
}

HEALTHY_TARGETS = [
    ("Sleep duration", "7–9 hours / night for most adults"),
    ("Blood pressure", "Under 120 / 80 mmHg"),
    ("Resting heart rate", "60–100 bpm (often ~65–80 bpm)"),
    ("Physical activity", "30+ min / day (≈150+ min / week moderate)"),
    ("Daily steps", "7,000–10,000 steps / day is a great target"),
    ("Schedule", "Same bedtime and wake-up time (even weekends)"),
]

CONDITION_GUIDES = {
    "None": {
        "headline": "Closest to the **No Sleep Disorder** group",
        "summary": (
            "Your inputs match patterns typical of people without a diagnosed sleep "
            "disorder in the dataset. Focus on keeping these habits in the healthy zone."
        ),
        "causes": [
            "Even without a sleep disorder, poor sleep can creep in from high stress, "
            "irregular bedtimes, late caffeine, or too much screen time before bed."
        ],
        "actions": [
            "Keep a consistent wake-up time and aim for **7–9 hours** of sleep nightly.",
            "Stay active (**30+ min/day** or **7,000–10,000 steps/day**) and get morning daylight.",
            "Avoid caffeine 6–8 hours before bed and keep your bedroom cool, dark, and quiet.",
            "Check your blood pressure periodically (free pharmacy kiosks work well if you don't own a cuff).",
        ],
        "when_to_see_doctor": (
            "See a doctor if you ever develop loud snoring, gasping at night, or "
            "daytime exhaustion that lasts more than a few weeks."
        ),
    },
    "Insomnia": {
        "headline": "Closest to the **Insomnia** group",
        "summary": (
            "Your inputs look closer to profiles associated with insomnia (difficulty "
            "falling asleep, staying asleep, or waking up unrefreshed)."
        ),
        "causes": [
            "**Stress and anxiety** (racing thoughts, work/school pressure, big life changes).",
            "**Daily habits** (irregular sleep schedule, naps, late caffeine, alcohol, bright screens in bed).",
            "**Mental health conditions** (such as depression or chronic anxiety).",
            "**Medical issues or medications** (chronic pain, reflux, asthma, stimulants, some antidepressants).",
        ],
        "actions": [
            "**CBT-I (Cognitive Behavioral Therapy for Insomnia)** is the #1 recommended "
            "first-line treatment — more effective long-term than sleeping pills.",
            "**Anchor your wake-up time** every morning (even weekends) to rebuild sleep drive.",
            "**20-minute rule:** if you can't sleep after ~20 minutes, leave the bed, do something "
            "calm in dim light (no phone), and return only when sleepy.",
            "**Wind down for 30–60 min** before bed and avoid caffeine 6–8 hours beforehand.",
            "Avoid using alcohol as a sleep aid — it fragments deep sleep later in the night.",
        ],
        "when_to_see_doctor": (
            "Talk to a doctor if insomnia happens **3+ nights a week for over 3 weeks**, "
            "or interferes with daily focus, mood, or safety. Ask before starting sleep medications."
        ),
    },
    "Sleep Apnea": {
        "headline": "Closest to the **Sleep Apnea** group",
        "summary": (
            "Your inputs look closer to profiles associated with sleep apnea (repeated "
            "brief pauses in breathing during sleep, often alongside higher blood pressure or BMI)."
        ),
        "causes": [
            "**Obstructive Sleep Apnea (OSA):** a blocked or narrowed upper airway during sleep "
            "(common factors include throat/jaw anatomy, excess weight, nasal congestion, or "
            "relaxed throat muscles from alcohol/sedatives).",
            "**Central Sleep Apnea (CSA):** the brain temporarily fails to send proper breathing "
            "signals to the muscles that control breathing (can be linked to heart conditions, "
            "neurological issues, or certain medications like opioids).",
            "**Mixed / complex sleep apnea:** a combination of both obstructive and central events.",
        ],
        "actions": [
            "**Get evaluated — lifestyle tips alone cannot cure moderate/severe sleep apnea.** "
            "A doctor can order a simple home sleep test or overnight sleep study.",
            "**CPAP therapy** (gentle air pressure via a mask) is the gold-standard treatment "
            "that keeps the airway open overnight.",
            "**Other medical options:** custom dental/oral appliances (for mild–moderate OSA), "
            "positional therapy, treating nasal allergies, or surgical/implant options when appropriate.",
            "**Helpful daily habits alongside care:** sleep on your side instead of your back, "
            "avoid alcohol and heavy sedatives close to bedtime, and manage weight/blood pressure if elevated.",
        ],
        "when_to_see_doctor": (
            "See a doctor promptly if someone notices you **stop breathing, choke, or gasp** "
            "during sleep, or if you have **loud snoring + heavy daytime sleepiness** or high blood pressure."
        ),
    },
}


@st.cache_resource
def load_model_and_metadata():
    """Load the saved sklearn Pipeline and metadata JSON once per session."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error(
            "Model files not found. Run `python archive/train_model.py` first "
            "to train and save the model."
        )
        st.stop()

    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return pipeline, metadata


def classify_bp(systolic: int, diastolic: int) -> tuple[str, str]:
    """Return a plain-English blood pressure category and Streamlit status level."""
    if systolic >= 140 or diastolic >= 90:
        return "High (Stage 2: ≥140 or ≥90 mmHg)", "error"
    if systolic >= 130 or diastolic >= 80:
        return "High (Stage 1: 130–139 or 80–89 mmHg)", "warning"
    if systolic >= 120 and diastolic < 80:
        return "Elevated (120–129 and <80 mmHg)", "info"
    return "Normal (<120 and <80 mmHg)", "success"


def classify_hr(heart_rate: int) -> tuple[str, str]:
    """Return a plain-English resting heart rate category."""
    if heart_rate < 60:
        return "Below 60 bpm (can be normal if very athletic; check if dizzy)", "info"
    if heart_rate <= 100:
        return "Normal adult resting range (60–100 bpm)", "success"
    return "Above 100 bpm (high resting heart rate — consider checking with a doctor)", "warning"


def build_input_row(
    gender: str,
    occupation_choice: str,
    bmi_category: str,
    age: int,
    sleep_duration: float,
    quality_of_sleep: int,
    physical_activity_level: int,
    stress_level: int,
    systolic_bp: int,
    diastolic_bp: int,
    heart_rate: int,
    daily_steps: int,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Build a single-row DataFrame matching the training pipeline schema."""
    occupation_value = (
        "Unknown"
        if occupation_choice == OPTIONAL_OCCUPATION_LABEL
        else occupation_choice
    )
    row = {
        "gender": gender,
        "occupation": occupation_value,
        "bmi_category": bmi_category,
        "age": int(age),
        "sleep_duration": float(sleep_duration),
        "quality_of_sleep": int(quality_of_sleep),
        "physical_activity_level": int(physical_activity_level),
        "stress_level": int(stress_level),
        "systolic_bp": int(systolic_bp),
        "diastolic_bp": int(diastolic_bp),
        "heart_rate": int(heart_rate),
        "daily_steps": int(daily_steps),
    }
    return pd.DataFrame([row])[feature_cols]


def render_condition_guide(condition_key: str) -> None:
    """Render causes, practical management steps, and when to seek care."""
    guide = CONDITION_GUIDES[condition_key]
    st.markdown(f"#### Causes")
    for item in guide["causes"]:
        st.markdown(f"- {item}")
    st.markdown("#### What helps / common treatments")
    for item in guide["actions"]:
        st.markdown(f"- {item}")
    st.info(f"**When to see a doctor:** {guide['when_to_see_doctor']}")


def render_predictor_tab(pipeline, metadata) -> None:
    categories = metadata["feature_info"]["categories"]
    numeric = metadata["feature_info"]["numeric"]

    st.info(
        "**Educational demo only — not a medical diagnosis.** "
        "Trained on 132 deduplicated survey records. For persistent sleep problems, "
        "talk to a healthcare professional."
    )

    # --- 1. Profile ---
    st.subheader("1. Your Profile")
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", categories["gender"])
        age = st.number_input(
            "Age (years)",
            min_value=18,
            max_value=100,
            value=int(numeric["age"]["median"]),
            step=1,
        )
    with col2:
        bmi_category = st.selectbox(
            "BMI Category",
            categories["bmi_category"],
            help="Normal: 18.5–24.9 | Overweight: 25–29.9 | Obese: 30+",
        )
        occupation_options = [OPTIONAL_OCCUPATION_LABEL] + categories["occupation"]
        occupation_choice = st.selectbox(
            "Occupation (optional)",
            occupation_options,
            index=0,
            help="Leave on default to skip occupation so it does not bias the prediction.",
        )

    with st.expander("Not sure about your BMI Category? Quick calculator"):
        bcol1, bcol2 = st.columns(2)
        with bcol1:
            height_cm = st.number_input("Height (cm)", min_value=100, max_value=230, value=170)
        with bcol2:
            weight_kg = st.number_input("Weight (kg)", min_value=30, max_value=220, value=68)
        bmi_val = weight_kg / ((height_cm / 100) ** 2)
        if bmi_val < 25:
            suggested = "Normal"
        elif bmi_val < 30:
            suggested = "Overweight"
        else:
            suggested = "Obese"
        st.caption(
            f"Your BMI is **{bmi_val:.1f}** → closest dataset category: **{suggested}** "
            "(pick it in the dropdown above if you'd like)."
        )

    # --- 2. Sleep & Lifestyle ---
    st.subheader("2. Sleep & Lifestyle")
    col3, col4 = st.columns(2)
    with col3:
        sleep_duration = st.slider(
            "Sleep Duration (hours / night)",
            min_value=3.0,
            max_value=12.0,
            value=float(round(numeric["sleep_duration"]["median"], 1)),
            step=0.1,
            help="Healthy target for most adults: 7–9 hours / night.",
        )
        quality_of_sleep = st.slider(
            "Quality of Sleep (1 = very poor, 10 = great)",
            min_value=1,
            max_value=10,
            value=int(numeric["quality_of_sleep"]["median"]),
        )
        stress_level = st.slider(
            "Stress Level (1 = low, 10 = high)",
            min_value=1,
            max_value=10,
            value=int(numeric["stress_level"]["median"]),
        )
    with col4:
        physical_activity_level = st.slider(
            "Physical Activity (min / day)",
            min_value=0,
            max_value=180,
            value=int(numeric["physical_activity_level"]["median"]),
            step=5,
            help="Healthy target: around 30+ minutes of moderate movement per day.",
        )
        daily_steps = st.number_input(
            "Daily Steps",
            min_value=0,
            max_value=50000,
            value=int(numeric["daily_steps"]["median"]),
            step=250,
            help="Check your phone's built-in Health / Google Fit app if you don't have a watch.",
        )

    # --- 3. Health Vitals (now beginner-friendly!) ---
    st.subheader("3. Health Vitals")
    st.caption(
        "No smartwatch or blood pressure cuff? That's totally okay — choose the first option "
        "below to use typical healthy defaults, or see how to check your pulse with two fingers."
    )

    vitals_mode = st.radio(
        "Do you know your blood pressure & resting heart rate?",
        [VITALS_UNKNOWN, VITALS_ESTIMATE, VITALS_EXACT],
        index=0,
    )

    if vitals_mode == VITALS_UNKNOWN:
        systolic_bp, diastolic_bp, heart_rate = 120, 80, 70
        st.caption(
            "Using typical adult healthy defaults: **120 / 80 mmHg** blood pressure and "
            "**70 bpm** resting heart rate. Because these aren't your real measurements, "
            "treat the prediction as a rough estimate."
        )
    elif vitals_mode == VITALS_ESTIMATE:
        ecol1, ecol2 = st.columns(2)
        with ecol1:
            bp_choice = st.selectbox("Typical blood pressure", list(BP_PRESETS.keys()), index=1)
            systolic_bp, diastolic_bp = BP_PRESETS[bp_choice]
        with ecol2:
            hr_choice = st.selectbox("Typical resting heart rate", list(HR_PRESETS.keys()), index=1)
            heart_rate = HR_PRESETS[hr_choice]
    else:
        col5, col6, col7 = st.columns(3)
        with col5:
            systolic_bp = st.number_input(
                "Systolic BP (top number)",
                min_value=80,
                max_value=220,
                value=120,
                step=1,
                help="Pressure when your heart beats. Healthy is under 120 mmHg.",
            )
        with col6:
            diastolic_bp = st.number_input(
                "Diastolic BP (bottom number)",
                min_value=45,
                max_value=140,
                value=80,
                step=1,
                help="Pressure when your heart relaxes between beats. Healthy is under 80 mmHg.",
            )
        with col7:
            heart_rate = st.number_input(
                "Resting Heart Rate (bpm)",
                min_value=40,
                max_value=150,
                value=70,
                step=1,
                help="Heart beats per minute while sitting calmly. Normal adult range: 60–100 bpm.",
            )

    with st.expander("How do I understand or measure these without a smartwatch?"):
        st.markdown(
            "- **Blood Pressure (e.g. `120 / 80`):** The **top number (Systolic)** is the pressure "
            "when your heart pumps blood out. The **bottom number (Diastolic)** is the pressure "
            "when your heart rests between beats. **Healthy target: under 120 / 80 mmHg.**\n"
            "  - *No device?* Many pharmacies, grocery stores, and clinics have free seated blood "
            "pressure kiosks you can use in 2 minutes.\n"
            "- **Resting Heart Rate (e.g. `70 bpm`):** How many times your heart beats in 1 minute "
            "while sitting quietly.\n"
            "  - *No watch?* Place **two fingers** (index & middle, not your thumb) gently on the "
            "thumb-side of your inner wrist or the side of your neck. Count beats for **30 seconds** "
            "and **multiply by 2** (e.g. 35 beats × 2 = 70 bpm). **Normal range: 60–100 bpm.**"
        )

    # Live plain-English vitals feedback when user enters/estimates numbers
    if systolic_bp > diastolic_bp and vitals_mode != VITALS_UNKNOWN:
        bp_label, _ = classify_bp(systolic_bp, diastolic_bp)
        hr_label, _ = classify_hr(heart_rate)
        st.caption(f"BP check (**{systolic_bp}/{diastolic_bp}**): {bp_label}  |  HR check (**{heart_rate} bpm**): {hr_label}")

    # --- 4. Optional Symptoms ---
    with st.expander("4. Symptoms you've experienced (optional — informational note only)"):
        st.caption(
            "The dataset doesn't include symptom questions, so these checkboxes "
            "do **not** change the model's prediction score — they only add tailored "
            "guidance below your result."
        )
        sym_trouble_falling = st.checkbox("Trouble falling asleep")
        sym_waking_night = st.checkbox("Waking up frequently during the night")
        sym_snoring = st.checkbox("Loud snoring or gasping / choking during sleep")
        sym_daytime_sleepy = st.checkbox("Feeling very tired or sleepy during the day")

    predict_clicked = st.button("Predict Sleep Disorder", type="primary", width="stretch")

    if predict_clicked:
        if systolic_bp <= diastolic_bp:
            st.error(
                "Systolic blood pressure (top number) must be higher than "
                "diastolic blood pressure (bottom number)."
            )
            return

        input_df = build_input_row(
            gender=gender,
            occupation_choice=occupation_choice,
            bmi_category=bmi_category,
            age=age,
            sleep_duration=sleep_duration,
            quality_of_sleep=quality_of_sleep,
            physical_activity_level=physical_activity_level,
            stress_level=stress_level,
            systolic_bp=systolic_bp,
            diastolic_bp=diastolic_bp,
            heart_rate=heart_rate,
            daily_steps=daily_steps,
            feature_cols=metadata["feature_cols"],
        )

        pred = pipeline.predict(input_df)[0]
        probs = pipeline.predict_proba(input_df)[0]
        classes = list(pipeline.classes_)
        prob_df = (
            pd.DataFrame({"Class": classes, "Probability": probs})
            .sort_values("Probability", ascending=False)
            .reset_index(drop=True)
        )

        st.divider()
        guide = CONDITION_GUIDES.get(pred, CONDITION_GUIDES["None"])
        st.subheader(f"Prediction: {pred}")
        st.markdown(guide["summary"])

        notes_meta = []
        if occupation_choice == OPTIONAL_OCCUPATION_LABEL:
            notes_meta.append("Occupation skipped (neutral weight)")
        if vitals_mode == VITALS_UNKNOWN:
            notes_meta.append("Vitals defaulted to 120/80 mmHg & 70 bpm")
        if notes_meta:
            st.caption(" • ".join(notes_meta))

        st.bar_chart(prob_df.set_index("Class")["Probability"])

        prob_display = prob_df.copy()
        prob_display["Probability"] = prob_display["Probability"].map(lambda p: f"{p:.1%}")
        st.dataframe(prob_display, hide_index=True, width="stretch")

        # Personal habit check vs healthy zone
        habit_tips = []
        if sleep_duration < 7.0:
            habit_tips.append(
                f"Your sleep duration (**{sleep_duration:.1f} hrs**) is below the healthy "
                "7–9 hr adult range."
            )
        if physical_activity_level < 30:
            habit_tips.append(
                f"Your physical activity (**{physical_activity_level} min/day**) is below the "
                "typical 30+ min/day target."
            )
        if daily_steps < 7000:
            habit_tips.append(
                f"Your daily steps (**{daily_steps:,}**) are below the 7,000–10,000/day healthy zone."
            )
        if stress_level >= 7:
            habit_tips.append(
                f"Your stress level (**{stress_level}/10**) is high — wind-down habits and "
                "stress management can noticeably improve sleep."
            )
        if vitals_mode != VITALS_UNKNOWN and (systolic_bp >= 130 or diastolic_bp >= 80):
            habit_tips.append(
                f"Your blood pressure (**{systolic_bp}/{diastolic_bp} mmHg**) is above the "
                "normal <120/80 zone — worth checking with a healthcare provider."
            )
        if habit_tips:
            st.markdown("#### Quick check vs. healthy zone")
            for tip in habit_tips:
                st.markdown(f"- {tip}")

        # Symptom checklist feedback
        symptom_notes = []
        if sym_snoring:
            symptom_notes.append(
                "Loud snoring or gasping during sleep is a strong warning sign of "
                "**sleep apnea** — worth bringing up with a doctor even if the model says None."
            )
        if sym_trouble_falling or sym_waking_night:
            symptom_notes.append(
                "Trouble falling asleep or frequent night awakenings are classic signs of "
                "**insomnia**."
            )
        if sym_daytime_sleepy:
            symptom_notes.append(
                "Ongoing daytime sleepiness can point to poor sleep habits, insomnia, or sleep apnea."
            )
        if symptom_notes:
            st.warning(
                "**Symptom notes (separate from model score):**\n- "
                + "\n- ".join(symptom_notes)
            )

        with st.expander(f"Causes & next steps for {pred}", expanded=True):
            render_condition_guide(pred if pred in CONDITION_GUIDES else "None")


def render_sleep_guide_tab() -> None:
    st.subheader("Healthy Zone Targets")
    st.dataframe(
        pd.DataFrame(HEALTHY_TARGETS, columns=["Metric", "Healthy Target"]),
        hide_index=True,
        width="stretch",
    )

    st.divider()
    st.subheader("Insomnia — Causes & Treatments")
    render_condition_guide("Insomnia")

    st.divider()
    st.subheader("Sleep Apnea — Causes & Treatments")
    render_condition_guide("Sleep Apnea")

    st.divider()
    st.subheader("Keeping Sleep Healthy (Prevention)")
    render_condition_guide("None")


def render_model_info_tab(metadata) -> None:
    metrics = metadata["test_metrics"]
    st.subheader("Model Summary")
    st.write(f"**Selected Model:** {metadata['selected_model']}")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Accuracy",
        f"{metrics['model_accuracy']:.1%}",
        f"{metrics['model_accuracy'] - metrics['baseline_accuracy']:+.1%} vs baseline",
    )
    if "model_precision_macro" in metrics:
        col2.metric(
            "Precision (Macro)",
            f"{metrics['model_precision_macro']:.3f}",
            f"{metrics['model_precision_macro'] - metrics['baseline_precision_macro']:+.3f} vs baseline",
        )
    if "model_recall_macro" in metrics:
        col3.metric(
            "Recall (Macro)",
            f"{metrics['model_recall_macro']:.3f}",
            f"{metrics['model_recall_macro'] - metrics['baseline_recall_macro']:+.3f} vs baseline",
        )
    col4.metric(
        "F1 Score (Macro)",
        f"{metrics['model_f1_macro']:.3f}",
        f"{metrics['model_f1_macro'] - metrics['baseline_f1_macro']:+.3f} vs baseline",
    )

    st.caption(
        f"Evaluated on a held-out test set of {metadata['split_sizes']['test']} rows "
        f"(total cleaned & deduplicated data: {metadata['dataset_rows']} rows). "
        "Baseline always predicts the most frequent class ('None')."
    )

    with st.expander("What do Accuracy, Precision, Recall, and F1 mean?"):
        st.markdown(
            "- **Accuracy:** % of all test cases predicted correctly.\n"
            "- **Precision:** When the model predicts a condition (e.g., *Sleep Apnea*), "
            "how often is it actually right? (Higher = fewer false alarms.)\n"
            "- **Recall:** Out of everyone who *actually* has a condition, how many did the "
            "model catch? (Higher = fewer missed cases.)\n"
            "- **F1 Score:** Balance between Precision and Recall — useful when classes are uneven."
        )

    if "per_class_test_metrics" in metadata:
        st.markdown("#### Per-class test performance")
        per_class_df = pd.DataFrame(metadata["per_class_test_metrics"]).rename(
            columns={
                "class": "Class",
                "precision": "Precision",
                "recall": "Recall",
                "f1_score": "F1 Score",
                "support": "Test Rows",
            }
        )
        st.dataframe(per_class_df, hide_index=True, width="stretch")

    st.markdown("#### Model comparison (5-fold CV on Train+Val)")
    st.dataframe(
        pd.DataFrame(metadata["cv_comparison"]),
        hide_index=True,
        width="stretch",
    )

    for filename, caption in [
        ("learning_and_validation_curves.png", "Learning curve & regularization validation curve"),
        ("confusion_matrices.png", "Validation & held-out test confusion matrices"),
        ("model_comparison.png", "Baseline vs candidate models"),
    ]:
        img_path = PLOTS_DIR / filename
        if img_path.exists():
            st.image(str(img_path), caption=caption, width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="Sleep Disorder Predictor",
        page_icon="😴",
        layout="centered",
    )

    pipeline, metadata = load_model_and_metadata()

    st.title("Sleep Disorder Predictor")
    st.caption(
        "Check lifestyle patterns, learn what healthy sleep looks like, and see "
        "causes and common treatments for insomnia and sleep apnea."
    )

    tab_predict, tab_guide, tab_model = st.tabs(
        ["😴 Predictor", "📘 Sleep Guide", "📊 Model Info"]
    )
    with tab_predict:
        render_predictor_tab(pipeline, metadata)
    with tab_guide:
        render_sleep_guide_tab()
    with tab_model:
        render_model_info_tab(metadata)


if __name__ == "__main__":
    main()
