import streamlit as st
import pandas as pd
import altair as alt
from sklearn.ensemble import RandomForestRegressor
import numpy as np
import io

# -----------------------------------------------------------
#                      HEADER DESIGN
# -----------------------------------------------------------
st.markdown(
    """
    <h1 style='text-align: center; color:#4F46E5;'>
        📦 Outil Intelligent d’Optimisation des Stocks
    </h1>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------
#                      NAVIGATION MENU
# -----------------------------------------------------------
st.sidebar.header("📁 Menu")
page = st.sidebar.radio(
    "Navigation",
    [
        "📈 Visualisation",           # (fusion Données + Visualisation + IA)
        "📅 Prévisions & besoins pièces"   # (NE PAS TOUCHER)
    ]
)

# -----------------------------------------------------------
#                      LOAD CSV FILES
# -----------------------------------------------------------
df = pd.read_csv(
    r"C:\Users\fatim\OneDrive\Desktop\donnees_stock_mensuelles_3_ans_separees_semicolon.csv",
    sep=";"
)

df_pieces = pd.read_csv(
    r"C:\Users\fatim\OneDrive\Desktop\stock_pieces.csv",
    sep=";"
)

df_pieces.columns = df_pieces.columns.str.strip()

# ===========================================================
#        ONGLET 1 — VISUALISATION (FUSION TOTALE)
# ===========================================================
if page == "📈 Visualisation":

    st.subheader("📊 Données brutes (avec filtre)")

    # ------- FILTRE DES DONNÉES -------
    choix = st.selectbox(
        "Afficher :",
        ["Toutes", "Robots standards", "Robots personnalisés"]
    )

    if choix == "Robots standards":
        st.dataframe(df[["date", "stock_robot_standards"]], use_container_width=True)
    elif choix == "Robots personnalisés":
        st.dataframe(df[["date", "stock_robot_personnalises"]], use_container_width=True)
    else:
        st.dataframe(df, use_container_width=True)

    st.markdown("---")

    # ====================================================
    #              STATISTIQUES AVANCÉES
    # ====================================================
    st.markdown("### 📊 Statistiques avancées")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("📦 Standards — Moyenne", round(df["stock_robot_standards"].mean(), 2))
        st.metric("📦 Standards — Médiane", round(df["stock_robot_standards"].median(), 2))
        st.metric("📦 Standards — Écart-type", round(df["stock_robot_standards"].std(), 2))

    with col2:
        st.metric("🤖 Perso — Moyenne", round(df["stock_robot_personnalises"].mean(), 2))
        st.metric("🤖 Perso — Médiane", round(df["stock_robot_personnalises"].median(), 2))
        st.metric("🤖 Perso — Écart-type", round(df["stock_robot_personnalises"].std(), 2))

    st.markdown("---")

    # ====================================================
    #                 GRAPHES D'ÉVOLUTION
    # ====================================================
    st.markdown("### 📈 Évolution des stocks")

    chart_std = alt.Chart(df).mark_line(color="#4F46E5", strokeWidth=3).encode(
        x="date",
        y="stock_robot_standards",
        tooltip=["date", "stock_robot_standards"]
    ).properties(height=300)

    chart_perso = alt.Chart(df).mark_line(color="#10B981", strokeWidth=3).encode(
        x="date",
        y="stock_robot_personnalises",
        tooltip=["date", "stock_robot_personnalises"]
    ).properties(height=300)

    st.altair_chart(chart_std, use_container_width=True)
    st.altair_chart(chart_perso, use_container_width=True)

    st.markdown("---")

    # ====================================================
    #                 PRÉDICTION IA
    # ====================================================
    st.markdown("### 🤖 IA — Prédiction du mois prochain")

    X = np.arange(len(df)).reshape(-1, 1)

    # IA standards
    model_std = RandomForestRegressor(n_estimators=200, random_state=42)
    model_std.fit(X, df["stock_robot_standards"])
    pred_std = float(model_std.predict([[len(df)]])[0])

    # IA personnalisés
    model_perso = RandomForestRegressor(n_estimators=200, random_state=42)
    model_perso.fit(X, df["stock_robot_personnalises"])
    pred_perso = float(model_perso.predict([[len(df)]])[0])

    colA, colB = st.columns(2)
    colA.success(f"📦 Robots standards prévus : **{pred_std:.2f}**")
    colB.success(f"🤖 Robots personnalisés prévus : **{pred_perso:.2f}**")

    st.markdown("---")

    # ====================================================
    #        IA — PROJECTION SUR 6 MOIS
    # ====================================================
    st.markdown("### 🔮 Projection IA sur 6 mois")

    future_x = np.arange(len(df), len(df)+6).reshape(-1, 1)

    proj_std = model_std.predict(future_x)
    proj_perso = model_perso.predict(future_x)

    df_proj = pd.DataFrame({
        "mois": [f"M+{i}" for i in range(1, 7)],
        "standards": proj_std,
        "personnalises": proj_perso
    })

    st.dataframe(df_proj, use_container_width=True)

    st.markdown("---")

    # ====================================================
    #           DÉTECTION D’ANOMALIES
    # ====================================================
    st.markdown("### ⚠️ Anomalies détectées")

    anomalies_std = df[df["stock_robot_standards"] < (df["stock_robot_standards"].mean() - 2*df["stock_robot_standards"].std())]
    anomalies_perso = df[df["stock_robot_personnalises"] < (df["stock_robot_personnalises"].mean() - 2*df["stock_robot_personnalises"].std())]

    if anomalies_std.empty and anomalies_perso.empty:
        st.success("Aucune anomalie détectée ✔️")
    else:
        st.error("Anomalies détectées :")
        if not anomalies_std.empty:
            st.write("🔴 Robots standards :", anomalies_std)
        if not anomalies_perso.empty:
            st.write("🔴 Robots personnalisés :", anomalies_perso)

    st.markdown("---")

    # ====================================================
    #                ANALYSE DE CORRÉLATION
    # ====================================================
    st.markdown("### 🔗 Corrélation des deux stocks")

    corr = df["stock_robot_standards"].corr(df["stock_robot_personnalises"])

    if corr > 0.5:
        st.success(f"Corrélation forte : **{corr:.2f}** 📈")
    elif corr > 0.2:
        st.info(f"Corrélation moyenne : **{corr:.2f}** 🙂")
    else:
        st.warning(f"Corrélation faible : **{corr:.2f}** 📉")


# ===========================================================
#        ONGLET 2 — PREVISIONS & BESOINS PIECES
#        (INTERDIT DE MODIFIER — VERSION VALIDÉE)
# ===========================================================
elif page == "📅 Prévisions & besoins pièces":

    st.subheader("📅 Besoins en pièces — Calculés grâce aux prédictions IA")

    # ---- 1. PREDICTIONS IA ----
    X = np.arange(len(df)).reshape(-1, 1)

    model_std = RandomForestRegressor(n_estimators=200, random_state=42)
    model_std.fit(X, df["stock_robot_standards"])
    pred_std = float(model_std.predict([[len(df)]])[0])

    model_perso = RandomForestRegressor(n_estimators=200, random_state=42)
    model_perso.fit(X, df["stock_robot_personnalises"])
    pred_perso = float(model_perso.predict([[len(df)]])[0])

    st.info(f"📦 Robots standards prévus : **{pred_std:.2f}**")
    st.info(f"🤖 Robots personnalisés prévus : **{pred_perso:.2f}**")

    # ---- 2. CONSOMMATION ----
    conso_standard = {"visserie": 30, "moteur": 1, "capteur": 2, "module_personnalise": 0}
    conso_perso   = {"visserie": 40, "moteur": 1, "capteur": 3, "module_personnalise": 1}

    besoins = []

    for _, row in df_pieces.iterrows():
        piece = row["piece"]
        stock = row["stock_actuel"]

        besoin = 0
        if piece in conso_standard:
            besoin += pred_std * conso_standard[piece]
        if piece in conso_perso:
            besoin += pred_perso * conso_perso[piece]

        manque = max(0, besoin - stock)

        # Niveau d’alerte
        if manque > 0:
            niveau = "🔴 À commander"
        elif stock < (0.2 * besoin):
            niveau = "🟠 Stock faible"
        else:
            niveau = "🟢 OK"

        besoins.append({
            "piece": piece,
            "besoin_total": round(besoin, 2),
            "stock_actuel": stock,
            "à_commander": round(manque, 2),
            "alerte": niveau
        })

    df_besoins = pd.DataFrame(besoins)

    # == LIGNES BLEUES ==
    st.subheader("📘 Pièces à commander")

    df_commandes = df_besoins[df_besoins["à_commander"] > 0]

    if df_commandes.empty:
        st.success("👍 Aucune pièce à commander")
    else:
        for _, row in df_commandes.iterrows():
            st.markdown(f"""
            <div style="
                background:#E8F1FF;
                padding:15px;
                border-radius:10px;
                margin-bottom:10px;
                border-left:6px solid #3B82F6;
                font-size:17px;
            ">
                🔹 <b>{row['piece']}</b> → <b>{row['à_commander']} unités</b>
            </div>
            """, unsafe_allow_html=True)

    # == TABLEAU COLORE ==
    def color_rows(row):
        if "🔴" in row["alerte"]:
            return ['background-color: #FEE2E2'] * len(row)
        if "🟠" in row["alerte"]:
            return ['background-color: #FEF3C7'] * len(row)
        return ['background-color: #ECFDF5'] * len(row)

    st.subheader("📦 Tableau détaillé")
    st.dataframe(df_besoins.style.apply(color_rows, axis=1), use_container_width=True)

    st.subheader("📥 Export CSV")
    if not df_commandes.empty:
        csv_export = df_commandes.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Télécharger CSV",
            data=csv_export,
            file_name="pieces_a_commander.csv",
            mime="text/csv"
        )