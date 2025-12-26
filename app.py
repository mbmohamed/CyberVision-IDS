"""
Dashboard Streamlit - IDS Intelligent
Enhanced with model results, perspectives, and tips
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json
from pathlib import Path
from src.models import RandomForestModel, XGBoostModel, IsolationForestModel, AutoencoderModel
from src.data import DataManager

st.set_page_config(
    page_title="IDS Intelligent Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
    }
    .alert-high { background-color: #ff4b4b; color: white; padding: 10px; border-radius: 5px; }
    .alert-medium { background-color: #ffa500; color: white; padding: 10px; border-radius: 5px; }
    .alert-low { background-color: #00cc00; color: white; padding: 10px; border-radius: 5px; }
    .tip-box { background-color: #e8f4f8; padding: 15px; border-radius: 10px; border-left: 4px solid #1f77b4; }
    .perspective-box { background-color: #fff3cd; padding: 15px; border-radius: 10px; border-left: 4px solid #ffc107; }
</style>
""", unsafe_allow_html=True)


def load_model(name):
    """Load a trained model"""
    models = {
        "XGBoost": XGBoostModel,
        "Random Forest": RandomForestModel,
        "Isolation Forest": IsolationForestModel,
        "Autoencoder": AutoencoderModel
    }
    if name not in models:
        return None
    model = models[name]()
    return model if model.load() else None


def load_results():
    """Load model results summary"""
    results_path = Path("models/results_summary.json")
    if results_path.exists():
        with open(results_path) as f:
            return json.load(f)
    return {}


def get_model_tips(model_name, results):
    """Get tips based on model performance"""
    tips = []
    
    if model_name in results:
        metrics = results[model_name]
        macro_f1 = metrics.get('Macro-F1', 0)
        
        if macro_f1 > 0.95:
            tips.append("✅ **Excellent performance!** Ce modèle détecte très bien les attaques.")
        elif macro_f1 > 0.80:
            tips.append("� **Bonne performance.** Le modèle est fiable pour la plupart des attaques.")
        elif macro_f1 > 0.60:
            tips.append("⚠️ **Performance moyenne.** Considérez l'ajout de données d'entraînement pour les classes minoritaires.")
        else:
            tips.append("🔴 **Performance faible.** Vérifiez les classes déséquilibrées et appliquez un suréchantillonnage (SMOTE).")
    
    # Model-specific tips
    if model_name == "XGBoost":
        tips.append("💡 XGBoost excelle sur les données tabulaires avec des patterns complexes.")
        tips.append("🔧 Ajustez `max_depth` et `learning_rate` pour optimiser le compromis biais-variance.")
    elif model_name == "Random Forest":
        tips.append("💡 Random Forest est robuste et interprétable grâce aux importances de features.")
        tips.append("🔧 Augmentez `n_estimators` à 500+ pour une meilleure stabilité.")
    elif model_name == "Isolation Forest":
        tips.append("💡 Isolation Forest détecte les anomalies sans labels - idéal pour les attaques inconnues.")
        tips.append("🔧 Ajustez `contamination` selon votre taux d'attaques attendu.")
    elif model_name == "Autoencoder":
        tips.append("💡 L'Autoencoder capture les patterns normaux et détecte les déviations.")
        tips.append("🔧 Entraînez uniquement sur le trafic BENIGN pour une meilleure détection d'anomalies.")
    
    return tips


def get_perspectives():
    """Get improvement perspectives"""
    return [
        {
            "title": "🎯 Amélioration de la Détection d'Attaques Rares",
            "description": "Les attaques comme SQL Injection ou XSS sont sous-représentées. Utilisez SMOTE/ADASYN pour le suréchantillonnage ou combinez avec des règles expertes.",
            "priority": "Haute"
        },
        {
            "title": "🔄 Mise à Jour Continue du Modèle",
            "description": "Les patterns d'attaque évoluent. Planifiez un réentraînement mensuel avec les nouvelles données de trafic.",
            "priority": "Moyenne"
        },
        {
            "title": "🏗️ Architecture Ensemble SOC",
            "description": "Combinez XGBoost (60%) + IsolationForest (20%) + Autoencoder (20%) pour une détection robuste des attaques connues ET inconnues.",
            "priority": "Haute"
        },
        {
            "title": "📊 Feature Engineering Avancé",
            "description": "Créez des features de ratio (pkt_rate, syn_ratio) et des agrégations temporelles (flux/minute par IP source).",
            "priority": "Moyenne"
        },
        {
            "title": "⚡ Optimisation Temps Réel",
            "description": "Pour le déploiement production, utilisez ONNX Runtime ou TensorRT pour des inférences < 1ms.",
            "priority": "Basse"
        }
    ]


# ============== MAIN APP ==============

st.title("🛡️ IDS Intelligent - Dashboard")
st.markdown("*Système de Détection d'Intrusions basé sur Machine Learning*")

# Sidebar
st.sidebar.header("⚙️ Configuration")
model_name = st.sidebar.selectbox(
    "Modèle de Détection",
    ["XGBoost", "Random Forest", "Isolation Forest", "Autoencoder"]
)
n_samples = st.sidebar.slider("Nombre de flux simulés", 50, 500, 100)
refresh_rate = st.sidebar.slider("Taux de rafraîchissement (s)", 1, 10, 5)

# Load model and results
model = load_model(model_name)
results = load_results()

# Model status
if model:
    st.sidebar.success(f"✅ {model_name} chargé")
else:
    st.sidebar.warning(f"⚠️ {model_name} non trouvé")
    st.sidebar.info("Lancez: `python train.py`")

# ============== METRICS ROW ==============
st.header("📊 Métriques en Temps Réel")

# Simulate traffic data
np.random.seed(int(pd.Timestamp.now().timestamp()) % 1000)
data = pd.DataFrame({
    'Timestamp': [pd.Timestamp.now() - pd.Timedelta(seconds=i*refresh_rate) for i in range(n_samples)],
    'Source IP': [f"192.168.1.{np.random.randint(1,255)}" for _ in range(n_samples)],
    'Dest IP': [f"10.0.0.{np.random.randint(1,50)}" for _ in range(n_samples)],
    'Dest Port': np.random.choice([80, 443, 22, 53, 8080, 3389], n_samples),
    'Protocol': np.random.choice(['TCP', 'UDP', 'ICMP'], n_samples, p=[0.7, 0.25, 0.05]),
    'Bytes': np.random.exponential(5000, n_samples).astype(int),
    'Packets': np.random.poisson(10, n_samples),
    'Score': np.random.beta(2, 5, n_samples)  # More realistic score distribution
})

# Classification (simulated)
thresholds = {'high': 0.8, 'medium': 0.5}
data['Status'] = data['Score'].apply(
    lambda x: 'Critique' if x > thresholds['high'] else ('Suspect' if x > thresholds['medium'] else 'Normal')
)
data['Attack Type'] = data.apply(
    lambda r: np.random.choice(['DDoS', 'PortScan', 'BruteForce', 'WebAttack']) if r['Status'] != 'Normal' else 'BENIGN',
    axis=1
)

# Metrics
col1, col2, col3, col4 = st.columns(4)
n_critical = len(data[data['Status'] == 'Critique'])
n_suspect = len(data[data['Status'] == 'Suspect'])
n_normal = len(data[data['Status'] == 'Normal'])

col1.metric("📈 Flux Total", n_samples)
col2.metric("🔴 Alertes Critiques", n_critical, delta=f"+{n_critical}" if n_critical > 0 else None, delta_color="inverse")
col3.metric("🟡 Flux Suspects", n_suspect)
col4.metric("🟢 Flux Normaux", n_normal)

# Threat level
threat_level = "🔴 ÉLEVÉ" if n_critical > 5 else ("🟡 MOYEN" if n_critical > 0 or n_suspect > 10 else "🟢 FAIBLE")
st.markdown(f"### Niveau de Menace Global: {threat_level}")

# ============== CHARTS ==============
st.header("📈 Visualisations")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Trafic Temps Réel")
    fig = px.line(data, x='Timestamp', y='Score', color='Status',
                  color_discrete_map={'Normal': 'green', 'Suspect': 'orange', 'Critique': 'red'})
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Distribution des Statuts")
    status_counts = data['Status'].value_counts()
    fig = px.pie(values=status_counts.values, names=status_counts.index,
                 color=status_counts.index,
                 color_discrete_map={'Normal': 'green', 'Suspect': 'orange', 'Critique': 'red'})
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Types d'Attaques Détectées")
    attack_counts = data[data['Status'] != 'Normal']['Attack Type'].value_counts()
    if len(attack_counts) > 0:
        fig = px.bar(x=attack_counts.index, y=attack_counts.values, 
                     labels={'x': 'Type', 'y': 'Count'})
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Aucune attaque détectée")

with col2:
    st.subheader("Top Ports Ciblés")
    port_counts = data['Dest Port'].value_counts().head(5)
    fig = px.bar(x=port_counts.index.astype(str), y=port_counts.values,
                 labels={'x': 'Port', 'y': 'Count'})
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

# ============== ALERTS TABLE ==============
st.header("🚨 Journal des Alertes")

alerts = data[data['Status'] != 'Normal'].sort_values('Score', ascending=False)
if len(alerts) > 0:
    st.dataframe(
        alerts[['Timestamp', 'Source IP', 'Dest IP', 'Dest Port', 'Attack Type', 'Status', 'Score']].head(20),
        use_container_width=True
    )
else:
    st.success("✅ Aucune alerte - Trafic normal")

# ============== MODEL PERFORMANCE ==============
st.header("📊 Performance du Modèle")

if results:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(f"Métriques: {model_name}")
        if model_name in results:
            metrics_df = pd.DataFrame([results[model_name]]).T
            metrics_df.columns = ['Valeur']
            metrics_df = metrics_df[metrics_df.index != 'Model']
            st.dataframe(metrics_df.style.format("{:.4f}"), use_container_width=True)
        else:
            st.info("Métriques non disponibles pour ce modèle")
    
    with col2:
        st.subheader("Comparaison des Modèles")
        # Create comparison chart
        model_names = list(results.keys())
        macro_f1_scores = [results[m].get('Macro-F1', 0) for m in model_names]
        
        fig = go.Figure(data=[
            go.Bar(x=model_names, y=macro_f1_scores, marker_color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'][:len(model_names)])
        ])
        fig.update_layout(
            yaxis_title="Macro-F1 Score",
            yaxis_range=[0, 1],
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Entraînez les modèles pour voir les métriques: `python train.py`")

# ============== TIPS SECTION ==============
st.header("💡 Conseils & Recommandations")

tips = get_model_tips(model_name, results)
for tip in tips:
    st.markdown(f"""<div class="tip-box">{tip}</div>""", unsafe_allow_html=True)
    st.write("")

# ============== PERSPECTIVES SECTION ==============
st.header("🔮 Perspectives d'Amélioration")

perspectives = get_perspectives()
for p in perspectives:
    priority_color = {'Haute': '🔴', 'Moyenne': '🟡', 'Basse': '🟢'}[p['priority']]
    with st.expander(f"{p['title']} {priority_color}"):
        st.write(p['description'])
        st.caption(f"Priorité: {p['priority']}")

# ============== FOOTER ==============
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: gray;">
    <p>IDS Intelligent - Système de Détection d'Intrusions | 
    Données: CICIDS2017 | 
    Modèles: XGBoost, RandomForest, IsolationForest, Autoencoder</p>
</div>
""", unsafe_allow_html=True)
