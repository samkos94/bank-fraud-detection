import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json
import os

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Détection de Fraude Bancaire",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_data():
    train = pd.read_csv(os.path.join(DATA_DIR, 'train_enriched.csv'), parse_dates=['date'])
    eval_df = pd.read_csv(os.path.join(DATA_DIR, 'eval_enriched.csv'), parse_dates=['date'])
    fi = pd.read_csv(os.path.join(DATA_DIR, 'feature_importance.csv'))
    with open(os.path.join(DATA_DIR, 'metrics.json')) as f:
        metrics = json.load(f)
    return train, eval_df, fi, metrics

train, eval_df, fi, metrics = load_data()

with st.sidebar:
    st.title("🏦 Fraude Bancaire")
    st.markdown("---")
    page = st.radio("Navigation", [
        "📊 Vue d'ensemble",
        "🔍 Analyse des transactions",
        "📈 Performance du modèle",
        "🎯 Résultats de prédiction"
    ])
    st.markdown("---")
    st.caption(f"Train : 2016–2018 · {metrics['total_train']:,} transactions")
    st.caption(f"Évaluation : 2019 · {metrics['total_eval']:,} transactions")

# ─────────────────────────────────────────
# PAGE 1 : VUE D'ENSEMBLE
# ─────────────────────────────────────────
if page == "📊 Vue d'ensemble":
    st.title("🏦 Détection de Fraude Bancaire")
    st.caption("Hackathon · LightGBM")
    st.markdown("---")

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Transactions train", "210 000")
    col2.metric("Fraudes détectées", f"{metrics['total_fraud_train']:,}")
    col3.metric("Taux de fraude", f"{metrics['fraud_rate_train']*100:.2f}%")
    col4.metric("ROC-AUC", f"{metrics['auc']:.3f}")
    col5.metric("Fraudes prédites (eval)", f"{metrics['predicted_fraud_eval']:,}")

    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Répartition Fraude / Normal")
        pie_data = pd.DataFrame({
            'Statut': ['Normale', 'Frauduleuse'],
            'Count': [metrics['total_train'] - metrics['total_fraud_train'], metrics['total_fraud_train']]
        })
        fig = px.pie(pie_data, names='Statut', values='Count',
                     color_discrete_sequence=['#4299e1', '#e94560'], hole=0.5)
        fig.update_traces(textinfo='percent+label')
        fig.update_layout(margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.subheader("Volume de transactions par mois")
        train['month_year'] = train['date'].dt.to_period('M').astype(str)
        monthly = train.groupby('month_year').agg(
            total=('transaction_id', 'count'),
            fraudes=('label', 'sum')
        ).reset_index()
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=monthly['month_year'], y=monthly['total'], name='Transactions', marker_color='#4299e1', opacity=0.7))
        fig2.add_trace(go.Scatter(x=monthly['month_year'], y=monthly['fraudes']*100, name='Fraudes (×100)', line=dict(color='#e94560', width=2), yaxis='y2'))
        fig2.update_layout(yaxis2=dict(overlaying='y', side='right', showgrid=False), margin=dict(t=20, b=20), legend=dict(orientation='h', y=1.1))
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Top 10 catégories MCC (transactions frauduleuses)")
    fraud_by_mcc = train[train['label']==1].groupby('mcc_desc').size().reset_index(name='count').sort_values('count', ascending=True).tail(10)
    fig3 = px.bar(fraud_by_mcc, x='count', y='mcc_desc', orientation='h',
                  color='count', color_continuous_scale='Reds')
    fig3.update_layout(margin=dict(t=20, b=20), coloraxis_showscale=False)
    st.plotly_chart(fig3, use_container_width=True)

# ─────────────────────────────────────────
# PAGE 2 : ANALYSE DES TRANSACTIONS
# ─────────────────────────────────────────
elif page == "🔍 Analyse des transactions":
    st.title("🔍 Analyse des transactions")
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Distribution des montants (fraude vs normal)")
        sample_normal = train[train['label']==0].sample(2000, random_state=42)
        sample_fraud = train[train['label']==1]
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=sample_normal['amount'].clip(0, 1000), name='Normal', nbinsx=50, marker_color='#4299e1', opacity=0.6))
        fig.add_trace(go.Histogram(x=sample_fraud['amount'].clip(0, 1000), name='Fraude', nbinsx=50, marker_color='#e94560', opacity=0.8))
        fig.update_layout(barmode='overlay', margin=dict(t=20, b=20), xaxis_title='Montant ($)', yaxis_title='Fréquence')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Fraudes par heure de la journée")
        fraud_hour = train[train['label']==1].groupby('hour').size().reset_index(name='fraudes')
        total_hour = train.groupby('hour').size().reset_index(name='total')
        hour_df = fraud_hour.merge(total_hour, on='hour')
        hour_df['taux'] = hour_df['fraudes'] / hour_df['total'] * 100
        fig = px.bar(hour_df, x='hour', y='taux', color='taux', color_continuous_scale='RdYlGn_r',
                     labels={'hour': 'Heure', 'taux': 'Taux de fraude (%)'})
        fig.update_layout(margin=dict(t=20, b=20), coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Type de paiement")
        pay_fraud = train[train['label']==1].groupby('use_chip').size().reset_index(name='fraudes')
        pay_total = train.groupby('use_chip').size().reset_index(name='total')
        pay_df = pay_fraud.merge(pay_total, on='use_chip')
        pay_df['taux'] = pay_df['fraudes'] / pay_df['total'] * 100
        fig = px.bar(pay_df, x='use_chip', y='taux', color='use_chip',
                     color_discrete_sequence=['#e94560', '#4299e1', '#48bb78'],
                     labels={'use_chip': 'Type', 'taux': 'Taux de fraude (%)'})
        fig.update_layout(margin=dict(t=20, b=20), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.subheader("Fraudes par jour de la semaine")
        jours = ['Lundi', 'Mardi', 'Mercredi', 'Jeudi', 'Vendredi', 'Samedi', 'Dimanche']
        fraud_dow = train[train['label']==1].groupby('day_of_week').size().reset_index(name='fraudes')
        total_dow = train.groupby('day_of_week').size().reset_index(name='total')
        dow_df = fraud_dow.merge(total_dow, on='day_of_week')
        dow_df['taux'] = dow_df['fraudes'] / dow_df['total'] * 100
        dow_df['jour'] = dow_df['day_of_week'].map(lambda x: jours[x])
        fig = px.bar(dow_df, x='jour', y='taux', color='taux', color_continuous_scale='Oranges',
                     labels={'jour': 'Jour', 'taux': 'Taux de fraude (%)'})
        fig.update_layout(margin=dict(t=20, b=20), coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Fraudes selon les erreurs de transaction")
    error_cols = ['bad_pin', 'bad_cvv', 'bad_card_number', 'insufficient_balance', 'bad_expiration', 'bad_zipcode']
    error_labels = ['Bad PIN', 'Bad CVV', 'Mauvais numéro', 'Solde insuffisant', 'Expirée', 'Bad Zipcode']
    fraud_rates = []
    for col, label in zip(error_cols, error_labels):
        subset = train[train[col]==1]
        if len(subset) > 0:
            fraud_rates.append({'Erreur': label, 'Taux fraude (%)': subset['label'].mean() * 100})
    err_df = pd.DataFrame(fraud_rates).sort_values('Taux fraude (%)', ascending=False)
    fig = px.bar(err_df, x='Erreur', y='Taux fraude (%)', color='Taux fraude (%)',
                 color_continuous_scale='Reds', text='Taux fraude (%)')
    fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
    fig.update_layout(margin=dict(t=30, b=20), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────
# PAGE 3 : PERFORMANCE DU MODÈLE
# ─────────────────────────────────────────
elif page == "📈 Performance du modèle":
    st.title("📈 Performance du modèle")
    st.caption("LightGBM · Validation sur nouveaux clients (GroupShuffleSplit)")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("ROC-AUC", f"{metrics['auc']:.4f}")
    col2.metric("Précision", f"{metrics['precision']:.4f}")
    col3.metric("Recall", f"{metrics['recall']:.4f}")
    col4.metric("F1-Score", f"{metrics['f1']:.4f}")

    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Confusion Matrix (validation)")
        tp, fp, fn = metrics['tp'], metrics['fp'], metrics['fn']
        tn = int(metrics['total_train'] * 0.2) - tp - fp - fn
        cm = np.array([[tn, fp], [fn, tp]])
        fig = px.imshow(cm, text_auto=True, color_continuous_scale='Blues',
                        labels=dict(x='Prédit', y='Réel'),
                        x=['Normal', 'Fraude'], y=['Normal', 'Fraude'])
        fig.update_layout(margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.subheader("Top 15 variables importantes")
        top_fi = fi.head(15).sort_values('importance', ascending=True)
        fig = px.bar(top_fi, x='importance', y='feature', orientation='h',
                     color='importance', color_continuous_scale='Blues')
        fig.update_layout(margin=dict(t=20, b=20), coloraxis_showscale=False, yaxis_title='', xaxis_title='Importance')
        st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────
# PAGE 4 : RÉSULTATS DE PRÉDICTION
# ─────────────────────────────────────────
elif page == "🎯 Résultats de prédiction":
    st.title("🎯 Résultats de prédiction — Données d'évaluation")
    st.markdown("---")

    rate = metrics['predicted_fraud_eval'] / metrics['total_eval'] * 100
    col1, col2, col3 = st.columns(3)
    col1.metric("Transactions évaluées", f"{metrics['total_eval']:,}")
    col2.metric("Fraudes prédites", f"{metrics['predicted_fraud_eval']:,}")
    col3.metric("Taux de fraude prédit", f"{rate:.1f}%")

    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Distribution des probabilités de fraude")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=eval_df[eval_df['fraud_prediction']==0]['fraud_proba'],
                                   name='Prédit Normal', nbinsx=50, marker_color='#4299e1', opacity=0.7))
        fig.add_trace(go.Histogram(x=eval_df[eval_df['fraud_prediction']==1]['fraud_proba'],
                                   name='Prédit Fraude', nbinsx=50, marker_color='#e94560', opacity=0.8))
        fig.update_layout(barmode='overlay', margin=dict(t=20, b=20), xaxis_title='Probabilité de fraude', yaxis_title='Fréquence')
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.subheader("Fraudes prédites par mois (2019)")
        eval_df['month_year'] = eval_df['date'].dt.to_period('M').astype(str)
        monthly_eval = eval_df.groupby('month_year').agg(
            total=('transaction_id', 'count'),
            fraudes=('fraud_prediction', 'sum')
        ).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=monthly_eval['month_year'], y=monthly_eval['total'], name='Total', marker_color='#4299e1', opacity=0.5))
        fig.add_trace(go.Scatter(x=monthly_eval['month_year'], y=monthly_eval['fraudes'], name='Fraudes', line=dict(color='#e94560', width=3), mode='lines+markers', yaxis='y2'))
        fig.update_layout(yaxis2=dict(overlaying='y', side='right', showgrid=False), margin=dict(t=20, b=20), legend=dict(orientation='h', y=1.1))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Top 10 catégories MCC — transactions frauduleuses prédites")
    mcc_eval = eval_df[eval_df['fraud_prediction']==1].groupby('mcc_desc').size().reset_index(name='count').sort_values('count', ascending=False).head(10)
    fig = px.bar(mcc_eval, x='mcc_desc', y='count', color='count', color_continuous_scale='Reds',
                 labels={'mcc_desc': 'Catégorie MCC', 'count': 'Fraudes prédites'})
    fig.update_layout(margin=dict(t=20, b=20), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Fichier de soumission")
    submission = pd.read_csv(os.path.join(DATA_DIR, 'submission.csv'))
    st.dataframe(submission.head(20), use_container_width=True)

    col_dl, _ = st.columns([1, 3])
    with col_dl:
        csv_data = submission.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Télécharger submission.csv", csv_data, "submission.csv", "text/csv", use_container_width=True)
