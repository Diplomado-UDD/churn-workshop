"""Generar reporte de comparación: Predicciones basadas en reglas vs ML."""

import logging
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.lib.enums import TA_CENTER, TA_LEFT

from config import PREDICTIONS_DIR, RESULTS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configurar estilo
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


def load_predictions(rule_file: str = None, ml_file: str = None) -> pd.DataFrame:
    """Cargar predicciones basadas en reglas y ML."""
    logger.info("Cargando predicciones...")

    # Encontrar archivos más recientes si no se especifican
    if rule_file is None:
        rule_files = sorted(PREDICTIONS_DIR.glob("rule_based_predictions_*.csv"))
        if not rule_files:
            raise FileNotFoundError("No se encontraron predicciones basadas en reglas. Ejecutar: python rules_engine.py")
        rule_file = rule_files[-1]

    if ml_file is None:
        ml_files = sorted(PREDICTIONS_DIR.glob("churn_predictions_*.csv"))
        if not ml_files:
            raise FileNotFoundError("No se encontraron predicciones ML. Ejecutar: python predict.py")
        ml_file = ml_files[-1]

    logger.info(f"Basado en reglas: {rule_file.name}")
    logger.info(f"Basado en ML: {ml_file.name}")

    # Cargar predicciones
    rule_df = pd.read_csv(rule_file)
    ml_df = pd.read_csv(ml_file)

    # Fusionar por customer_id
    merged_df = rule_df.merge(
        ml_df[["customer_id", "predicted_churn", "churn_probability", "risk_tier"]],
        on="customer_id",
        suffixes=("_rule", "_ml")
    )

    logger.info(f"Cargados {len(merged_df)} clientes")

    return merged_df


def plot_agreement_analysis(df: pd.DataFrame, fig=None, axes=None) -> None:
    """Graficar concordancia entre predicciones basadas en reglas y ML."""
    if fig is None or axes is None:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    fig.suptitle("Predicciones Reglas vs ML: Análisis de Concordancia", fontsize=16, fontweight='bold')

    # 1. Matriz de confusión
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(df["rule_based_churn"], df["predicted_churn"])
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['ML: Sin Churn', 'ML: Churn'],
        yticklabels=['Regla: Sin Churn', 'Regla: Churn'],
        ax=axes[0, 0],
        cbar_kws={'label': 'Cantidad'}
    )
    axes[0, 0].set_title('Matriz de Confusión: Regla vs ML')
    axes[0, 0].set_ylabel('Predicción Basada en Reglas')
    axes[0, 0].set_xlabel('Predicción ML')

    # 2. Tasa de concordancia
    agreement = df["rule_based_churn"] == df["predicted_churn"]
    agreement_rate = agreement.mean()

    categories = ['Concuerdan', 'Discrepan']
    counts = [agreement.sum(), (~agreement).sum()]
    colors = ['#2ecc71', '#e74c3c']

    axes[0, 1].bar(categories, counts, color=colors, alpha=0.7, edgecolor='black')
    axes[0, 1].set_title(f'Concordancia General: {agreement_rate:.1%}')
    axes[0, 1].set_ylabel('Número de Clientes')
    for i, (cat, count) in enumerate(zip(categories, counts)):
        axes[0, 1].text(i, count + 10, f'{count}\n({count/len(df)*100:.1f}%)',
                       ha='center', va='bottom', fontweight='bold')

    # 3. Concordancia por probabilidad ML
    df['prob_bin'] = pd.cut(df['churn_probability'], bins=10)
    prob_agreement = df.groupby('prob_bin')['rule_based_churn'].apply(
        lambda x: (x == df.loc[x.index, 'predicted_churn']).mean()
    )

    bin_centers = [interval.mid for interval in prob_agreement.index]
    axes[1, 0].plot(bin_centers, prob_agreement.values, marker='o', linewidth=2, markersize=8)
    axes[1, 0].axhline(y=agreement_rate, color='r', linestyle='--', label=f'General: {agreement_rate:.1%}')
    axes[1, 0].set_title('Tasa de Concordancia por Probabilidad ML')
    axes[1, 0].set_xlabel('Probabilidad de Churn ML (centro del bin)')
    axes[1, 0].set_ylabel('Tasa de Concordancia')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Análisis de discrepancias
    disagreements = df[~agreement]
    if len(disagreements) > 0:
        rule_yes_ml_no = disagreements[disagreements["rule_based_churn"] == 1]
        rule_no_ml_yes = disagreements[disagreements["rule_based_churn"] == 0]

        disagree_cats = [
            f'Regla: Churn\nML: Sin Churn\n(n={len(rule_yes_ml_no)})',
            f'Regla: Sin Churn\nML: Churn\n(n={len(rule_no_ml_yes)})'
        ]
        disagree_counts = [len(rule_yes_ml_no), len(rule_no_ml_yes)]

        axes[1, 1].bar(disagree_cats, disagree_counts, color=['#f39c12', '#9b59b6'], alpha=0.7, edgecolor='black')
        axes[1, 1].set_title('Desglose de Discrepancias')
        axes[1, 1].set_ylabel('Número de Clientes')
        axes[1, 1].tick_params(axis='x', rotation=0)
    else:
        axes[1, 1].text(0.5, 0.5, '¡Sin Discrepancias!\n100% de Concordancia',
                       ha='center', va='center', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlim(0, 1)
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].axis('off')

    plt.tight_layout()


def plot_probability_distribution(df: pd.DataFrame, fig=None, axes=None) -> None:
    """Graficar distribución de probabilidad ML por predicción de regla."""
    if fig is None or axes is None:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    fig.suptitle("Distribución de Probabilidad ML por Predicción Basada en Reglas", fontsize=16, fontweight='bold')

    # 1. Histograma por predicción de regla
    rule_churn = df[df["rule_based_churn"] == 1]["churn_probability"]
    rule_no_churn = df[df["rule_based_churn"] == 0]["churn_probability"]

    axes[0, 0].hist(rule_churn, bins=30, alpha=0.7, label='Regla: Churn', color='red', edgecolor='black')
    axes[0, 0].hist(rule_no_churn, bins=30, alpha=0.7, label='Regla: Sin Churn', color='green', edgecolor='black')
    axes[0, 0].set_xlabel('Probabilidad de Churn ML')
    axes[0, 0].set_ylabel('Frecuencia')
    axes[0, 0].set_title('Distribución de Probabilidad por Predicción de Regla')
    axes[0, 0].legend()
    axes[0, 0].axvline(x=0.5, color='black', linestyle='--', alpha=0.5, label='Umbral')

    # 2. Box plot
    box_data = [rule_no_churn, rule_churn]
    box = axes[0, 1].boxplot(box_data, labels=['Regla: Sin Churn', 'Regla: Churn'],
                             patch_artist=True, widths=0.6)
    box['boxes'][0].set_facecolor('green')
    box['boxes'][0].set_alpha(0.7)
    box['boxes'][1].set_facecolor('red')
    box['boxes'][1].set_alpha(0.7)
    axes[0, 1].set_ylabel('Probabilidad de Churn ML')
    axes[0, 1].set_title('Distribución de Probabilidad (Box Plot)')
    axes[0, 1].grid(True, alpha=0.3, axis='y')

    # 3. Violin plot
    plot_df = pd.DataFrame({
        'Probabilidad': df['churn_probability'],
        'Predicción Regla': df['rule_based_churn'].map({0: 'Sin Churn', 1: 'Churn'})
    })
    sns.violinplot(data=plot_df, x='Predicción Regla', y='Probabilidad',
                   palette=['green', 'red'], alpha=0.7, ax=axes[1, 0])
    axes[1, 0].set_title('Distribución de Probabilidad (Violin Plot)')
    axes[1, 0].set_ylabel('Probabilidad de Churn ML')

    # 4. Distribución acumulativa
    sorted_churn = np.sort(rule_churn)
    sorted_no_churn = np.sort(rule_no_churn)
    cdf_churn = np.arange(1, len(sorted_churn) + 1) / len(sorted_churn)
    cdf_no_churn = np.arange(1, len(sorted_no_churn) + 1) / len(sorted_no_churn)

    axes[1, 1].plot(sorted_churn, cdf_churn, label='Regla: Churn', color='red', linewidth=2)
    axes[1, 1].plot(sorted_no_churn, cdf_no_churn, label='Regla: Sin Churn', color='green', linewidth=2)
    axes[1, 1].set_xlabel('Probabilidad de Churn ML')
    axes[1, 1].set_ylabel('Probabilidad Acumulativa')
    axes[1, 1].set_title('Función de Distribución Acumulativa')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()


def plot_feature_analysis(df: pd.DataFrame, fig=None, axes=None) -> None:
    """Graficar valores de características por tipo de predicción."""
    if fig is None or axes is None:
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    fig.suptitle("Análisis de Características por Concordancia de Predicción", fontsize=16, fontweight='bold')

    # Crear categorías de concordancia
    df['agreement'] = df['rule_based_churn'] == df['predicted_churn']
    df['category'] = 'Desconocido'
    df.loc[df['agreement'], 'category'] = 'Ambos Concuerdan'
    df.loc[~df['agreement'] & (df['rule_based_churn'] == 1), 'category'] = 'Regla: Churn, ML: No'
    df.loc[~df['agreement'] & (df['rule_based_churn'] == 0), 'category'] = 'Regla: No, ML: Churn'

    categories = df['category'].unique()
    colors = {'Ambos Concuerdan': '#2ecc71', 'Regla: Churn, ML: No': '#f39c12', 'Regla: No, ML: Churn': '#9b59b6'}

    # Características clave para analizar (solo usar columnas disponibles)
    all_features = [
        ('monthly_active_days', 'Días Activos Mensuales'),
        ('last_login_days_ago', 'Último Login (días atrás)'),
        ('sessions_per_month', 'Sesiones por Mes'),
        ('total_spent_clp', 'Gasto Total (CLP)'),
        ('support_tickets', 'Tickets de Soporte'),
        ('monthly_income_clp', 'Ingreso Mensual (CLP)')
    ]

    # Filtrar características disponibles
    features = [(f, t) for f, t in all_features if f in df.columns]

    for idx, (feature, title) in enumerate(features):
        if idx < 6:  # Solo graficar primeras 6 características
            ax = axes[idx // 3, idx % 3]

            for cat in categories:
                if cat != 'Desconocido':
                    data = df[df['category'] == cat][feature]
                    ax.hist(data, alpha=0.6, label=f'{cat} (n={len(data)})',
                           color=colors.get(cat, 'gray'), edgecolor='black', bins=20)

            ax.set_xlabel(title)
            ax.set_ylabel('Frecuencia')
            ax.set_title(title)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3, axis='y')

    # Ocultar subplots no utilizados
    for idx in range(len(features), 6):
        axes[idx // 3, idx % 3].axis('off')

    plt.tight_layout()


def plot_condition_analysis(df: pd.DataFrame, fig=None, axes=None) -> None:
    """Graficar análisis de condiciones de regla."""
    if fig is None or axes is None:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    fig.suptitle("Análisis de Condiciones de Regla", fontsize=16, fontweight='bold')

    # 1. Scatter: Días activos vs Último login
    scatter_df = df.copy()
    scatter_df['Predicción'] = 'Desconocido'
    scatter_df.loc[(scatter_df['rule_based_churn'] == 1) & (scatter_df['predicted_churn'] == 1), 'Predicción'] = 'Ambos: Churn'
    scatter_df.loc[(scatter_df['rule_based_churn'] == 0) & (scatter_df['predicted_churn'] == 0), 'Predicción'] = 'Ambos: Sin Churn'
    scatter_df.loc[(scatter_df['rule_based_churn'] == 1) & (scatter_df['predicted_churn'] == 0), 'Predicción'] = 'Solo Regla: Churn'
    scatter_df.loc[(scatter_df['rule_based_churn'] == 0) & (scatter_df['predicted_churn'] == 1), 'Predicción'] = 'Solo ML: Churn'

    pred_colors = {
        'Ambos: Churn': '#e74c3c',
        'Ambos: Sin Churn': '#2ecc71',
        'Solo Regla: Churn': '#f39c12',
        'Solo ML: Churn': '#9b59b6'
    }

    for pred, color in pred_colors.items():
        mask = scatter_df['Predicción'] == pred
        axes[0, 0].scatter(
            scatter_df.loc[mask, 'monthly_active_days'],
            scatter_df.loc[mask, 'last_login_days_ago'],
            alpha=0.6,
            label=f'{pred} (n={mask.sum()})',
            color=color,
            s=50,
            edgecolors='black',
            linewidth=0.5
        )

    axes[0, 0].axvline(x=3, color='red', linestyle='--', linewidth=2, label='Umbral Días Activos')
    axes[0, 0].axhline(y=30, color='blue', linestyle='--', linewidth=2, label='Umbral Último Login')
    axes[0, 0].set_xlabel('Días Activos Mensuales')
    axes[0, 0].set_ylabel('Último Login (días atrás)')
    axes[0, 0].set_title('Distribución de Clientes por Condiciones de Regla')
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Desglose de condiciones
    cond_counts = {
        'Ambas Condiciones': ((df['rule_condition_1']) & (df['rule_condition_2'])).sum(),
        'Solo Cond 1\n(Baja Actividad)': ((df['rule_condition_1']) & (~df['rule_condition_2'])).sum(),
        'Solo Cond 2\n(Sin Login)': ((~df['rule_condition_1']) & (df['rule_condition_2'])).sum(),
        'Ninguna': ((~df['rule_condition_1']) & (~df['rule_condition_2'])).sum()
    }

    bars = axes[0, 1].bar(cond_counts.keys(), cond_counts.values(),
                          color=['#e74c3c', '#f39c12', '#3498db', '#2ecc71'],
                          alpha=0.7, edgecolor='black')
    axes[0, 1].set_ylabel('Número de Clientes')
    axes[0, 1].set_title('Desglose de Condiciones de Regla')
    for bar, (label, count) in zip(bars, cond_counts.items()):
        height = bar.get_height()
        axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                       f'{count}\n({count/len(df)*100:.1f}%)',
                       ha='center', va='bottom', fontweight='bold')
    axes[0, 1].tick_params(axis='x', rotation=15)

    # 3. Probabilidad ML por condición
    condition_probs = []
    condition_labels = []

    for cond1 in [False, True]:
        for cond2 in [False, True]:
            mask = (df['rule_condition_1'] == cond1) & (df['rule_condition_2'] == cond2)
            if mask.sum() > 0:
                condition_probs.append(df.loc[mask, 'churn_probability'])
                label = f"C1:{int(cond1)}, C2:{int(cond2)}"
                condition_labels.append(label)

    bp = axes[1, 0].boxplot(condition_probs, labels=condition_labels, patch_artist=True)
    for patch, label in zip(bp['boxes'], condition_labels):
        if '1, C2:1' in label:
            patch.set_facecolor('#e74c3c')
        elif '0, C2:0' in label:
            patch.set_facecolor('#2ecc71')
        else:
            patch.set_facecolor('#f39c12')
        patch.set_alpha(0.7)

    axes[1, 0].set_ylabel('Probabilidad de Churn ML')
    axes[1, 0].set_xlabel('Estado de Condición (C1: Días Activos, C2: Último Login)')
    axes[1, 0].set_title('Probabilidad ML por Condiciones de Regla')
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    # 4. Comparación de nivel de riesgo
    risk_comparison = pd.crosstab(
        df['rule_based_churn'].map({0: 'Regla: Sin Churn', 1: 'Regla: Churn'}),
        df['risk_tier']
    )
    risk_comparison.plot(kind='bar', ax=axes[1, 1], color=['#2ecc71', '#f39c12', '#e74c3c'],
                        alpha=0.7, edgecolor='black')
    axes[1, 1].set_ylabel('Número de Clientes')
    axes[1, 1].set_xlabel('Predicción Basada en Reglas')
    axes[1, 1].set_title('Nivel de Riesgo ML por Predicción de Regla')
    axes[1, 1].legend(title='Nivel de Riesgo ML')
    axes[1, 1].tick_params(axis='x', rotation=0)

    plt.tight_layout()


def plot_performance_metrics(df: pd.DataFrame, fig=None, axes=None) -> None:
    """Graficar métricas de comparación de rendimiento."""
    from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, roc_curve, confusion_matrix

    if fig is None or axes is None:
        fig, axes = plt.subplots(3, 2, figsize=(14, 16))

    fig.suptitle("Comparación de Métricas de Rendimiento", fontsize=16, fontweight='bold')

    # Usar el churn REAL (6 factores) como ground truth, no la regla simple
    # Esto demuestra que ML captura la complejidad mejor que la regla de 2 factores
    ground_truth = df['churned'] if 'churned' in df.columns else df['rule_based_churn']

    # 1. Matriz de Confusión - Modelo Basado en Reglas
    cm_rule = confusion_matrix(ground_truth, df['rule_based_churn'])
    sns.heatmap(
        cm_rule,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Predicción: Sin Churn', 'Predicción: Churn'],
        yticklabels=['Real: Sin Churn', 'Real: Churn'],
        ax=axes[0, 0],
        cbar_kws={'label': 'Cantidad'},
        annot_kws={'fontsize': 14, 'fontweight': 'bold'}
    )
    axes[0, 0].set_title('Matriz de Confusión: Modelo Basado en Reglas', fontweight='bold')
    axes[0, 0].set_ylabel('Churn Real (Ground Truth)')
    axes[0, 0].set_xlabel('Predicción del Modelo de Reglas')

    # Agregar estadísticas en el título
    tn_r, fp_r, fn_r, tp_r = cm_rule.ravel()
    axes[0, 0].text(0.5, -0.15,
                    f'TP={tp_r} | FP={fp_r} | FN={fn_r} | TN={tn_r}',
                    transform=axes[0, 0].transAxes,
                    ha='center', fontsize=10, style='italic')

    # 2. Matriz de Confusión - Modelo Basado en ML
    cm_ml = confusion_matrix(ground_truth, df['predicted_churn'])
    sns.heatmap(
        cm_ml,
        annot=True,
        fmt='d',
        cmap='Reds',
        xticklabels=['Predicción: Sin Churn', 'Predicción: Churn'],
        yticklabels=['Real: Sin Churn', 'Real: Churn'],
        ax=axes[0, 1],
        cbar_kws={'label': 'Cantidad'},
        annot_kws={'fontsize': 14, 'fontweight': 'bold'}
    )
    axes[0, 1].set_title('Matriz de Confusión: Modelo Basado en ML', fontweight='bold')
    axes[0, 1].set_ylabel('Churn Real (Ground Truth)')
    axes[0, 1].set_xlabel('Predicción del Modelo ML')

    # Agregar estadísticas
    tn_ml, fp_ml, fn_ml, tp_ml = cm_ml.ravel()
    axes[0, 1].text(0.5, -0.15,
                    f'TP={tp_ml} | FP={fp_ml} | FN={fn_ml} | TN={tn_ml}',
                    transform=axes[0, 1].transAxes,
                    ha='center', fontsize=10, style='italic')

    # 3. Comparación de métricas
    precision_rule, recall_rule, f1_rule, _ = precision_recall_fscore_support(
        ground_truth, df['rule_based_churn'], average='binary', zero_division=0
    )
    precision_ml, recall_ml, f1_ml, _ = precision_recall_fscore_support(
        ground_truth, df['predicted_churn'], average='binary', zero_division=0
    )

    metrics = ['Precisión', 'Recall', 'F1-Score']
    rule_scores = [precision_rule, recall_rule, f1_rule]
    ml_scores = [precision_ml, recall_ml, f1_ml]

    x = np.arange(len(metrics))
    width = 0.35

    bars1 = axes[1, 0].bar(x - width/2, rule_scores, width, label='Basado en Reglas',
                          color='#3498db', alpha=0.7, edgecolor='black')
    bars2 = axes[1, 0].bar(x + width/2, ml_scores, width, label='Basado en ML',
                          color='#e74c3c', alpha=0.7, edgecolor='black')

    axes[1, 0].set_ylabel('Puntaje')
    axes[1, 0].set_title('Métricas de Rendimiento (vs Churn Real)')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(metrics)
    axes[1, 0].legend()
    axes[1, 0].set_ylim(0, 1.1)

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.3f}', ha='center', va='bottom')

    # 4. Curva ROC (solo ML, regla es determinística)
    fpr, tpr, thresholds = roc_curve(ground_truth, df['churn_probability'])
    auc = roc_auc_score(ground_truth, df['churn_probability'])

    axes[1, 1].plot(fpr, tpr, color='#e74c3c', linewidth=2, label=f'ML (AUC = {auc:.3f})')
    axes[1, 1].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Aleatorio')
    axes[1, 1].set_xlabel('Tasa de Falsos Positivos')
    axes[1, 1].set_ylabel('Tasa de Verdaderos Positivos')
    axes[1, 1].set_title('Curva ROC (Modelo ML)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # 5. Conteo de predicciones vs realidad
    if 'churned' in df.columns:
        pred_counts = pd.DataFrame({
            'Churn Real': df['churned'].value_counts().sort_index(),
            'Regla': df['rule_based_churn'].value_counts().sort_index(),
            'ML': df['predicted_churn'].value_counts().sort_index()
        })
        colors = ['#2ecc71', '#3498db', '#e74c3c']
    else:
        pred_counts = pd.DataFrame({
            'Basado en Reglas': df['rule_based_churn'].value_counts().sort_index(),
            'Basado en ML': df['predicted_churn'].value_counts().sort_index()
        })
        colors = ['#3498db', '#e74c3c']

    pred_counts.plot(kind='bar', ax=axes[2, 0], color=colors,
                    alpha=0.7, edgecolor='black', width=0.7)
    axes[2, 0].set_ylabel('Número de Clientes')
    axes[2, 0].set_xlabel('Predicción')
    axes[2, 0].set_xticklabels(['Sin Churn', 'Churn'], rotation=0)
    axes[2, 0].set_title('Comparación: Real vs Predicciones')
    axes[2, 0].legend()

    for container in axes[2, 0].containers:
        axes[2, 0].bar_label(container)

    # 6. Tabla de métricas de concordancia y churn real
    agreement = df['rule_based_churn'] == df['predicted_churn']
    total_agree = agreement.sum()
    total_disagree = (~agreement).sum()

    if 'churned' in df.columns:
        actual_churned = df['churned'].sum()
        metrics_data = {
            'Métrica': ['Total Clientes', 'Churn REAL', 'Churn Regla', 'Churn ML', 'Concordancia Regla-ML'],
            'Valor': [
                len(df),
                f'{actual_churned} ({actual_churned/len(df):.1%})',
                f'{df["rule_based_churn"].sum()} ({df["rule_based_churn"].mean():.1%})',
                f'{df["predicted_churn"].sum()} ({df["predicted_churn"].mean():.1%})',
                f'{agreement.mean():.1%}'
            ]
        }
    else:
        metrics_data = {
            'Métrica': ['Total Clientes', 'Concordancias', 'Discrepancias', 'Tasa de Concordancia'],
            'Valor': [
                len(df),
                total_agree,
                total_disagree,
                f'{agreement.mean():.1%}'
            ]
        }

    axes[2, 1].axis('tight')
    axes[2, 1].axis('off')
    table = axes[2, 1].table(
        cellText=[[m, v] for m, v in zip(metrics_data['Métrica'], metrics_data['Valor'])],
        colLabels=['Métrica', 'Valor'],
        cellLoc='left',
        loc='center',
        colWidths=[0.6, 0.4]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)

    # Colorear encabezado
    for i in range(2):
        table[(0, i)].set_facecolor('#3498db')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Colorear filas (adaptar al número de métricas)
    num_rows = len(metrics_data['Métrica']) + 1
    for i in range(1, num_rows):
        for j in range(2):
            table[(i, j)].set_facecolor('#ecf0f1' if i % 2 == 0 else 'white')

    axes[1, 1].set_title('Estadísticas Resumen', fontsize=12, fontweight='bold', pad=20)

    plt.tight_layout()


def generate_summary_text(df: pd.DataFrame) -> str:
    """Generar texto de resumen del reporte."""
    agreement = df['rule_based_churn'] == df['predicted_churn']
    agreement_rate = agreement.mean()

    disagreements = df[~agreement]
    rule_yes_ml_no = disagreements[disagreements["rule_based_churn"] == 1]
    rule_no_ml_yes = disagreements[disagreements["rule_based_churn"] == 0]

    actual_churn_section = ""
    if 'churned' in df.columns:
        actual_churned = df['churned'].sum()
        actual_churn_section = f"""
Churn REAL (Ground Truth del modelo de 6 factores):
  • Con Churn: {actual_churned:,} ({df['churned'].mean():.2%})
  • Retenidos: {(df['churned'] == 0).sum():,} ({(df['churned'] == 0).mean():.2%})

"""

    summary = f"""
REPORTE DE COMPARACIÓN DE PREDICCIÓN DE CHURN
Basado en Reglas vs Machine Learning

Generado: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

════════════════════════════════════════════════════════════════════════════════
ESTADÍSTICAS GENERALES
════════════════════════════════════════════════════════════════════════════════

Total de Clientes Analizados: {len(df):,}

{actual_churn_section}Predicciones Basadas en Reglas:
  • Con Churn: {df['rule_based_churn'].sum():,} ({df['rule_based_churn'].mean():.2%})
  • Retenidos: {(df['rule_based_churn'] == 0).sum():,} ({(df['rule_based_churn'] == 0).mean():.2%})

Predicciones Basadas en ML:
  • Con Churn: {df['predicted_churn'].sum():,} ({df['predicted_churn'].mean():.2%})
  • Retenidos: {(df['predicted_churn'] == 0).sum():,} ({(df['predicted_churn'] == 0).mean():.2%})

════════════════════════════════════════════════════════════════════════════════
ANÁLISIS DE CONCORDANCIA
════════════════════════════════════════════════════════════════════════════════

Tasa de Concordancia General: {agreement_rate:.2%}

Concordancias: {agreement.sum():,} clientes
Discrepancias: {(~agreement).sum():,} clientes

Desglose de Discrepancias:
  • Regla dice CHURN, ML dice SIN CHURN: {len(rule_yes_ml_no):,} clientes
    - Probabilidad ML promedio: {rule_yes_ml_no['churn_probability'].mean() if len(rule_yes_ml_no) > 0 else 0:.3f}

  • Regla dice SIN CHURN, ML dice CHURN: {len(rule_no_ml_yes):,} clientes
    - Probabilidad ML promedio: {rule_no_ml_yes['churn_probability'].mean() if len(rule_no_ml_yes) > 0 else 0:.3f}

════════════════════════════════════════════════════════════════════════════════
ANÁLISIS DE CONDICIONES DE REGLA
════════════════════════════════════════════════════════════════════════════════

Condición 1 (días_activos_mensuales < 3):
  • Cumplida: {df['rule_condition_1'].sum():,} clientes ({df['rule_condition_1'].mean():.2%})
  • No cumplida: {(~df['rule_condition_1']).sum():,} clientes ({(~df['rule_condition_1']).mean():.2%})

Condición 2 (último_login_días_atrás > 30):
  • Cumplida: {df['rule_condition_2'].sum():,} clientes ({df['rule_condition_2'].mean():.2%})
  • No cumplida: {(~df['rule_condition_2']).sum():,} clientes ({(~df['rule_condition_2']).mean():.2%})

Ambas Condiciones:
  • Ambas cumplidas (CHURN): {(df['rule_condition_1'] & df['rule_condition_2']).sum():,} clientes
  • Solo condición 1: {(df['rule_condition_1'] & ~df['rule_condition_2']).sum():,} clientes
  • Solo condición 2: {(~df['rule_condition_1'] & df['rule_condition_2']).sum():,} clientes
  • Ninguna cumplida: {(~df['rule_condition_1'] & ~df['rule_condition_2']).sum():,} clientes

════════════════════════════════════════════════════════════════════════════════
ANÁLISIS DE PROBABILIDAD ML
════════════════════════════════════════════════════════════════════════════════

Estadísticas de Probabilidad de Churn ML:

Para Clientes con CHURN según Regla:
  • Media: {df[df['rule_based_churn']==1]['churn_probability'].mean():.3f}
  • Mediana: {df[df['rule_based_churn']==1]['churn_probability'].median():.3f}
  • Desv. Est.: {df[df['rule_based_churn']==1]['churn_probability'].std():.3f}
  • Mínimo: {df[df['rule_based_churn']==1]['churn_probability'].min():.3f}
  • Máximo: {df[df['rule_based_churn']==1]['churn_probability'].max():.3f}

Para Clientes RETENIDOS según Regla:
  • Media: {df[df['rule_based_churn']==0]['churn_probability'].mean():.3f}
  • Mediana: {df[df['rule_based_churn']==0]['churn_probability'].median():.3f}
  • Desv. Est.: {df[df['rule_based_churn']==0]['churn_probability'].std():.3f}
  • Mínimo: {df[df['rule_based_churn']==0]['churn_probability'].min():.3f}
  • Máximo: {df[df['rule_based_churn']==0]['churn_probability'].max():.3f}

Distribución de Nivel de Riesgo ML:
  • Riesgo Alto: {(df['risk_tier'] == 'high').sum():,} clientes ({(df['risk_tier'] == 'high').mean():.2%})
  • Riesgo Medio: {(df['risk_tier'] == 'medium').sum():,} clientes ({(df['risk_tier'] == 'medium').mean():.2%})
  • Riesgo Bajo: {(df['risk_tier'] == 'low').sum():,} clientes ({(df['risk_tier'] == 'low').mean():.2%})

════════════════════════════════════════════════════════════════════════════════
HALLAZGOS CLAVE
════════════════════════════════════════════════════════════════════════════════

1. Concordancia: Las predicciones basadas en reglas y ML concuerdan {agreement_rate:.1%} del tiempo.
   {'   → Concordancia perfecta indica que ML aprendió la regla completamente.' if agreement_rate == 1.0 else f'   → {(~agreement).sum()} casos de discrepancia requieren investigación.'}

2. Simplicidad de Regla: La regla de 2 factores ({df['rule_based_churn'].sum()} con churn)
   proporciona una línea base transparente para comparación.

3. Confianza de ML: Los puntajes de probabilidad ML van de {df['churn_probability'].min():.3f} a {df['churn_probability'].max():.3f},
   proporcionando evaluación de riesgo granular más allá de clasificación binaria.

4. Uso de Características: La regla usa 2 características (días activos, último login) mientras que ML
   considera todas las {len([c for c in df.columns if c not in ['customer_id', 'churned', 'rule_based_churn', 'predicted_churn']])} características.

════════════════════════════════════════════════════════════════════════════════
RECOMENDACIONES
════════════════════════════════════════════════════════════════════════════════

✓ Usar enfoque basado en reglas para evaluaciones baseline rápidas y explicables
✓ Usar probabilidades ML para priorizar acercamiento (mayor riesgo primero)
✓ Investigar casos de discrepancia para potencial refinamiento de reglas
✓ Considerar enfoque híbrido: regla para transparencia + ML para matiz

════════════════════════════════════════════════════════════════════════════════

Reporte generado por: comparison_report.py
"""

    return summary


def create_pdf_report(df: pd.DataFrame, save_path: Path) -> None:
    """Crear reporte PDF completo con todas las visualizaciones."""
    pdf_path = save_path / "reporte_comparacion_churn.pdf"

    logger.info("Generando reporte PDF...")

    # Crear PDF con matplotlib para gráficos
    with PdfPages(pdf_path) as pdf:
        # Página 1: Análisis de concordancia
        fig1, axes1 = plt.subplots(2, 2, figsize=(14, 10))
        plot_agreement_analysis(df, fig1, axes1)
        pdf.savefig(fig1, bbox_inches='tight')
        plt.close(fig1)

        # Página 2: Distribución de probabilidad
        fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
        plot_probability_distribution(df, fig2, axes2)
        pdf.savefig(fig2, bbox_inches='tight')
        plt.close(fig2)

        # Página 3: Análisis de características
        fig3, axes3 = plt.subplots(2, 3, figsize=(16, 10))
        plot_feature_analysis(df, fig3, axes3)
        pdf.savefig(fig3, bbox_inches='tight')
        plt.close(fig3)

        # Página 4: Análisis de condiciones
        fig4, axes4 = plt.subplots(2, 2, figsize=(14, 10))
        plot_condition_analysis(df, fig4, axes4)
        pdf.savefig(fig4, bbox_inches='tight')
        plt.close(fig4)

        # Página 5: Métricas de rendimiento (incluye matrices de confusión)
        fig5, axes5 = plt.subplots(3, 2, figsize=(14, 16))
        plot_performance_metrics(df, fig5, axes5)
        pdf.savefig(fig5, bbox_inches='tight')
        plt.close(fig5)

        # Agregar metadata al PDF
        d = pdf.infodict()
        d['Title'] = 'Reporte de Comparación de Predicción de Churn'
        d['Author'] = 'Pipeline de Churn Workshop'
        d['Subject'] = 'Comparación de Reglas vs Machine Learning'
        d['Keywords'] = 'Churn, ML, Predicción, Reglas'
        d['CreationDate'] = datetime.now()

    logger.info(f"PDF guardado: {pdf_path}")

    # También guardar resumen de texto
    summary_path = save_path / "00_resumen_reporte.txt"
    summary_text = generate_summary_text(df)
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary_text)

    logger.info(f"Resumen de texto guardado: {summary_path}")
    print(summary_text)


def generate_comparison_report(rule_file: str = None, ml_file: str = None) -> None:
    """Generar reporte de comparación completo con visualizaciones."""
    logger.info("="*80)
    logger.info("GENERANDO REPORTE DE COMPARACIÓN: Predicciones Basadas en Reglas vs ML")
    logger.info("="*80)

    # Crear directorio de salida
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = RESULTS_DIR / f"comparison_report_{timestamp}"
    report_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"\nDirectorio de reporte: {report_dir}")

    # Cargar datos
    df = load_predictions(rule_file, ml_file)

    # Generar reporte PDF
    logger.info("\nGenerando reporte PDF...")
    create_pdf_report(df, report_dir)

    logger.info("\n" + "="*80)
    logger.info("¡GENERACIÓN DE REPORTE COMPLETA!")
    logger.info("="*80)
    logger.info(f"\nTodos los archivos guardados en: {report_dir}")
    logger.info("\nArchivos generados:")
    logger.info("  • reporte_comparacion_churn.pdf  - Reporte PDF completo con gráficos")
    logger.info("  • 00_resumen_reporte.txt         - Resumen de texto")


if __name__ == "__main__":
    generate_comparison_report()
