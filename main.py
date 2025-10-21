# =============================================================================
# IMPORTAÇÕES
# =============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

# Configurações de visualização
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)


# =============================================================================
# CARREGAMENTO E PRIMEIRA INSPEÇÃO DOS DADOS
# =============================================================================

def load_and_inspect_data(file_path):
    """
    Carrega dados do Excel e faz inspeção inicial

    Parameters:
    file_path (str): Caminho para o arquivo Excel

    Returns:
    pd.DataFrame: DataFrame com os dados carregados
    """
    try:
        # Carregar dados
        df = pd.read_excel(file_path)

        print("=" * 50)
        print("INSPEÇÃO INICIAL DOS DADOS")
        print("=" * 50)

        print(f"Shape dos dados: {df.shape}")
        print(f"Colunas: {list(df.columns)}")
        print("\nPrimeiras 5 linhas:")
        print(df.head())

        print("\nInformações gerais:")
        print(df.info())

        print("\nEstatísticas descritivas:")
        print(df.describe())

        print("\nValores faltantes:")
        missing = df.isnull().sum()
        print(missing[missing > 0])

        return df

    except Exception as e:
        print(f"Erro ao carregar dados: {e}")
        return None


# =============================================================================
# ANÁLISE DE QUALIDADE DOS DADOS
# =============================================================================

def analyze_data_quality(df):
    """
    Analisa qualidade dos dados: outliers, duplicatas, inconsistências

    Parameters:
    df (pd.DataFrame): DataFrame com os dados

    Returns:
    dict: Relatório de qualidade dos dados
    """
    quality_report = {}

    # Duplicatas
    duplicates = df.duplicated().sum()
    quality_report['duplicates'] = duplicates
    print(f"Linhas duplicadas: {duplicates}")

    # Outliers (usando IQR)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    outliers_report = {}

    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]
        outliers_report[col] = len(outliers)

        if len(outliers) > 0:
            print(f"Outliers em {col}: {len(outliers)} ({len(outliers) / len(df) * 100:.1f}%)")

    quality_report['outliers'] = outliers_report

    return quality_report


# =============================================================================
# VISUALIZAÇÕES EXPLORATÓRIAS
# =============================================================================

def create_exploratory_plots(df):
    """
    Cria visualizações para análise exploratória

    Parameters:
    df (pd.DataFrame): DataFrame com os dados
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    # 1. Distribuições das variáveis
    n_cols = len(numeric_cols)
    n_rows = (n_cols + 2) // 3

    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 5 * n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes]

    for i, col in enumerate(numeric_cols):
        if i < len(axes):
            axes[i].hist(df[col].dropna(), bins=30, alpha=0.7, edgecolor='black')
            axes[i].set_title(f'Distribuição de {col}')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Frequência')

    # Remover subplots vazios
    for i in range(len(numeric_cols), len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()
    plt.show()

    # 2. Boxplots para identificar outliers
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 5 * n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes]

    for i, col in enumerate(numeric_cols):
        if i < len(axes):
            axes[i].boxplot(df[col].dropna())
            axes[i].set_title(f'Boxplot de {col}')
            axes[i].set_ylabel(col)

    # Remover subplots vazios
    for i in range(len(numeric_cols), len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()
    plt.show()

    # 3. Matriz de correlação
    plt.figure(figsize=(12, 10))
    correlation_matrix = df[numeric_cols].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, fmt='.2f')
    plt.title('Matriz de Correlação entre Variáveis')
    plt.tight_layout()
    plt.show()

    return correlation_matrix


# =============================================================================
# ANÁLISE ESTATÍSTICA BÁSICA
# =============================================================================

def statistical_analysis(df):
    """
    Realiza análises estatísticas básicas

    Parameters:
    df (pd.DataFrame): DataFrame com os dados

    Returns:
    dict: Resultados das análises estatísticas
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    results = {}

    print("=" * 50)
    print("ANÁLISE ESTATÍSTICA")
    print("=" * 50)

    # Teste de normalidade (Shapiro-Wilk para amostras pequenas)
    normality_results = {}
    for col in numeric_cols:
        if len(df[col].dropna()) <= 5000:  # Shapiro-Wilk tem limite de 5000
            stat, p_value = stats.shapiro(df[col].dropna())
            normality_results[col] = {
                'statistic': stat,
                'p_value': p_value,
                'is_normal': p_value > 0.05
            }
            print(f"{col}: {'Normal' if p_value > 0.05 else 'Não-normal'} (p={p_value:.4f})")

    results['normality'] = normality_results

    return results


# =============================================================================
# FUNÇÃO PRINCIPAL
# =============================================================================

def main():
    """
    Função principal que executa toda a análise exploratória
    """
    # ALTERE AQUI O CAMINHO PARA SEU ARQUIVO
    file_path = "dados_leite.xlsx"  # Substitua pelo nome do seu arquivo

    print("INICIANDO ANÁLISE EXPLORATÓRIA DE DADOS")
    print("=" * 60)

    # 1. Carregar dados
    df = load_and_inspect_data(file_path)

    if df is not None:
        # 2. Análise de qualidade
        quality_report = analyze_data_quality(df)

        # 3. Visualizações
        correlation_matrix = create_exploratory_plots(df)

        # 4. Análise estatística
        stats_results = statistical_analysis(df)

        # 5. Relatório final
        print("\n" + "=" * 50)
        print("RESUMO DA ANÁLISE EXPLORATÓRIA")
        print("=" * 50)
        print(f"Total de amostras: {len(df)}")
        print(f"Total de variáveis: {len(df.columns)}")
        print(f"Duplicatas encontradas: {quality_report['duplicates']}")

        # Correlações mais fortes
        corr_matrix = correlation_matrix.abs()
        np.fill_diagonal(corr_matrix.values, 0)  # Remove diagonal
        max_corr = corr_matrix.max().max()
        max_corr_pair = corr_matrix.stack().idxmax()
        print(f"Maior correlação: {max_corr_pair[0]} vs {max_corr_pair[1]} ({max_corr:.3f})")

        return df, quality_report, correlation_matrix, stats_results

    else:
        print("Falha no carregamento dos dados.")
        return None


# =============================================================================
# EXECUÇÃO
# =============================================================================

if __name__ == "__main__":
    results = main()

"""
FEATURE ENGINEERING PARA DETECÇÃO DE FRAUDE EM LEITE
Criação de variáveis derivadas e preparação para ML
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns


# =============================================================================
# CRIAÇÃO DE FEATURES DERIVADAS
# =============================================================================

def create_derived_features(df):
    """
    Cria variáveis derivadas baseadas no conhecimento do domínio

    Parameters:
    df (pd.DataFrame): DataFrame original

    Returns:
    pd.DataFrame: DataFrame com features adicionais
    """
    df_features = df.copy()

    # Assumindo colunas típicas de análise de leite

    # AJUSTE ESTAS COLUNAS CONFORME SEUS DADOS REAIS

    # Razões importantes (indicadores de fraude conhecidos)
    if 'gordura' in df.columns and 'proteina' in df.columns:
        df_features['razao_gordura_proteina'] = df_features['gordura'] / df_features['proteina']

    if 'solidos_totais' in df.columns and 'gordura' in df.columns:
        df_features['solidos_nao_gordurosos'] = df_features['solidos_totais'] - df_features['gordura']

    if 'lactose' in df.columns and 'proteina' in df.columns:
        df_features['razao_lactose_proteina'] = df_features['lactose'] / df_features['proteina']

    # Índices de qualidade (baseados em literatura)
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    # Z-scores (desvios da normalidade)
    for col in numeric_cols:
        mean_val = df_features[col].mean()
        std_val = df_features[col].std()
        df_features[f'{col}_zscore'] = (df_features[col] - mean_val) / std_val

    # Distância euclidiana do centro (outlier detection)
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df_features[numeric_cols])
    center = np.mean(scaled_data, axis=0)
    distances = np.sqrt(np.sum((scaled_data - center) ** 2, axis=1))
    df_features['distancia_centro'] = distances

    print(f"Features criadas: {len(df_features.columns) - len(df.columns)} novas variáveis")
    print(f"Total de features: {len(df_features.columns)}")

    return df_features


# =============================================================================
# ANÁLISE DE COMPONENTES PRINCIPAIS (PCA)
# =============================================================================

def perform_pca_analysis(df, n_components=None):
    """
    Realiza análise PCA para redução de dimensionalidade

    Parameters:
    df (pd.DataFrame): DataFrame com features numéricas
    n_components (int): Número de componentes (None para todos)

    Returns:
    tuple: (pca_object, transformed_data, explained_variance)
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    # Padronizar dados
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[numeric_cols])

    # PCA
    if n_components is None:
        n_components = min(len(numeric_cols), len(df))

    pca = PCA(n_components=n_components)
    pca_data = pca.fit_transform(scaled_data)

    # Variância explicada
    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)

    # Visualização
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Variância explicada por componente
    ax1.bar(range(1, len(explained_variance) + 1), explained_variance)
    ax1.set_xlabel('Componente Principal')
    ax1.set_ylabel('Variância Explicada')
    ax1.set_title('Variância Explicada por Componente')

    # Variância cumulativa
    ax2.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 'bo-')
    ax2.axhline(y=0.95, color='r', linestyle='--', label='95% da variância')
    ax2.set_xlabel('Número de Componentes')
    ax2.set_ylabel('Variância Cumulativa')
    ax2.set_title('Variância Cumulativa Explicada')
    ax2.legend()

    plt.tight_layout()
    plt.show()

    # Quantos componentes para 95% da variância?
    n_95 = np.argmax(cumulative_variance >= 0.95) + 1
    print(f"Componentes necessários para 95% da variância: {n_95}")

    return pca, pca_data, explained_variance


# =============================================================================
# CLUSTERING PARA IDENTIFICAR GRUPOS NATURAIS
# =============================================================================

def perform_clustering_analysis(df, max_clusters=10):
    """
    Realiza análise de clustering para identificar grupos naturais

    Parameters:
    df (pd.DataFrame): DataFrame com features
    max_clusters (int): Número máximo de clusters a testar

    Returns:
    tuple: (best_kmeans, cluster_labels, inertias)
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    # Padronizar dados
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[numeric_cols])

    # Método do cotovelo para encontrar número ótimo de clusters
    inertias = []
    K_range = range(1, max_clusters + 1)

    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(scaled_data)
        inertias.append(kmeans.inertia_)

    # Visualizar método do cotovelo
    plt.figure(figsize=(10, 6))
    plt.plot(K_range, inertias, 'bo-')
    plt.xlabel('Número de Clusters (k)')
    plt.ylabel('Inércia')
    plt.title('Método do Cotovelo para Seleção de k')
    plt.grid(True)
    plt.show()

    # Sugerir número ótimo (método simples)
    # Calcular diferenças de segunda ordem
    if len(inertias) >= 3:
        second_diff = np.diff(np.diff(inertias))
        suggested_k = np.argmax(second_diff) + 2  # +2 porque perdemos 2 pontos nas diferenças
        suggested_k = min(suggested_k, max_clusters)
    else:
        suggested_k = 3

    print(f"Número sugerido de clusters: {suggested_k}")

    # Aplicar clustering com k sugerido
    best_kmeans = KMeans(n_clusters=suggested_k, random_state=42, n_init=10)
    cluster_labels = best_kmeans.fit_predict(scaled_data)

    # Adicionar labels ao DataFrame
    df_clustered = df.copy()
    df_clustered['cluster'] = cluster_labels

    # Análise dos clusters
    print("\nAnálise dos Clusters:")
    for i in range(suggested_k):
        cluster_size = np.sum(cluster_labels == i)
        print(f"Cluster {i}: {cluster_size} amostras ({cluster_size / len(df) * 100:.1f}%)")

    return best_kmeans, cluster_labels, inertias


# =============================================================================
# FUNÇÃO PRINCIPAL DE FEATURE ENGINEERING
# =============================================================================

def main_feature_engineering(df):
    """
    Executa todo o pipeline de feature engineering

    Parameters:
    df (pd.DataFrame): DataFrame original

    Returns:
    dict: Resultados de todas as análises
    """
    results = {}

    print("INICIANDO FEATURE ENGINEERING")
    print("=" * 50)

    # 1. Criar features derivadas
    df_features = create_derived_features(df)
    results['df_features'] = df_features

    # 2. Análise PCA
    print("\n2. ANÁLISE PCA")
    print("-" * 30)
    pca, pca_data, explained_var = perform_pca_analysis(df_features)
    results['pca'] = {'model': pca, 'data': pca_data, 'explained_variance': explained_var}

    # 3. Clustering
    print("\n3. ANÁLISE DE CLUSTERING")
    print("-" * 30)
    kmeans, clusters, inertias = perform_clustering_analysis(df_features)
    results['clustering'] = {'model': kmeans, 'labels': clusters, 'inertias': inertias}

    return results


# Exemplo de uso (descomente para executar)
# if __name__ == "__main__":
#     # Assumindo que você já tem o DataFrame 'df' da análise exploratória
#     # results = main_feature_engineering(df)
#     pass

3.
CÓDIGO
AVANÇADO - MACHINE
LEARNING
BÁSICO
"""
MACHINE LEARNING PARA DETECÇÃO DE FRAUDE EM LEITE
Implementação de algoritmos de classificação
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns


# =============================================================================
# PREPARAÇÃO DOS DADOS PARA ML
# =============================================================================

def prepare_ml_data(df, target_column=None):
    """
    Prepara dados para machine learning

    Parameters:
    df (pd.DataFrame): DataFrame com features
    target_column (str): Nome da coluna target (se existir)

    Returns:
    tuple: (X, y, feature_names) ou (X, feature_names) se não houver target
    """
    # Selecionar apenas colunas numéricas
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if target_column and target_column in df.columns:
        # Remover target das features
        if target_column in numeric_cols:
            numeric_cols.remove(target_column)

        X = df[numeric_cols]
        y = df[target_column]

        print(f"Features selecionadas: {len(numeric_cols)}")
        print(f"Amostras: {len(X)}")
        print(f"Distribuição do target:")
        print(y.value_counts())

        return X, y, numeric_cols

    else:
        # Sem target - análise não supervisionada ou criação de target sintético
        X = df[numeric_cols]

        print(f"Features selecionadas: {len(numeric_cols)}")
        print(f"Amostras: {len(X)}")
        print("Nenhum target definido - considerando análise não supervisionada")

        return X, numeric_cols


# =============================================================================
# CRIAÇÃO DE TARGET SINTÉTICO (PARA DEMONSTRAÇÃO)
# =============================================================================

def create_synthetic_target(df, method='outlier_based'):
    """
    Cria target sintético para demonstração (quando não há labels reais)

    Parameters:
    df (pd.DataFrame): DataFrame com features
    method (str): Método para criar target ('outlier_based', 'cluster_based')

    Returns:
    pd.Series: Target sintético (0=normal, 1=suspeito)
    """
    if method == 'outlier_based':
        # Baseado em distância do centro (outliers = suspeitos)
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(df[numeric_cols])

        # Calcular distância do centro
        center = np.mean(scaled_data, axis=0)
        distances = np.sqrt(np.sum((scaled_data - center) ** 2, axis=1))

        # Top 20% das distâncias = suspeitos
        threshold = np.percentile(distances, 80)
        target = (distances > threshold).astype(int)

        print(f"Target sintético criado (método: {method})")
        print(f"Normal: {np.sum(target == 0)} ({np.sum(target == 0) / len(target) * 100:.1f}%)")
        print(f"Suspeito: {np.sum(target == 1)} ({np.sum(target == 1) / len(target) * 100:.1f}%)")

    elif method == 'cluster_based':
        # Baseado em clustering (cluster menor = suspeito)
        from sklearn.cluster import KMeans

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(df[numeric_cols])

        # Clustering
        kmeans = KMeans(n_clusters=3, random_state=42)
        clusters = kmeans.fit_predict(scaled_data)

        # Cluster com menos amostras = suspeito
        cluster_counts = pd.Series(clusters).value_counts()
        minority_cluster = cluster_counts.idxmin()

        target = (clusters == minority_cluster).astype(int)

        print(f"Target sintético criado (método: {method})")
        print(f"Normal: {np.sum(target == 0)} ({np.sum(target == 0) / len(target) * 100:.1f}%)")
        print(f"Suspeito: {np.sum(target == 1)} ({np.sum(target == 1) / len(target) * 100:.1f}%)")

    return pd.Series(target, index=df.index)


# =============================================================================
# TREINAMENTO E AVALIAÇÃO DE MODELOS
# =============================================================================

def train_and_evaluate_models(X, y, test_size=0.3, random_state=42):
    """
    Treina e avalia múltiplos modelos de ML

    Parameters:
    X (pd.DataFrame): Features
    y (pd.Series): Target
    test_size (float): Proporção do conjunto de teste
    random_state (int): Seed para reprodutibilidade

    Returns:
    dict: Resultados dos modelos
    """
    # Divisão treino/teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Padronização
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Modelos a testar
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=random_state),
        'SVM': SVC(probability=True, random_state=random_state),
        'Logistic Regression': LogisticRegression(random_state=random_state, max_iter=1000)
    }

    results = {}

    print("TREINAMENTO E AVALIAÇÃO DOS MODELOS")
    print("=" * 50)

    for name, model in models.items():
        print(f"\n{name}")
        print("-" * len(name))

        # Treinar modelo
        if name == 'Random Forest':
            model.fit(X_train, y_train)
            X_train_model = X_train
            X_test_model = X_test
        else:
            model.fit(X_train_scaled, y_train)
            X_train_model = X_train_scaled
            X_test_model = X_test_scaled

        # Predições
        y_pred = model.predict(X_test_model)
        y_pred_proba = model.predict_proba(X_test_model)[:, 1]

        # Métricas
        accuracy = model.score(X_test_model, y_test)
        auc_score = roc_auc_score(y_test, y_pred_proba)

        # Validação cruzada
        cv_scores = cross_val_score(model, X_train_model, y_train, cv=5, scoring='accuracy')

        print(f"Acurácia no teste: {accuracy:.3f}")
        print(f"AUC-ROC: {auc_score:.3f}")
        print(f"CV Accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")

        # Relatório de classificação
        print("\nRelatório de Classificação:")
        print(classification_report(y_test, y_pred))

        # Armazenar resultados
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'auc_score': auc_score,
            'cv_scores': cv_scores,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }

    # Visualizar comparação dos modelos
    plot_model_comparison(results, y_test)

    return results, X_test, y_test, scaler


# =============================================================================
# VISUALIZAÇÕES
# =============================================================================

def plot_model_comparison(results, y_test):
    """
    Cria visualizações comparativas dos modelos
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. Comparação de métricas
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    auc_scores = [results[name]['auc_score'] for name in model_names]

    x = np.arange(len(model_names))
    width = 0.35

    axes[0, 0].bar(x - width / 2, accuracies, width, label='Accuracy', alpha=0.8)
    axes[0, 0].bar(x + width / 2, auc_scores, width, label='AUC-ROC', alpha=0.8)
    axes[0, 0].set_xlabel('Modelos')
    axes[0, 0].set_ylabel('Score')
    axes[0, 0].set_title('Comparação de Métricas')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(model_names, rotation=45)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Curvas ROC
    axes[0, 1].plot([0, 1], [0, 1], 'k--', alpha=0.5)

    for name in model_names:
        y_pred_proba = results[name]['y_pred_proba']
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc = results[name]['auc_score']
        axes[0, 1].plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})')

    axes[0, 1].set_xlabel('Taxa de Falsos Positivos')
    axes[0, 1].set_ylabel('Taxa de Verdadeiros Positivos')
    axes[0, 1].set_title('Curvas ROC')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Matriz de confusão do melhor modelo
    best_model_name = max(results.keys(), key=lambda x: results[x]['auc_score'])
    cm = results[best_model_name]['confusion_matrix']

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0])
