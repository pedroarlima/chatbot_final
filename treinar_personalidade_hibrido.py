# treinar_personalidade_hibrido.py
# ==========================================
# Este arquivo TREINA uma Rede Neural que:
# 1. Recebe como entrada: Perfil de Personalidade (Big Five OCEAN)
# 2. Recebe como entrada: Embeddings de filmes (vetores matemáticos)
# 3. Prediz: Ratings (notas) que o usuário daria
#
# Depois, durante o chat, o usuário responde a perguntas sobre personalidade,
# e a IA recomenda filmes baseada nesse perfil.
# ==========================================

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers, models
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
import pickle
import os

# ==========================================
# CONFIGURAÇÕES
# ==========================================
ARQUIVO_MODELO = "modelo_personalidade_hibrido.keras"
ARQUIVO_CEREBRO = "cerebro_filmes.pkl"  # Embeddings dos filmes (gerado por treinar_ia.py)
ARQUIVO_ENCODERS = "encoders_hibrido.pkl"

print("--- INICIALIZANDO O SISTEMA HÍBRIDO ---")
print("Este script treina uma IA que combina:")
print("  1. Traços de Personalidade (Big Five OCEAN)")
print("  2. Embeddings de Filmes (Rede Neural Profunda)")
print("  3. Ratings para Predição\n")

# ==========================================
# PASSO 1: CARREGAMENTO E PREPARAÇÃO
# ==========================================
print("1. Carregando dados...")

# Carrega os três arquivos essenciais
movies = pd.read_csv('movies.csv')
ratings = pd.read_csv('ratings_persona.csv')
personality = pd.read_csv('personality-data.csv')

# --- LIMPEZA: Remove espaços extras nos nomes das colunas ---
# Isso evita erros do tipo "coluna não encontrada"
movies.columns = movies.columns.str.strip()
ratings.columns = ratings.columns.str.strip()
personality.columns = personality.columns.str.strip()

# --- CORREÇÃO DE TIPO: Garante que userid é compatível para merge ---
ratings['userid'] = pd.to_numeric(ratings['userid'], errors='coerce').astype('Int64')
personality['userid'] = pd.to_numeric(personality['userid'], errors='coerce').astype('Int64')

# ============================
# Carregamento & Merge 
# ============================
# Observações:
# - Se 'ratings_persona.csv' já tiver os 5 traços (openness, ...), usamos direto e NÃO fazemos merge.
# - Caso contrário, fazemos merge apenas nas colunas 'userid' (convertidas para string),
#   evitando conversões pesadas e prevenindo estouro de memória.
# - Também limitamos o tamanho do dataset para um valor configurável via env var SAMPLE_SIZE.
SAMPLE_SIZE = int(os.getenv("SAMPLE_SIZE", "200000"))  # ajuste conforme memória disponível

# Carrega ratings (preferência por ratings_persona.csv se existir)
if os.path.exists('ratings_persona.csv'):
    ratings = pd.read_csv('ratings_persona.csv')
    print("   > Carregado 'ratings_persona.csv'")
else:
    ratings = pd.read_csv('ratings.csv')
    print("   > Carregado 'ratings.csv'")

# Remove espaços nas colunas e nas strings dos IDs (apenas colunas de interesse)
ratings.columns = ratings.columns.str.strip()
pers_cols = ['openness', 'agreeableness', 'emotional_stability', 'conscientiousness', 'extraversion']

# Se ratings já contém as colunas de personalidade, usamos como 'data' direto
if all(col in ratings.columns for col in pers_cols):
    print("   > 'ratings' já contém colunas de personalidade. Usando sem merge.")
    data = ratings.copy()
else:
    # Caso contrário, usamos personality-data.csv e fazemos o merge de forma segura
    if not os.path.exists('personality-data.csv'):
        raise FileNotFoundError("Não encontrei 'personality-data.csv' para fazer o merge de personalidade.")
    personality = pd.read_csv('personality-data.csv')
    personality.columns = personality.columns.str.strip()
    print("   > Carregado 'personality-data.csv'")

    # Convertendo APENAS a coluna 'userid' para strings (evita astype(str) no DF inteiro)
    # Usar string é mais seguro: '8e7c...' (hex) é preservado, e números também viram strings compatíveis.
    ratings['userid'] = ratings['userid'].astype(str).str.strip()
    personality['userid'] = personality['userid'].astype(str).str.strip()

    # Agora fazemos o merge INNER nas colunas necessárias apenas
    data = pd.merge(
        ratings,
        personality[['userid'] + pers_cols],
        on='userid',
        how='inner'
    )
    print(f"   > Merge realizado: {len(data)} linhas resultantes")

# Se ainda não há registros suficientes, abortar cedo com mensagem clara
if len(data) == 0:
    raise ValueError(
        "Após tentativa de merge, não há registros resultantes. "
        "Verifique se os userids batem entre 'ratings' e 'personality'."
    )

# Opcional: reduzir para amostra para evitar OOM em máquinas menores (útil durante desenvolvimento)
if len(data) > SAMPLE_SIZE:
    print(f"Dataset grande ({len(data)} linhas). Amostrando {SAMPLE_SIZE} linhas aleatórias para treino.")
    data = data.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)
else:
    print(f"   > Dataset com {len(data)} linhas (não é necessário amostragem).")


# ==========================================
# PASSO 2: CARREGAMENTO DOS EMBEDDINGS
# ==========================================
print("\n2. Carregando Embeddings dos Filmes...")

# Verifica se o arquivo de embeddings existe
if not os.path.exists(ARQUIVO_CEREBRO):
    raise FileNotFoundError(
        f"Arquivo '{ARQUIVO_CEREBRO}' não encontrado.\n"
        "Execute 'treinar_ia.py' primeiro para gerar os embeddings dos filmes."
    )

# Carrega os embeddings (vetores matemáticos dos filmes)
with open(ARQUIVO_CEREBRO, "rb") as f:
    dados_embeddings = pickle.load(f)

EMBEDDINGS_FILMES = dados_embeddings["embeddings"]  # Matriz: [num_filmes, tamanho_embedding]
MAP_ID_TO_IDX = dados_embeddings["map_id_to_idx"]   # Dicionário: ID Real -> Índice Rede

tamanho_embedding = EMBEDDINGS_FILMES.shape[1]
print(f"   > Embeddings carregados: {len(MAP_ID_TO_IDX)} filmes com {tamanho_embedding} dimensões")

# ==========================================
# PASSO 3: PREPARAÇÃO DOS DADOS
# ==========================================
print("\n3. Preparando dados para a Rede Neural...")

# --- ENCODING: Transforma IDs em números de índice sequencial ---
# As Redes Neurais precisam de índices (0, 1, 2, ...), não IDs aleatórios
user_encoder = LabelEncoder()
data['user_idx'] = user_encoder.fit_transform(data['userid'])

# Para os filmes, vamos usar diretamente o índice dos embeddings
# (Se o filme não está no ARQUIVO_CEREBRO, precisamos filtrar)
data['movie_idx'] = data['movieId'].map(MAP_ID_TO_IDX)

# Remove linhas com filmes que não têm embedding
data = data.dropna(subset=['movie_idx'])
data['movie_idx'] = data['movie_idx'].astype(int)

num_users = len(user_encoder.classes_)
num_movies = len(MAP_ID_TO_IDX)

print(f"   > {num_users} usuários únicos")
print(f"   > {num_movies} filmes com embeddings")
print(f"   > {len(data)} pares (usuário, filme, rating) para treinar")

# --- NORMALIZAÇÃO: Escala a Personalidade para [0, 1] ---
# Isso ajuda a rede neural a aprender melhor (valores pequenos convergem mais rápido)
scaler = MinMaxScaler()
pers_cols = ['openness', 'agreeableness', 'emotional_stability', 'conscientiousness', 'extraversion']
data[pers_cols] = scaler.fit_transform(data[pers_cols])

print(f"   > Personalidade normalizada para [0, 1]")

# ==========================================
# PASSO 4: PREPARAR ENTRADAS E SAÍDAS
# ==========================================
print("\n4. Estruturando entrada da Rede Neural...")

# Entradas (X):
#   - user_idx: Índice do usuário
#   - movie_idx: Índice do filme
#   - personality features: Os 5 traços normalizados
# Saída (y):
#   - rating: A nota que o usuário deu ao filme

# Para cada linha, vamos buscar o embedding do filme
X_user_idx = data['user_idx'].values
X_movie_idx = data['movie_idx'].values
X_embeddings = np.array([EMBEDDINGS_FILMES[int(idx)] for idx in X_movie_idx])  # [n_samples, tamanho_embedding]
X_personality = data[pers_cols].values  # [n_samples, 5]

y = data['rating'].values  # [n_samples]

print(f"   > Entrada de usuário: {X_user_idx.shape}")
print(f"   > Entrada de embedding: {X_embeddings.shape}")
print(f"   > Entrada de personalidade: {X_personality.shape}")
print(f"   > Saída (ratings): {y.shape}")

# ==========================================
# PASSO 5: ARQUITETURA DA REDE NEURAL
# ==========================================
print("\n--- ARQUITETURA DA REDE NEURAL ---")

# Entrada 1: Identidade do Usuário
user_input = layers.Input(shape=(1,), name='user_input')
user_embedding = layers.Embedding(num_users + 1, 32, name='user_embedding')(user_input)
user_vec = layers.Flatten(name='user_flatten')(user_embedding)

# Entrada 2: Embedding do Filme (Já vem de uma Rede Neural previamente treinada)
movie_embedding_input = layers.Input(shape=(tamanho_embedding,), name='movie_embedding_input')

# Entrada 3: Traços de Personalidade
personality_input = layers.Input(shape=(5,), name='personality_input')

# Combina todas as entradas
concat = layers.Concatenate(name='concat_all')([user_vec, movie_embedding_input, personality_input])

# Camadas Ocultas (Deep Neural Network)
# Cada camada aprende representações mais abstratas dos dados
x = layers.Dense(128, activation='relu', name='hidden_1')(concat)
x = layers.Dropout(0.2, name='dropout_1')(x)  # Evita "decorar" (overfitting)
x = layers.Dense(64, activation='relu', name='hidden_2')(x)
x = layers.Dropout(0.2, name='dropout_2')(x)
x = layers.Dense(32, activation='relu', name='hidden_3')(x)

# Camada de Saída: Prediz o Rating (nota de 0 a 5)
# Usamos 'linear' porque é um problema de regressão (prever um número contínuo)
output = layers.Dense(1, activation='linear', name='rating_prediction')(x)

# Cria o modelo
model = models.Model(
    inputs=[user_input, movie_embedding_input, personality_input], 
    outputs=output,
    name='RecommenderSystem_HybridPersonality'
)

# Compilação: Define como o modelo aprende
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='mean_squared_error',  # Para regressão
    metrics=['mae']  # Mean Absolute Error - quanto erra em média
)

print("Modelo compilado com sucesso!")
model.summary()

# ==========================================
# PASSO 6: TREINAMENTO
# ==========================================
print("\n--- TREINANDO A REDE NEURAL ---")
print("Isso pode levar alguns minutos (depende do volume de dados)...\n")

history = model.fit(
    [X_user_idx, X_embeddings, X_personality],  # Entradas
    y,  # Saída esperada (ratings)
    batch_size=128,  # Quantas amostras por iteração
    epochs=5,  # Quantas vezes a IA vê os dados
    validation_split=0.2,  # 20% dos dados para validação (o resto para treino)
    verbose=1  # Mostrar barra de progresso
)

print("\n✓ Treinamento Concluído!")

# ==========================================
# PASSO 7: SALVAR MODELOS E ARTEFATOS
# ==========================================
print("\n--- SALVANDO ARTEFATOS ---")

# Salva o modelo da rede neural
model.save(ARQUIVO_MODELO)
print(f"   > Modelo salvo em: {ARQUIVO_MODELO}")

# Salva os encoders (para depois converter IDs em índices)
encoders = {
    'user_encoder': user_encoder,
    'map_id_to_idx': MAP_ID_TO_IDX,
    'scaler': scaler,
    'tamanho_embedding': tamanho_embedding
}

with open(ARQUIVO_ENCODERS, "wb") as f:
    pickle.dump(encoders, f)
print(f"   > Encoders salvos em: {ARQUIVO_ENCODERS}")

print("\n" + "="*50)
print("TREINO HÍBRIDO CONCLUÍDO COM SUCESSO!")
print("="*50)
print("\nPróximo passo: Execute 'main_hibrido.py' para iniciar o Chatbot no Telegram!")