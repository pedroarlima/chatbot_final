# treinar_ia.py
import pandas as pd
import numpy as np
import tensorflow as tf
#from tensorflow.keras import layers, models
import tensorflow as tf
from tensorflow import keras
from keras import layers, models
import pickle
import os

# --- Configurações ---
# Caminho para os arquivos do MovieLens (ajuste se necessário)
PATH_RATINGS = "ratings.csv" 
PATH_MOVIES = "movies.csv"

# Configurações da Rede Neural
EMBEDDING_SIZE = 50  # Tamanho do vetor (complexidade do "mapa mental" da IA)
NUM_EPOCHS = 5       # Quantas vezes a IA vai ler os dados
BATCH_SIZE = 1024    # Quantos dados processa de cada vez

def carregar_e_preparar_dados():
    print("--- 1. Carregando dados do MovieLens... ---")
    
    # Lendo apenas colunas essenciais para economizar memória
    df_ratings = pd.read_csv(PATH_RATINGS, usecols=['userId', 'movieId', 'rating'])
    df_movies = pd.read_csv(PATH_MOVIES)
    
    print(f"Total de avaliações carregadas: {len(df_ratings)}")
    
    # --- FILTRAGEM PARA TESTES (Opção Didática) ---
    # Para o doutorado, explica que fazes uma amostragem para viabilizar o treino
    # Pegamos apenas os usuários mais ativos e filmes mais avaliados
    min_movie_ratings = 50
    min_user_ratings = 50
    
    filter_movies = df_ratings['movieId'].value_counts() > min_movie_ratings
    filter_movies = filter_movies[filter_movies].index.tolist()

    filter_users = df_ratings['userId'].value_counts() > min_user_ratings
    filter_users = filter_users[filter_users].index.tolist()

    df_ratings = df_ratings[
        (df_ratings['movieId'].isin(filter_movies)) & 
        (df_ratings['userId'].isin(filter_users))
    ].copy()
    
    print(f"Dados filtrados para treino: {len(df_ratings)} avaliações.")

    # --- ENCODING (Mapeamento de IDs para números de 0 a N) ---
    # As Redes Neurais precisam de índices sequenciais (0, 1, 2...), não IDs aleatórios (1, 50, 999)
    user_ids = df_ratings["userId"].unique().tolist()
    movie_ids = df_ratings["movieId"].unique().tolist()
    
    # Criamos dicionários para converter ID Real <-> ID da Rede
    user2user_encoded = {x: i for i, x in enumerate(user_ids)}
    movie2movie_encoded = {x: i for i, x in enumerate(movie_ids)}
    movie_encoded2movie = {i: x for i, x in enumerate(movie_ids)}
    
    df_ratings["user"] = df_ratings["userId"].map(user2user_encoded)
    df_ratings["movie"] = df_ratings["movieId"].map(movie2movie_encoded)
    
    num_users = len(user2user_encoded)
    num_movies = len(movie2movie_encoded)
    
    print(f"Número de Usuários únicos: {num_users}")
    print(f"Número de Filmes únicos: {num_movies}")
    
    return df_ratings, num_users, num_movies, movie2movie_encoded, movie_encoded2movie, df_movies

def criar_modelo_neural(num_users, num_movies):
    print("\n--- 2. Construindo a Rede Neural (Arquitetura NCF) ---")
    
    # Entrada: Qual é o utilizador? Qual é o filme?
    user_input = layers.Input(shape=(1,), name="user_input")
    movie_input = layers.Input(shape=(1,), name="movie_input")
    
    # Camada de Embedding: A "Magia"
    # Transforma um número inteiro (ID do filme) num vetor de 'EMBEDDING_SIZE' números
    # É aqui que a IA "aprende" o conceito do filme.
    user_embedding = layers.Embedding(num_users, EMBEDDING_SIZE, name="user_embedding")(user_input)
    movie_embedding = layers.Embedding(num_movies, EMBEDDING_SIZE, name="movie_embedding")(movie_input)
    
    # O Dot Product calcula a similaridade entre o vetor do utilizador e o do filme
    dot_product = layers.Dot(axes=2, name="dot_product")([user_embedding, movie_embedding])
    flatten = layers.Flatten()(dot_product)
    
    # Output: A nota prevista (entre 0 e 5, mas normalizamos ou usamos regressão direta)
    # Aqui usamos uma ativação sigmoid e multiplicamos por 5 para ficar na escala de rating
    output = layers.Dense(1, activation='sigmoid')(flatten)
    output = output * 5.5 # Pequeno truque para cobrir o range 0.5-5.0
    
    model = models.Model(inputs=[user_input, movie_input], outputs=output)
    
    model.compile(
        loss='mean_squared_error', 
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001)
    )
    
    return model

def treinar_e_salvar():
    # 1. Prepara os dados
    df, n_users, n_movies, m2m_enc, menc2m, df_movies_original = carregar_e_preparar_dados()
    
    # 2. Cria a rede
    modelo = criar_modelo_neural(n_users, n_movies)
    modelo.summary() # Mostra a estrutura para explicar na aula
    
    # 3. Treina
    print("\n--- 3. Iniciando Treinamento... (Vou tomar um café ) ---")
    x_train = [df["user"].values, df["movie"].values]
    y_train = df["rating"].values
    
    modelo.fit(
        x=x_train, 
        y=y_train, 
        batch_size=BATCH_SIZE, 
        epochs=NUM_EPOCHS, 
        validation_split=0.1,
        verbose=1
    )
    
    # 4. Extrair e Salvar os "Embeddings" (A Inteligência)
    # Não precisamos do modelo inteiro para recomendar, apenas dos vetores dos filmes!
    print("\n--- 4. Extraindo conhecimento (Embeddings) ---")
    movie_layer = modelo.get_layer('movie_embedding')
    movie_weights = movie_layer.get_weights()[0] # Matriz: [num_filmes, 50]
    
    # Normalizar os vetores (ajuda no cálculo de similaridade depois)
    movie_weights = movie_weights / np.linalg.norm(movie_weights, axis=1, keepdims=True)
    
    # Salvar tudo num arquivo pickle para o chatbot usar rápido
    dados_para_o_bot = {
        "embeddings": movie_weights,           # Os vetores matemáticos
        "map_id_to_idx": m2m_enc,             # Dicionário Real ID -> ID Rede
        "map_idx_to_id": menc2m,              # Dicionário ID Rede -> Real ID
        "movies_df": df_movies_original       # Títulos e Géneros
    }
    
    with open("cerebro_filmes.pkl", "wb") as f:
        pickle.dump(dados_para_o_bot, f)
        
    print("\nTREINO CONCLUÍDO! Arquivo 'cerebro_filmes.pkl' gerado.")

if __name__ == "__main__":
    treinar_e_salvar()