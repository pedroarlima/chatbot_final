# servicos_ia_personalidade_hibrido.py
# ==========================================
# SERVIÇOS DE RECOMENDAÇÃO HÍBRIDOS
# ==========================================
# Este arquivo implementa:
# 1. LLM Externo (Google Gemini) para gerar perguntas naturais
# 2. Coleta de Perfil via Conversa (não um formulário rígido)
# 3. Memória de Conversa (acumula respostas do usuário)
# 4. Predição de Ratings usando a Rede Neural Treinada
# 5. Recomendação de Filmes baseada no Perfil de Personalidade
# ==========================================

import os
import pickle
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from dotenv import load_dotenv
import google.generativeai as genai

# --- CONFIGURAÇÃO INICIAL ---
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# --- CARREGAMENTO DOS MODELOS E DADOS ---
print("--- Carregando Modelos e Dados ---")

# Carrega o modelo de Personalidade treinado
if not os.path.exists("modelo_personalidade_hibrido.keras"):
    raise FileNotFoundError("Arquivo 'modelo_personalidade_hibrido.keras' não encontrado. Execute 'treinar_personalidade_hibrido.py' primeiro.")

modelo_personalidade = keras.models.load_model("modelo_personalidade_hibrido.keras")
print("   > Modelo de Personalidade carregado")

# Carrega os encoders e escaladores
if not os.path.exists("encoders_hibrido.pkl"):
    raise FileNotFoundError("Arquivo 'encoders_hibrido.pkl' não encontrado.")

with open("encoders_hibrido.pkl", "rb") as f:
    encoders = pickle.load(f)

USER_ENCODER = encoders['user_encoder']
MAP_ID_TO_IDX = encoders['map_id_to_idx']
SCALER = encoders['scaler']
TAMANHO_EMBEDDING = encoders['tamanho_embedding']

# Carrega os embeddings dos filmes - fruto do treinamento prévio de outro modelo
if not os.path.exists("cerebro_filmes.pkl"):
    raise FileNotFoundError("Arquivo 'cerebro_filmes.pkl' não encontrado. Execute 'treinar_ia.py' primeiro.")

with open("cerebro_filmes.pkl", "rb") as f:
    dados_embeddings = pickle.load(f)

EMBEDDINGS_FILMES = dados_embeddings["embeddings"]
MOVIES_DF = dados_embeddings["movies_df"]

# Carrega o dataset de filmes
movies = pd.read_csv('movies.csv')
movies.columns = movies.columns.str.strip()

print("   > Encoders carregados")
print("   > Embeddings carregados")
print("   > Todos os modelos prontos!\n")

# --- MODELO GEMINI (LLM) ---
gemini_model = genai.GenerativeModel(
    model_name="models/gemini-2.0-flash-lite",
    generation_config={"temperature": 0.5}  # temperature = criatividade do modelo
)

# ==========================================
# FUNÇÃO 1: GERAR PERGUNTA EXPLORATÓRIA
# ==========================================

def gerar_pergunta_exploratoria(historico_conversas: list, num_pergunta: int) -> str:
    """
    Usa Google Gemini para gerar uma pergunta NATURAL que explore a personalidade.
    
    Args:
        historico_conversas: Lista com as respostas anteriores do usuário
        num_pergunta: Qual pergunta é esta (1ª, 2ª, 3ª, etc)
    
    Returns:
        Uma pergunta em Português, baseada no histórico
    """
    
    # Se é a primeira pergunta, começamos simples
    #if num_pergunta == 1:
    #    return "Olá! 🎬 Vamos descobrir filmes perfeitos para você.\nPara começar: *Qual é o seu filme favorito de todos os tempos?*"
    
    # Se já temos histórico, personalizamos a pergunta
    contexto = " | ".join(historico_conversas)
    
    prompt = f"""
    Você é um crítico de cinema simpático e curiosamente inteligente.
    O usuário já respondeu estas coisas sobre seus gostos:
    "{contexto}"
    
    Com base nisso, faça UMA pergunta seguinte curta, aberta e natural para continuar explorando o gosto dele.
    
    Regras:
    1. NÃO pergunte gêneros diretamente (tipo "Gosta de terror?").
    2. Pergunte sobre SENSAÇÕES, ritmo, complexidade, ou cenários.
    3. Exemplos bons: "Prefere finais felizes ou aqueles que deixam a pensar?", "Filmes rápidos ou lentos?", "Histórias realistas ou de fantasia?"
    4. Responda APENAS com a pergunta (sem explicações extras).
    5. Use Português.
    """
    
    try:
        response = gemini_model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        print(f"[Erro Gemini] {e}")
        # Fallback: perguntas genéricas se Gemini falhar
        perguntas_fallback = [
            "E qual tipo de *emoção* você procura em um filme? (Comédia, lágrimas, adrenalina, mistério?)",
            "Prefere filmes *rápidos e leves* ou *complexos e profundos*?",
            "Gosta mais de histórias *realistas* ou *fantásticas/imaginárias*?",
            "Qual é a característica mais importante para você em um filme? (Roteiro, efeitos, atores, direção?)"
        ]
        return perguntas_fallback[num_pergunta % len(perguntas_fallback)]

# ==========================================
# FUNÇÃO 2: EXTRAIR PERSONALIDADE DO TEXTO
# ==========================================

def extrair_personalidade_do_historico(historico_conversas: list) -> np.ndarray:
    """
    Usa Gemini para interpretar as respostas do usuário e ESTIMAR
    seus traços de personalidade Big Five (OCEAN).
    
    Cada traço é normalizado entre 0 e 1.
    
    Args:
        historico_conversas: Lista com todas as respostas anteriores
    
    Returns:
        Array com 5 números: [openness, agreeableness, emotional_stability, conscientiousness, extraversion]
    """
    
    contexto = " | ".join(historico_conversas)
    
    prompt = f"""
    Você é um psicólogo especializado em Big Five personality traits.
    
    Com base nestas respostas sobre gosto de cinema:
    "{contexto}"
    
    Estime os 5 traços de personalidade OCEAN do usuário.
    
    Cada traço deve ser um número ENTRE 0 E 1:
    - openness (0=prefere rotina, 1=gosta de novo)
    - agreeableness (0=independente/crítico, 1=cooperativo/empático)
    - emotional_stability (0=estressado/nervoso, 1=calmo/estável)
    - conscientiousness (0=desorganizado, 1=organizado/disciplinado)
    - extraversion (0=tímido/introvertido, 1=sociável/extrovertido)
    
    Retorne APENAS um JSON com esses 5 números. Exemplo:
    'openness':0.7,'agreeableness':0.6,'emotional_stability':0.8,'conscientiousness':0.5,'extraversion':0.6
    """
    
    try:
        response = gemini_model.generate_content(
            prompt,
            generation_config={"response_mime_type": "application/json"}
        )
        dados = json.loads(response.text)
        
        # Extrai na ordem correta (como no SCALER)
        pers_array = np.array([
            dados['openness'],
            dados['agreeableness'],
            dados['emotional_stability'],
            dados['conscientiousness'],
            dados['extraversion']
        ])
        
        return pers_array
    
    except Exception as e:
        print(f"[Erro ao extrair personalidade] {e}")
        # Se Gemini falhar, retorna um perfil "neutro"
        return np.array([0.5, 0.5, 0.5, 0.5, 0.5])

# ==========================================
# FUNÇÃO 3: RECOMENDAÇÃO COM MEMÓRIA
# ==========================================

def recomendar_com_perfil_personalidade(historico_conversas: list, user_id: int = 1):
    """
    O fluxo principal:
    1. Extrai personalidade do histórico de conversa
    2. Usa a Rede Neural para prever ratings para vários filmes
    3. Retorna os Top 5 com melhor previsão
    
    Args:
        historico_conversas: Lista com respostas anteriores do usuário
        user_id: ID fictício do usuário (para embeddings de usuário, se necessário)
    
    Returns:
        String formatada com as recomendações
    """
    
    if not historico_conversas:
        return "Desculpe, preciso de mais informações sobre seus gostos. Responda a mais perguntas!"
    
    print(f"\n[Recomendação] Analisando {len(historico_conversas)} respostas do usuário...")
    
    # 1. Extrai personalidade das respostas
    perfil_personalidade = extrair_personalidade_do_historico(historico_conversas)
    print(f"[Recomendação] Perfil detectado: {perfil_personalidade}")
    
    # 2. Prediz ratings para todos os filmes
    # Vamos iterar sobre os filmes no dataset
    movie_indices = list(range(len(EMBEDDINGS_FILMES)))[:100]  # Limitamos a 100 filmes para demo
    
    predicoes = []
    
    for movie_idx in movie_indices:
        try:
            # Prepara as entradas
            user_input = np.array([[user_id]])  # User ID fictício
            embedding_input = np.array([EMBEDDINGS_FILMES[movie_idx]])  # Embedding dos filmes
            personality_input = np.array([perfil_personalidade])  # Traços de personalidade
            
            # Prediz o rating
            rating_pred = modelo_personalidade.predict(
                [user_input, embedding_input, personality_input],
                verbose=0
            )[0][0]
            
            predicoes.append((movie_idx, rating_pred))
        
        except Exception as e:
            print(f"[Erro ao prever para filme {movie_idx}] {e}")
            continue
    
    # 3. Ordena e pega Top 5
    predicoes.sort(key=lambda x: x[1], reverse=True)
    top_5 = predicoes[:5]
    
    if not top_5:
        return "Desculpe, ocorreu um erro ao processar suas recomendações. Tente novamente!"
    
    # 4. Formata resposta
    resposta = "*FILMES RECOMENDADOS PARA VOCÊ:*\n\n"
    
    for rank, (movie_idx, rating_pred) in enumerate(top_5, 1):
        # Procura o filme no dataframe
        # Primeiro, preciso do Movie ID real
        movie_id_real = None
        for real_id, idx in MAP_ID_TO_IDX.items():
            if idx == movie_idx:
                movie_id_real = real_id
                break
        
        if movie_id_real is None:
            continue
        
        # Busca informações do filme
        filme_info = MOVIES_DF[MOVIES_DF['movieId'] == movie_id_real]
        
        if filme_info.empty:
            continue
        
        titulo = filme_info.iloc[0]['title']
        generos = filme_info.iloc[0]['genres']
        
        # Converte predição para porcentagem compatível com escala 0-5
        match_score = rating_pred / 5.0 * 100
        match_score = max(0, min(100, match_score))  # Limita entre 0 e 100
        
        resposta += f"{rank}. *{titulo}*\n"
        resposta += f"{generos}\n"
        resposta += f"Você provavelmente daria {rating_pred:.1f}/5\n\n"
    
    resposta += "_Calculado usando sua Rede Neural de Personalidade + Embeddings de Filmes._"
    return resposta

# ==========================================
# FUNÇÃO 4: EXPLICAÇÃO DO PERFIL (BÔNUS)
# ==========================================

def explicar_perfil(historico_conversas: list) -> str:
    """
    Usa Gemini para gerar um texto explicativo sobre a personalidade detectada.
    """
    
    perfil = extrair_personalidade_do_historico(historico_conversas)
    
    prompt = f"""
    Com base em um perfil Big Five:
    - Openness: {perfil[0]:.2f} (Curiosidade e Criatividade)
    - Agreeableness: {perfil[1]:.2f} (Empatia e Cooperação)
    - Emotional Stability: {perfil[2]:.2f} (Calma e Resiliência)
    - Conscientiousness: {perfil[3]:.2f} (Organização e Disciplina)
    - Extraversion: {perfil[4]:.2f} (Sociabilidade)
    
    Gere um texto curto (2-3 linhas) descrevendo o perfil da pessoa em Português.
    Seja criativo e personalizado.
    """
    
    try:
        response = gemini_model.generate_content(prompt)
        return response.text
    except:
        return "Seu perfil é único e complexo"