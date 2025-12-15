# main.py
from fastapi import FastAPI, Response
from pydantic import BaseModel
from telegram_sender import TelegramSender
from servicos_ia_v2 import recomendar_filmes_com_memoria # Importamos a nova função
import os
from servicos_ia_personalidade_hibrido import (
    gerar_pergunta_exploratoria,
    recomendar_com_perfil_personalidade,
    explicar_perfil
)

app = FastAPI(title="CineBot - Doutorado IA")
telegram_client = TelegramSender()

# --- MEMÓRIA RAM SIMPLES ---
# Dicionário onde a chave é o chat_id e o valor é uma lista de frases
# Ex: { 12345: ["gosto de ação", "mas quero algo comédia também"] }
conversa_usuarios = {}

class Chat(BaseModel):
    id: int
class Message(BaseModel):
    chat: Chat
    text: str | None = None
class TelegramUpdate(BaseModel):
    message: Message | None = None

MSG_BOAS_VINDAS = (
    "Olá! Vamos descobrir o filme perfeito para você?\n"
    "Eu aprendo sobre você enquanto a gente conversa! Não é golpe nem bruxaria, pode confiar! Diga o que gosta, e a cada mensagem vou refinando meu conhecimento a seu respeito. Depois, eu e sugiro alguns filmes que talvez goste, baseados no que aprendi sobre sua personaidade.\n\n"
    "Algumas dicas para começar:\n"
    "Diga /reset a qualquer momento para apagar tudo que aprendi\n"
    "Diga /perfil para ver a análise anterior da sua personalidade\n"
    "Diga /start para recomecarmos\n\n"
    
    "Podemos começar quando e como quiser: você pode me contar algo que você goste, ou como está se sentindo agora? Ou, se preferir, ja pode me falar um gênero ou um filme que adore! Sinta-se livre!"
)

MSG_CARREGANDO = (
    "Deixa eu refletir sobre seus gostos aqui...\n"
    
)

MSG_RESET = (
    "Memória apagada!\n"
    "Podemos começar um novo tema! Digite /reset para iniciarmos novamente"
)

# ==========================================
# FUNÇÕES AUXILIARES
# ==========================================


def adicionar_resposta(chat_id: int, texto: str):
    """Adiciona a resposta do usuário ao histórico."""
    #if chat_id not in conversa_usuarios:
    #    inicializar_usuario(chat_id)
    
    #conversa_usuarios[chat_id]["conversas"].append(texto)
    conversa_usuarios[chat_id].append(texto)
    #conversa_usuarios[chat_id]["contador_perguntas"] += 1

def obter_historico(chat_id: int) -> list:
    """Retorna o histórico de respostas do usuário."""
    if chat_id not in conversa_usuarios:
        return []
    return conversa_usuarios[chat_id]

# ==========================================
# ROTA PRINCIPAL DO WEBHOOK
# ==========================================
@app.post("/webhook")
async def telegram_webhook(update: TelegramUpdate):
    if not update.message or not update.message.text:
        return Response(status_code=200)

    chat_id = update.message.chat.id
    texto = update.message.text
    
    # 1. Comando de Reset (Limpar a memória)
    if texto == "/reset":
        """Apaga memória e recomeça."""
        #resetar_usuario(chat_id)
        conversa_usuarios[chat_id] = []
        telegram_client.send_message(chat_id, MSG_RESET)
        return Response(status_code=200)

    # 2. Comando Start
    if texto == "/start":
        conversa_usuarios[chat_id] = [] # Garante memória limpa ao começar
        telegram_client.send_message(chat_id, MSG_BOAS_VINDAS)
        return Response(status_code=200)
        
    
    if texto == "/perfil":
        """Mostra análise do perfil de personalidade do usuário."""
        historico = obter_historico(chat_id)
        
        if len(historico) < 2:
            telegram_client.send_message(
                chat_id,
                "Preciso de mais respostas para analisar seu perfil. Vamos ser mais diretos: me diga um filme que você adore?"
            )
            return Response(status_code=200)
        
        try:
            analise = explicar_perfil(historico)
            resposta = f"*Análise do Seu Perfil:*\n\n{analise}\n\n_Diga /reset para apagar\nDiga /start para recomeçar\n_"
            telegram_client.send_message(chat_id, resposta)
        except Exception as e:
            print(f"[Erro ao explicar perfil] {e}")
            telegram_client.send_message(chat_id, "Erro ao analisar perfil. Tente novamente!")
        
        return Response(status_code=200)
    
    # ==========================================
    # SEÇÃO 2: FLUXO NORMAL DE CONVERSA
    # ==========================================
    
    # Se o usuário nunca conversou, inicializa
    if chat_id not in conversa_usuarios:
        conversa_usuarios[chat_id] = []
        telegram_client.send_message(chat_id, MSG_BOAS_VINDAS)
        return Response(status_code=200)
    
    # Adiciona a resposta do usuário ao histórico
    adicionar_resposta(chat_id, texto)
    
    historico = obter_historico(chat_id)
    num_respostas = len(historico)
    
    print(f"[Histórico] {num_respostas} respostas acumuladas")
    
    # ==========================================
    # DECISÃO: PERGUNTAR OU RECOMENDAR?
    # ==========================================
    
    LIMITE_PERGUNTAS = 5  # Quantas perguntas fazer antes de recomendar
    
    if num_respostas < LIMITE_PERGUNTAS:
        # --- FASE 1: ENTREVISTA ---
        # Ainda estamos coletando informações sobre o gosto do usuário
        
        print(f"[Fase] Entrevista ({num_respostas}/{LIMITE_PERGUNTAS})")
        
        # Avisa que está pensando
        telegram_client.send_message(chat_id, MSG_CARREGANDO) 
        
        try:
            # LLM gera a próxima pergunta baseada no histórico
            proxima_pergunta = gerar_pergunta_exploratoria(
                historico,
                num_pergunta=num_respostas + 1
            )
            
            # Envia a pergunta
            telegram_client.send_message(chat_id, proxima_pergunta)
            
        except Exception as e:
            print(f"[Erro ao gerar pergunta] {e}")
            telegram_client.send_message(
                chat_id,
                "Desculpe, ocorreu um erro. Tente novamente!"
            )
    
    else:
        # --- FASE 2: RECOMENDAÇÃO ---
                
        print(f"[Fase] Recomendação (Histórico: {num_respostas} respostas)")
        
        # Avisa que está processando
        telegram_client.send_message(chat_id, MSG_CARREGANDO)
        
        try:
            # É aqui onde passamos o historico do usuario como parte do que ee precisa para gerar a recomendação
            # E recebemos a recomendação de volta
            recomendacao = recomendar_com_perfil_personalidade(historico)
            
            # Envia as recomendações
            telegram_client.send_message(chat_id, recomendacao)
                    
        except Exception as e:
            print(f"[Erro ao recomendar] {e}")
            telegram_client.send_message(
                chat_id,
                "Desculpe, ocorreu um erro ao processar as recomendações. Tente /reset para recomeçar!"
            )
    
    return Response(status_code=200)
