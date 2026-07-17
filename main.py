import asyncio
import os
import sys
import numpy as np
import cv2
import mss
import pyaudio
from google import genai
from google.genai import types

# Vérification de la clé API
if "GEMINI_API_KEY" not in os.environ:
    print("Erreur : La variable d'environnement GEMINI_API_KEY n'est pas définie.")
    sys.exit(1)

# Configuration de la capture d'écran et de la réduction de taille pour optimiser la bande passante
FPS = 1  # 1 image par seconde suffit largement pour du coaching stratégique
TARGET_WIDTH = 1024
TARGET_HEIGHT = 576

async def send_screen_stream(session):
    """Capte l'écran principal et envoie les images à Gemini en continu."""
    print("-> Démarrage de la capture d'écran...")
    with mss.mss() as sct:
        # Sélectionne le moniteur principal
        monitor = sct.monitors[1]
        
        while True:
            try:
                # Capture de l'écran
                screen_shot = sct.grab(monitor)
                img = np.array(screen_shot)
                
                # Convertit BGRA (format mss) en BGR (format OpenCV)
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                # Redimensionnement pour fluidifier l'envoi
                img = cv2.resize(img, (TARGET_WIDTH, TARGET_HEIGHT))
                
                # Encodage en JPEG
                _, jpeg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 75])
                jpeg_bytes = jpeg.tobytes()
                
                # Envoi de la frame au format attendu par l'API Live
                await session.send(
                    input={"data": jpeg_bytes, "mime_type": "image/jpeg"},
                    end_of_turn=False
                )
                
                await asyncio.sleep(1 / FPS)
            except Exception as e:
                print(f"Erreur lors de l'envoi de l'écran : {e}")
                await asyncio.sleep(1)

async def receive_audio_stream(session):
    """Reçoit le flux audio de Gemini et le joue en temps réel."""
    print("-> Initialisation du flux audio de sortie...")
    p = pyaudio.PyAudio()
    
    # L'API Gemini Live retourne généralement de l'audio PCM à 24kHz, 1 canal (Mono), 16-bit
    audio_stream = p.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=24000,
        output=True
    )
    
    print("-> Prêt ! Le coach vous écoute et vous regarde.")
    try:
        async for response in session.receive():
            server_content = response.server_content
            if server_content and server_content.model_turn:
                for part in server_content.model_turn.parts:
                    # Vérifie si la partie reçue contient des données audio de type PCM
                    if part.inline_data and part.inline_data.mime_type.startswith("audio/pcm"):
                        audio_stream.write(part.inline_data.data)
    except asyncio.CancelledError:
        pass
    except Exception as e:
        print(f"Erreur lors de la réception audio : {e}")
    finally:
        audio_stream.stop_stream()
        audio_stream.close()
        p.terminate()

async def main():
    # Initialisation du client GenAI de Google
    client = genai.Client()
    
    # Configuration de la session Live
    config = types.LiveConnectConfig(
        response_modalities=[types.LiveModality.AUDIO], # On demande un retour uniquement AUDIO
        system_instruction=types.Content(
            parts=[
                types.Part.from_text(
                    "Tu es un coach expert du jeu Starcraft 2. Ton but est de regarder l'écran "
                    "du joueur en temps réel et de le coacher spécifiquement sur la carte arcade "
                    "'Kerrigan Survival 2'. Donne des conseils stratégiques en temps réel, commente ses "
                    "actions, préviens-le des dangers et sois dynamique. Parle exclusivement en français."
                )
            ]
        )
    )
    
    # Le modèle gemini-2.0-flash est le modèle standard optimisé pour l'API Multimodal Live
    model_id = "gemini-2.0-flash"
    
    print(f"Connexion à Gemini Live avec le modèle {model_id}...")
    async with client.aio.live.connect(model=model_id, config=config) as session:
        print("Connexion réussie ! Lancement du coaching.")
        # Exécution simultanée des deux boucles asynchrones
        await asyncio.gather(
            send_screen_stream(session),
            receive_audio_stream(session)
        )

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nSession de coaching interrompue par l'utilisateur.")