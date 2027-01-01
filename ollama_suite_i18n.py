"""
Traductions de l'interface d'Ollama Suite (Français, Español, English).

Ce fichier doit se trouver dans le même dossier que ollama-suite-0.76.py.

Utilisation :
    from ollama_suite_i18n import t, set_language
    set_language("es")
    t("tab_config")                      # -> "  ⚙ Configuración  "
    t("status_installed_ok", model="x")  # les {champs} sont remplacés

Pour ajouter une langue : ajouter son code dans LANGUAGES et recopier un bloc
de TRANSLATIONS (toutes les clés du bloc « fr » doivent exister). Une clé
manquante retombe sur le français, puis sur le nom de la clé.
"""

# Langues proposées dans l'onglet Configuration : code -> nom (dans sa propre langue)
LANGUAGES = {"fr": "Français", "es": "Español", "en": "English"}
DEFAULT_LANGUAGE = "fr"

_current = DEFAULT_LANGUAGE


def set_language(code):
    """Choisit la langue active (ignorée si le code est inconnu)."""
    global _current
    if code in TRANSLATIONS:
        _current = code


def get_language():
    """Renvoie le code de la langue active."""
    return _current


def t(key, **kwargs):
    """Texte traduit dans la langue active ; les {champs} sont remplacés par kwargs."""
    text = TRANSLATIONS.get(_current, {}).get(key)
    if text is None:
        text = TRANSLATIONS[DEFAULT_LANGUAGE].get(key, key)
    if kwargs:
        try:
            return text.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            return text
    return text


TRANSLATIONS = {
    # ======================================================================
    # FRANÇAIS
    # ======================================================================
    "fr": {
        # --- Général ---
        "tab_chat": "  💬 Chat  ",
        "tab_install": "  🛠 Installation  ",
        "tab_config": "  ⚙ Configuration  ",
        "tab_about": "  À propos...  ",
        "unit_gb": "Go",
        "unit_mb": "Mo",
        "decimal_sep": ",",
        "info_line": "Taille : {size}   |   Contexte : {ctx}   |   Créativité : {temp}",
        "error_title": "Erreur",

        # Consigne envoyée au modèle pour qu'il réponde dans la langue de l'interface
        "system_prompt": "Tu es un assistant serviable. Réponds toujours en français, même si la question "
                         "est posée dans une autre langue ou si un document joint est rédigé dans une autre langue.",

        # --- Onglet Chat ---
        "conversations": "Conversations",
        "model_label": "Modèle :",
        "manage_models": "Gestion des modèles",
        "gpu_monitor": "Surveillance du GPU",
        "you": "Vous",
        "assistant": "Assistant",
        "untitled": "Sans titre",
        "conversation": "Conversation",
        "interrupted": "[Réponse interrompue]",
        "ollama_error": "[Erreur Ollama: {err}]",
        "cannot_load_chat": "Impossible de charger la conversation : {err}",

        "status_ready": "Prêt",
        "status_ollama_error": "Erreur connexion Ollama",
        "status_no_model": "Aucun modèle trouvé dans Ollama",
        "status_downloading": "Téléchargement de {model} en cours...",
        "status_installed_ok": "Modèle {model} installé avec succès !",
        "status_download_error": "Erreur lors du téléchargement de {model}",
        "status_download_stopped": "Téléchargement de {model} interrompu",
        "status_deleted": "Modèle {model} supprimé",
        "status_delete_error": "Erreur lors de la suppression de {model}",

        # --- Pièces jointes ---
        "attached": "Fichier joint : {name}",
        "select_file": "Sélectionner un fichier",
        "ft_all": "Tous les fichiers supportés",
        "ft_text": "Fichiers texte",
        "ft_images": "Images",
        "ft_pdf": "Documents PDF",
        "file_content": "Contenu de {name}",
        "pdf_content": "Contenu PDF ({name})",
        "pdf_no_pypdf": "[Fichier PDF attaché : {name} (pypdf non installé)]",
        "cannot_read": "Impossible de lire « {name} » : {err}",

        # --- Surveillance du GPU ---
        "gpu_no_tool": "Ni nvtop ni rocm-smi n'est installé.",
        "gpu_press_enter": "Entrée pour fermer",
        "gpu_launch_error": "Impossible de lancer la surveillance GPU : {err}",

        # --- Gestionnaire de modèles ---
        "dlg_title": "Gestionnaire de modèles Ollama",
        "vram_detecting": "Détection de la mémoire vidéo...",
        "vram_igpu": "GPU intégré (iGPU) détecté",
        "vram_reserved": " — mémoire vidéo réservée : {size} Go",
        "vram_detected": "Mémoire vidéo (VRAM) détectée : {size} Go",
        "vram_none": "Aucune VRAM détectée — exécution sur processeur seul",
        "show_all": "Afficher tous les modèles (7B-8B et 3B-4B)",
        "profile_all": "Tous les modèles sont affichés.",
        "profile_small": "Modèles légers 3B-4B recommandés (VRAM < 8 Go, iGPU ou processeur seul).",
        "profile_large": "Modèles 7B-8B recommandés (VRAM ≥ 8 Go).",
        "close": "Fermer",
        "install_log": "Journal d'installation",
        "installed_tag": "[ Installé ]",
        "not_installed_tag": "[ Non installé ]",
        "download": "Télécharger",
        "delete": "Supprimer",
        "stop": "■ Stop",
        "model_in_use_title": "Modèle utilisé",
        "model_in_use": "{model} est en train de répondre. Interrompez la réponse avant de le supprimer.",
        "delete_title": "Supprimer le modèle",
        "delete_confirm": "Supprimer définitivement {model} ?\nIl faudra le retélécharger pour le réutiliser.",
        "log_deleted": "✔ {model} supprimé.",
        "log_delete_failed": "✘ Échec de la suppression de {model} : {err}",
        "log_installed": "✔ {model} installé.",
        "log_failed": "✘ Échec du téléchargement de {model} : {err}",
        "log_cancelled": "■ Téléchargement de {model} interrompu.",

        "model_desc_mistral:7b": "Modèle généraliste performant, idéal pour le français.",
        "model_desc_qwen2.5-coder:7b": "Spécialisé dans la génération et l'analyse de code informatique.",
        "model_desc_llama3.1:8b": "Modèle polyvalent développé par Meta, excellent pour le raisonnement général.",
        "model_desc_minicpm-v:latest": "Modèle multimodal ultra-léger, capable d'analyser et de décrire des images.",
        "model_desc_deepseek-r1:8b": "Modèle axé sur le raisonnement logique avancé et la résolution de problèmes complexes.",
        "model_desc_llava:7b": "Modèle visuel et textuel permettant d'interagir et de poser des questions sur des images.",
        "model_desc_qwen3:8b": "Modèle polyvalent pour le raisonnement, la compréhension et la génération de contenus structurés.",
        "model_desc_qwen3:4b": "Version compacte de Qwen3 (≈ 2,5 Go) : bon raisonnement et rédaction structurée avec peu de mémoire.",
        "model_desc_qwen2.5-coder:3b": "Petit modèle spécialisé en code (≈ 1,9 Go) : génération, explication et correction de programmes.",
        "model_desc_llama3.2:3b": "Modèle léger de Meta (≈ 2 Go), rapide et polyvalent pour les questions et résumés courants.",
        "model_desc_deepseek-r1:1.5b": "Modèle de raisonnement ultra-léger (≈ 1,1 Go), adapté aux machines modestes ou sans GPU.",
        "model_desc_gemma3:4b": "Modèle de Google (≈ 3,3 Go), multilingue, capable aussi de décrire des images.",
        "model_desc_moondream:latest": "Modèle visuel minuscule (≈ 1,7 Go) pour décrire des images et répondre à des questions simples.",

        # --- Onglet Installation ---
        "system_state": "État du système — utilisateur : {user}",
        "row_ollama": "1. Ollama",
        "row_groups": "2. Groupes render / video",
        "row_gpu": "    Compatibilité GPU",
        "row_rocm": "    ROCm",
        "row_vulkan": "    Vulkan",
        "row_usage": "    Ollama utilise",
        "analyzing": "Analyse en cours...",
        "btn_install": "1. Installer ou mettre\nà jour Ollama",
        "btn_groups": "2. Groupes\n(render, video)",
        "btn_gpu": "3. Config GPU AMD\n(ROCm / Vulkan)",
        "btn_check": "4. Vérifier\nle Service",
        "btn_reset": "Réinitialiser\nGPU",
        "log_label": "Journal d'exécution :",
        "log_ready": "Prêt. Suivez les étapes de gauche à droite.",

        "st_analysis_error": "Erreur d'analyse : {err}",
        "st_installed_active": "✔ Installé — service actif",
        "st_installed_service": "⚠ Installé — service {state}",
        "st_service_missing": "introuvable",
        "st_not_installed": "✘ Non installé",
        "st_groups_ok": "✔ Déclarés et actifs dans la session",
        "st_groups_relog": "⚠ Déclarés — fermez la session pour les activer",
        "st_groups_partial": "⚠ Partiel : seulement {groups}",
        "st_groups_none": "✘ Non déclarés",
        "st_no_amd": "✘ Aucun GPU AMD détecté",
        "st_polaris": "✔ GPU AMD Polaris (RX 4xx/5xx) — Vulkan recommandé (ROCm non supporté)",
        "st_igpu": "✔ iGPU AMD — Vulkan recommandé (ROCm non supporté)",
        "st_rdna": "✔ GPU dédié AMD RDNA — ROCm recommandé",
        "st_unknown_gpu": "⚠ GPU AMD non identifié",
        "st_inst_enabled": "✔ Installé — activé",
        "st_inst_disabled": "⚠ Installé — non activé",
        "st_to_configure": " (à configurer, bouton 3)",
        "st_enabled_missing": "⚠ Activé mais non installé",
        "st_neither": "✘ Non installé — non activé",
        "st_no_model_loaded": "— Aucun modèle chargé (lancez une question dans l'onglet Chat)",
        "st_cpu_only": "CPU seul",
        "st_unreachable": "✘ Serveur Ollama injoignable",

        "log_exception": "[EXCEPTION] {err}",
        "log_install_start": ">>> Installation / mise à jour d'Ollama...",
        "log_install_ok": "[SUCCÈS] Ollama est installé et à jour !",
        "log_install_err": "[ERREUR] Fin avec le code {code}.",
        "log_duplicates": "[ATTENTION] Plusieurs binaires « ollama » sont présents :",
        "log_version": "    {path}  (version {version})",
        "log_duplicates_hint": "Un ancien binaire peut masquer le nouveau dans le terminal (« client version is ... »).",
        "log_groups_start": ">>> Ajout de '{user}' aux groupes 'render' et 'video'...",
        "log_groups_ok": "[SUCCÈS] Utilisateur '{user}' ajouté aux groupes.",
        "log_groups_err": "[ERREUR] Échec de modification : {err}",
        "relog_title": "Redémarrage requis",
        "relog_message": "Fermez votre session pour valider les groupes.",
        "log_gpu_start": ">>> Analyse du GPU AMD et configuration (ROCm vs Vulkan)...",
        "log_lspci_err": "[ERREUR] Impossible d'exécuter lspci : {err}",
        "log_no_amd": "[INFO] Aucun GPU AMD détecté sur ce système.",
        "log_gpu_kind": "[INFO] Type de GPU détecté : {kind}",
        "log_polaris": "[INFO] GPU Polaris (RX 4xx/5xx) détecté : ROCm non supporté. Activation de **Vulkan** (OLLAMA_VULKAN=1)...",
        "log_vulkan_driver": "[INFO] Pilote Vulkan requis : sudo apt install mesa-vulkan-drivers vulkan-tools (ou équivalent).",
        "log_igpu": "[INFO] iGPU AMD détecté (ROCm non supporté). Activation de **Vulkan** (OLLAMA_VULKAN=1, OLLAMA_IGPU_ENABLE=1)...",
        "log_unknown_gpu": "[INFO] GPU AMD non identifié : aucune configuration appliquée. Utilisez « Réinitialiser GPU » si besoin.",
        "log_rocm": "[INFO] GPU AMD compatible ROCm détecté. **Désactivation de Vulkan** et configuration de ROCm...",
        "log_rdna2": "[INFO] Application du correctif HSA_OVERRIDE_GFX_VERSION=10.3.0 pour RDNA2.",
        "log_gpu_ok": "[SUCCÈS] Configuration GPU appliquée avec succès et service redémarré !",
        "log_gpu_err": "[ERREUR] Échec de la configuration : {err}",
        "log_pkexec_hint": "[AIDE] L'authentification administrateur a échoué ou a été annulée.\n"
                           "       Saisissez le mot de passe dans la fenêtre polkit, ou vérifiez qu'un agent\n"
                           "       polkit tourne (ex. lxpolkit, polkit-gnome) et que votre compte est administrateur.",
        "log_reset_start": ">>> Réinitialisation de la configuration GPU d'Ollama...",
        "log_reset_ok": "[SUCCÈS] Configuration GPU supprimée, service redémarré avec les réglages par défaut.",
        "log_reset_err": "[ERREUR] Échec de la réinitialisation : {err}",
        "log_check_start": ">>> Vérification du service système...",
        "log_engine_state": "• État du moteur : {state}",
        "log_service_missing": "Service 'ollama' introuvable.",

        # --- Onglet Configuration ---
        "ctx_box": "Contexte (mémoire de la conversation)",
        "temp_box": "Créativité (température)",
        "lang_box": "Langue",
        "lang_hint": "Langue de l'interface. Le Chat répondra aussi dans cette langue.",
        "tokens": "tokens",
        "ctx_desc_2048": "Rapide et économe en mémoire (vive ou vidéo) : "
                         "conversations courtes à moyennes.",
        "ctx_desc_4096": "Mémoire de conversation doublée (longs échanges, documents joints), "
                         "mais davantage de mémoire utilisée.",
        "temp_name_0.5": "Précise",
        "temp_name_0.7": "Équilibrée",
        "temp_name_1.0": "Créative",
        "temp_desc_0.5": "Réponses sobres et stables : idéal pour les faits, le code et les résumés.",
        "temp_desc_0.7": "Bon compromis entre fiabilité et variété : le réglage le plus courant.",
        "temp_desc_1.0": "Réponses plus variées et imaginatives (idées, histoires), "
                         "mais davantage de risques d'erreurs.",

        # --- Onglet À propos ---
        "about_description": "Installation d'Ollama et discussion avec les modèles locaux.",
        "about_version": "Version {version}",
        "about_author": "Auteur : {author}",
        "about_license": "Licence : {license}",
    },

    # ======================================================================
    # ESPAÑOL
    # ======================================================================
    "es": {
        # --- General ---
        "tab_chat": "  💬 Chat  ",
        "tab_install": "  🛠 Instalación  ",
        "tab_config": "  ⚙ Configuración  ",
        "tab_about": "  Acerca de...  ",
        "unit_gb": "GB",
        "unit_mb": "MB",
        "decimal_sep": ",",
        "info_line": "Tamaño: {size}   |   Contexto: {ctx}   |   Creatividad: {temp}",
        "error_title": "Error",

        "system_prompt": "Eres un asistente servicial. Responde siempre en español, aunque la pregunta "
                         "esté formulada en otro idioma o el documento adjunto esté redactado en otro idioma.",

        # --- Pestaña Chat ---
        "conversations": "Conversaciones",
        "model_label": "Modelo:",
        "manage_models": "Gestión de modelos",
        "gpu_monitor": "Monitor de GPU",
        "you": "Tú",
        "assistant": "Asistente",
        "untitled": "Sin título",
        "conversation": "Conversación",
        "interrupted": "[Respuesta interrumpida]",
        "ollama_error": "[Error de Ollama: {err}]",
        "cannot_load_chat": "No se puede cargar la conversación: {err}",

        "status_ready": "Listo",
        "status_ollama_error": "Error de conexión con Ollama",
        "status_no_model": "No se ha encontrado ningún modelo en Ollama",
        "status_downloading": "Descargando {model}...",
        "status_installed_ok": "¡Modelo {model} instalado correctamente!",
        "status_download_error": "Error al descargar {model}",
        "status_download_stopped": "Descarga de {model} interrumpida",
        "status_deleted": "Modelo {model} eliminado",
        "status_delete_error": "Error al eliminar {model}",

        # --- Archivos adjuntos ---
        "attached": "Archivo adjunto: {name}",
        "select_file": "Seleccionar un archivo",
        "ft_all": "Todos los archivos compatibles",
        "ft_text": "Archivos de texto",
        "ft_images": "Imágenes",
        "ft_pdf": "Documentos PDF",
        "file_content": "Contenido de {name}",
        "pdf_content": "Contenido PDF ({name})",
        "pdf_no_pypdf": "[Archivo PDF adjunto: {name} (pypdf no instalado)]",
        "cannot_read": "No se puede leer «{name}»: {err}",

        # --- Monitor de GPU ---
        "gpu_no_tool": "No están instalados ni nvtop ni rocm-smi.",
        "gpu_press_enter": "Pulse Intro para cerrar",
        "gpu_launch_error": "No se puede iniciar el monitor de GPU: {err}",

        # --- Gestor de modelos ---
        "dlg_title": "Gestor de modelos de Ollama",
        "vram_detecting": "Detectando la memoria de vídeo...",
        "vram_igpu": "GPU integrada (iGPU) detectada",
        "vram_reserved": " — memoria de vídeo reservada: {size} GB",
        "vram_detected": "Memoria de vídeo (VRAM) detectada: {size} GB",
        "vram_none": "No se ha detectado VRAM — ejecución solo en el procesador",
        "show_all": "Mostrar todos los modelos (7B-8B y 3B-4B)",
        "profile_all": "Se muestran todos los modelos.",
        "profile_small": "Modelos ligeros 3B-4B recomendados (VRAM < 8 GB, iGPU o solo procesador).",
        "profile_large": "Modelos 7B-8B recomendados (VRAM ≥ 8 GB).",
        "close": "Cerrar",
        "install_log": "Registro de instalación",
        "installed_tag": "[ Instalado ]",
        "not_installed_tag": "[ No instalado ]",
        "download": "Descargar",
        "delete": "Eliminar",
        "stop": "■ Detener",
        "model_in_use_title": "Modelo en uso",
        "model_in_use": "{model} está respondiendo. Interrumpa la respuesta antes de eliminarlo.",
        "delete_title": "Eliminar el modelo",
        "delete_confirm": "¿Eliminar definitivamente {model}?\nHabrá que volver a descargarlo para usarlo.",
        "log_deleted": "✔ {model} eliminado.",
        "log_delete_failed": "✘ Error al eliminar {model}: {err}",
        "log_installed": "✔ {model} instalado.",
        "log_failed": "✘ Error al descargar {model}: {err}",
        "log_cancelled": "■ Descarga de {model} interrumpida.",

        "model_desc_mistral:7b": "Modelo generalista de buen rendimiento, ideal para el francés.",
        "model_desc_qwen2.5-coder:7b": "Especializado en generar y analizar código informático.",
        "model_desc_llama3.1:8b": "Modelo polivalente de Meta, excelente para el razonamiento general.",
        "model_desc_minicpm-v:latest": "Modelo multimodal ultraligero, capaz de analizar y describir imágenes.",
        "model_desc_deepseek-r1:8b": "Modelo orientado al razonamiento lógico avanzado y a problemas complejos.",
        "model_desc_llava:7b": "Modelo visual y textual para hacer preguntas sobre imágenes.",
        "model_desc_qwen3:8b": "Modelo polivalente para razonar, comprender y generar contenidos estructurados.",
        "model_desc_qwen3:4b": "Versión compacta de Qwen3 (≈ 2,5 GB): buen razonamiento y redacción estructurada con poca memoria.",
        "model_desc_qwen2.5-coder:3b": "Pequeño modelo especializado en código (≈ 1,9 GB): genera, explica y corrige programas.",
        "model_desc_llama3.2:3b": "Modelo ligero de Meta (≈ 2 GB), rápido y polivalente para preguntas y resúmenes habituales.",
        "model_desc_deepseek-r1:1.5b": "Modelo de razonamiento ultraligero (≈ 1,1 GB), para equipos modestos o sin GPU.",
        "model_desc_gemma3:4b": "Modelo de Google (≈ 3,3 GB), multilingüe, capaz también de describir imágenes.",
        "model_desc_moondream:latest": "Modelo visual diminuto (≈ 1,7 GB) para describir imágenes y responder preguntas sencillas.",

        # --- Pestaña Instalación ---
        "system_state": "Estado del sistema — usuario: {user}",
        "row_ollama": "1. Ollama",
        "row_groups": "2. Grupos render / video",
        "row_gpu": "    Compatibilidad GPU",
        "row_rocm": "    ROCm",
        "row_vulkan": "    Vulkan",
        "row_usage": "    Ollama utiliza",
        "analyzing": "Analizando...",
        "btn_install": "1. Instalar o\nactualizar Ollama",
        "btn_groups": "2. Grupos\n(render, video)",
        "btn_gpu": "3. Config. GPU AMD\n(ROCm / Vulkan)",
        "btn_check": "4. Verificar\nel servicio",
        "btn_reset": "Restablecer\nGPU",
        "log_label": "Registro de ejecución:",
        "log_ready": "Listo. Siga los pasos de izquierda a derecha.",

        "st_analysis_error": "Error de análisis: {err}",
        "st_installed_active": "✔ Instalado — servicio activo",
        "st_installed_service": "⚠ Instalado — servicio {state}",
        "st_service_missing": "no encontrado",
        "st_not_installed": "✘ No instalado",
        "st_groups_ok": "✔ Declarados y activos en la sesión",
        "st_groups_relog": "⚠ Declarados — cierre la sesión para activarlos",
        "st_groups_partial": "⚠ Parcial: solo {groups}",
        "st_groups_none": "✘ No declarados",
        "st_no_amd": "✘ No se ha detectado ninguna GPU AMD",
        "st_polaris": "✔ GPU AMD Polaris (RX 4xx/5xx) — Vulkan recomendado (ROCm no compatible)",
        "st_igpu": "✔ iGPU AMD — Vulkan recomendado (ROCm no compatible)",
        "st_rdna": "✔ GPU dedicada AMD RDNA — ROCm recomendado",
        "st_unknown_gpu": "⚠ GPU AMD no identificada",
        "st_inst_enabled": "✔ Instalado — activado",
        "st_inst_disabled": "⚠ Instalado — no activado",
        "st_to_configure": " (por configurar, botón 3)",
        "st_enabled_missing": "⚠ Activado pero no instalado",
        "st_neither": "✘ No instalado — no activado",
        "st_no_model_loaded": "— Ningún modelo cargado (haga una pregunta en la pestaña Chat)",
        "st_cpu_only": "solo CPU",
        "st_unreachable": "✘ Servidor de Ollama inaccesible",

        "log_exception": "[EXCEPCIÓN] {err}",
        "log_install_start": ">>> Instalación / actualización de Ollama...",
        "log_install_ok": "[ÉXITO] ¡Ollama está instalado y actualizado!",
        "log_install_err": "[ERROR] Finalizó con el código {code}.",
        "log_duplicates": "[ATENCIÓN] Hay varios binarios «ollama»:",
        "log_version": "    {path}  (versión {version})",
        "log_duplicates_hint": "Un binario antiguo puede ocultar el nuevo en el terminal («client version is ...»).",
        "log_groups_start": ">>> Añadiendo '{user}' a los grupos 'render' y 'video'...",
        "log_groups_ok": "[ÉXITO] Usuario '{user}' añadido a los grupos.",
        "log_groups_err": "[ERROR] No se ha podido modificar: {err}",
        "relog_title": "Reinicio de sesión necesario",
        "relog_message": "Cierre la sesión para validar los grupos.",
        "log_gpu_start": ">>> Análisis de la GPU AMD y configuración (ROCm o Vulkan)...",
        "log_lspci_err": "[ERROR] No se puede ejecutar lspci: {err}",
        "log_no_amd": "[INFO] No se ha detectado ninguna GPU AMD en este sistema.",
        "log_gpu_kind": "[INFO] Tipo de GPU detectado: {kind}",
        "log_polaris": "[INFO] GPU Polaris (RX 4xx/5xx) detectada: ROCm no compatible. Activando **Vulkan** (OLLAMA_VULKAN=1)...",
        "log_vulkan_driver": "[INFO] Controlador Vulkan necesario: sudo apt install mesa-vulkan-drivers vulkan-tools (o equivalente).",
        "log_igpu": "[INFO] iGPU AMD detectada (ROCm no compatible). Activando **Vulkan** (OLLAMA_VULKAN=1, OLLAMA_IGPU_ENABLE=1)...",
        "log_unknown_gpu": "[INFO] GPU AMD no identificada: no se ha aplicado ninguna configuración. Use «Restablecer GPU» si es necesario.",
        "log_rocm": "[INFO] GPU AMD compatible con ROCm. **Desactivando Vulkan** y configurando ROCm...",
        "log_rdna2": "[INFO] Aplicando la corrección HSA_OVERRIDE_GFX_VERSION=10.3.0 para RDNA2.",
        "log_gpu_ok": "[ÉXITO] ¡Configuración de GPU aplicada y servicio reiniciado!",
        "log_gpu_err": "[ERROR] La configuración ha fallado: {err}",
        "log_pkexec_hint": "[AYUDA] La autenticación de administrador ha fallado o se ha cancelado.\n"
                           "        Introduzca la contraseña en la ventana de polkit, o compruebe que hay un agente\n"
                           "        polkit en ejecución (p. ej. lxpolkit, polkit-gnome) y que su cuenta es administradora.",
        "log_reset_start": ">>> Restableciendo la configuración de GPU de Ollama...",
        "log_reset_ok": "[ÉXITO] Configuración de GPU eliminada, servicio reiniciado con los ajustes por defecto.",
        "log_reset_err": "[ERROR] El restablecimiento ha fallado: {err}",
        "log_check_start": ">>> Verificación del servicio del sistema...",
        "log_engine_state": "• Estado del motor: {state}",
        "log_service_missing": "Servicio 'ollama' no encontrado.",

        # --- Pestaña Configuración ---
        "ctx_box": "Contexto (memoria de la conversación)",
        "temp_box": "Creatividad (temperatura)",
        "lang_box": "Idioma",
        "lang_hint": "Idioma de la interfaz. El Chat también responderá en este idioma.",
        "tokens": "tokens",
        "ctx_desc_2048": "Rápido y económico en memoria (RAM o de vídeo): "
                         "conversaciones de cortas a medias.",
        "ctx_desc_4096": "Memoria de conversación duplicada (intercambios largos, documentos adjuntos), "
                         "pero usa más memoria.",
        "temp_name_0.5": "Precisa",
        "temp_name_0.7": "Equilibrada",
        "temp_name_1.0": "Creativa",
        "temp_desc_0.5": "Respuestas sobrias y estables: ideal para hechos, código y resúmenes.",
        "temp_desc_0.7": "Buen equilibrio entre fiabilidad y variedad: el ajuste más habitual.",
        "temp_desc_1.0": "Respuestas más variadas e imaginativas (ideas, historias), "
                         "pero con más riesgo de errores.",

        # --- Pestaña Acerca de ---
        "about_description": "Instalación de Ollama y conversación con los modelos locales.",
        "about_version": "Versión {version}",
        "about_author": "Autor: {author}",
        "about_license": "Licencia: {license}",
    },

    # ======================================================================
    # ENGLISH
    # ======================================================================
    "en": {
        # --- General ---
        "tab_chat": "  💬 Chat  ",
        "tab_install": "  🛠 Installation  ",
        "tab_config": "  ⚙ Settings  ",
        "tab_about": "  About...  ",
        "unit_gb": "GB",
        "unit_mb": "MB",
        "decimal_sep": ".",
        "info_line": "Size: {size}   |   Context: {ctx}   |   Creativity: {temp}",
        "error_title": "Error",

        "system_prompt": "You are a helpful assistant. Always answer in English, even if the question "
                         "is asked in another language or an attached document is written in another language.",

        # --- Chat tab ---
        "conversations": "Conversations",
        "model_label": "Model:",
        "manage_models": "Manage models",
        "gpu_monitor": "GPU monitor",
        "you": "You",
        "assistant": "Assistant",
        "untitled": "Untitled",
        "conversation": "Conversation",
        "interrupted": "[Response interrupted]",
        "ollama_error": "[Ollama error: {err}]",
        "cannot_load_chat": "Unable to load the conversation: {err}",

        "status_ready": "Ready",
        "status_ollama_error": "Ollama connection error",
        "status_no_model": "No model found in Ollama",
        "status_downloading": "Downloading {model}...",
        "status_installed_ok": "Model {model} installed successfully!",
        "status_download_error": "Error while downloading {model}",
        "status_download_stopped": "Download of {model} stopped",
        "status_deleted": "Model {model} deleted",
        "status_delete_error": "Error while deleting {model}",

        # --- Attachments ---
        "attached": "Attached file: {name}",
        "select_file": "Select a file",
        "ft_all": "All supported files",
        "ft_text": "Text files",
        "ft_images": "Images",
        "ft_pdf": "PDF documents",
        "file_content": "Content of {name}",
        "pdf_content": "PDF content ({name})",
        "pdf_no_pypdf": "[PDF file attached: {name} (pypdf not installed)]",
        "cannot_read": "Unable to read “{name}”: {err}",

        # --- GPU monitor ---
        "gpu_no_tool": "Neither nvtop nor rocm-smi is installed.",
        "gpu_press_enter": "Press Enter to close",
        "gpu_launch_error": "Unable to start the GPU monitor: {err}",

        # --- Model manager ---
        "dlg_title": "Ollama model manager",
        "vram_detecting": "Detecting video memory...",
        "vram_igpu": "Integrated GPU (iGPU) detected",
        "vram_reserved": " — reserved video memory: {size} GB",
        "vram_detected": "Video memory (VRAM) detected: {size} GB",
        "vram_none": "No VRAM detected — running on the CPU only",
        "show_all": "Show all models (7B-8B and 3B-4B)",
        "profile_all": "All models are shown.",
        "profile_small": "Light 3B-4B models recommended (VRAM < 8 GB, iGPU or CPU only).",
        "profile_large": "7B-8B models recommended (VRAM ≥ 8 GB).",
        "close": "Close",
        "install_log": "Installation log",
        "installed_tag": "[ Installed ]",
        "not_installed_tag": "[ Not installed ]",
        "download": "Download",
        "delete": "Delete",
        "stop": "■ Stop",
        "model_in_use_title": "Model in use",
        "model_in_use": "{model} is answering. Stop the response before deleting it.",
        "delete_title": "Delete the model",
        "delete_confirm": "Permanently delete {model}?\nYou will have to download it again to use it.",
        "log_deleted": "✔ {model} deleted.",
        "log_delete_failed": "✘ Deletion of {model} failed: {err}",
        "log_installed": "✔ {model} installed.",
        "log_failed": "✘ Download of {model} failed: {err}",
        "log_cancelled": "■ Download of {model} stopped.",

        "model_desc_mistral:7b": "Strong general-purpose model, ideal for French.",
        "model_desc_qwen2.5-coder:7b": "Specialised in writing and analysing computer code.",
        "model_desc_llama3.1:8b": "Versatile model from Meta, excellent at general reasoning.",
        "model_desc_minicpm-v:latest": "Very light multimodal model that can analyse and describe images.",
        "model_desc_deepseek-r1:8b": "Model focused on advanced logical reasoning and complex problems.",
        "model_desc_llava:7b": "Vision and text model for asking questions about images.",
        "model_desc_qwen3:8b": "Versatile model for reasoning, understanding and structured content.",
        "model_desc_qwen3:4b": "Compact Qwen3 (≈ 2.5 GB): good reasoning and structured writing with little memory.",
        "model_desc_qwen2.5-coder:3b": "Small code model (≈ 1.9 GB): writes, explains and fixes programs.",
        "model_desc_llama3.2:3b": "Meta's light model (≈ 2 GB), fast and versatile for everyday questions and summaries.",
        "model_desc_deepseek-r1:1.5b": "Very light reasoning model (≈ 1.1 GB), for modest machines or no GPU.",
        "model_desc_gemma3:4b": "Google's model (≈ 3.3 GB), multilingual, can also describe images.",
        "model_desc_moondream:latest": "Tiny vision model (≈ 1.7 GB) to describe images and answer simple questions.",

        # --- Installation tab ---
        "system_state": "System status — user: {user}",
        "row_ollama": "1. Ollama",
        "row_groups": "2. render / video groups",
        "row_gpu": "    GPU compatibility",
        "row_rocm": "    ROCm",
        "row_vulkan": "    Vulkan",
        "row_usage": "    Ollama is using",
        "analyzing": "Analyzing...",
        "btn_install": "1. Install or\nupdate Ollama",
        "btn_groups": "2. Groups\n(render, video)",
        "btn_gpu": "3. AMD GPU setup\n(ROCm / Vulkan)",
        "btn_check": "4. Check\nthe service",
        "btn_reset": "Reset\nGPU",
        "log_label": "Execution log:",
        "log_ready": "Ready. Follow the steps from left to right.",

        "st_analysis_error": "Analysis error: {err}",
        "st_installed_active": "✔ Installed — service active",
        "st_installed_service": "⚠ Installed — service {state}",
        "st_service_missing": "not found",
        "st_not_installed": "✘ Not installed",
        "st_groups_ok": "✔ Declared and active in this session",
        "st_groups_relog": "⚠ Declared — log out to activate them",
        "st_groups_partial": "⚠ Partial: only {groups}",
        "st_groups_none": "✘ Not declared",
        "st_no_amd": "✘ No AMD GPU detected",
        "st_polaris": "✔ AMD Polaris GPU (RX 4xx/5xx) — Vulkan recommended (ROCm not supported)",
        "st_igpu": "✔ AMD iGPU — Vulkan recommended (ROCm not supported)",
        "st_rdna": "✔ Dedicated AMD RDNA GPU — ROCm recommended",
        "st_unknown_gpu": "⚠ Unidentified AMD GPU",
        "st_inst_enabled": "✔ Installed — enabled",
        "st_inst_disabled": "⚠ Installed — not enabled",
        "st_to_configure": " (to configure, button 3)",
        "st_enabled_missing": "⚠ Enabled but not installed",
        "st_neither": "✘ Not installed — not enabled",
        "st_no_model_loaded": "— No model loaded (ask a question in the Chat tab)",
        "st_cpu_only": "CPU only",
        "st_unreachable": "✘ Ollama server unreachable",

        "log_exception": "[EXCEPTION] {err}",
        "log_install_start": ">>> Installing / updating Ollama...",
        "log_install_ok": "[SUCCESS] Ollama is installed and up to date!",
        "log_install_err": "[ERROR] Exited with code {code}.",
        "log_duplicates": "[WARNING] Several “ollama” binaries are present:",
        "log_version": "    {path}  (version {version})",
        "log_duplicates_hint": "An old binary can hide the new one in the terminal (“client version is ...”).",
        "log_groups_start": ">>> Adding '{user}' to the 'render' and 'video' groups...",
        "log_groups_ok": "[SUCCESS] User '{user}' added to the groups.",
        "log_groups_err": "[ERROR] Change failed: {err}",
        "relog_title": "Log-out required",
        "relog_message": "Log out of your session to apply the groups.",
        "log_gpu_start": ">>> Analyzing the AMD GPU and configuring (ROCm vs Vulkan)...",
        "log_lspci_err": "[ERROR] Unable to run lspci: {err}",
        "log_no_amd": "[INFO] No AMD GPU detected on this system.",
        "log_gpu_kind": "[INFO] GPU type detected: {kind}",
        "log_polaris": "[INFO] Polaris GPU (RX 4xx/5xx) detected: ROCm not supported. Enabling **Vulkan** (OLLAMA_VULKAN=1)...",
        "log_vulkan_driver": "[INFO] Vulkan driver required: sudo apt install mesa-vulkan-drivers vulkan-tools (or equivalent).",
        "log_igpu": "[INFO] AMD iGPU detected (ROCm not supported). Enabling **Vulkan** (OLLAMA_VULKAN=1, OLLAMA_IGPU_ENABLE=1)...",
        "log_unknown_gpu": "[INFO] Unidentified AMD GPU: no configuration applied. Use “Reset GPU” if needed.",
        "log_rocm": "[INFO] ROCm-compatible AMD GPU detected. **Disabling Vulkan** and configuring ROCm...",
        "log_rdna2": "[INFO] Applying the HSA_OVERRIDE_GFX_VERSION=10.3.0 fix for RDNA2.",
        "log_gpu_ok": "[SUCCESS] GPU configuration applied and service restarted!",
        "log_gpu_err": "[ERROR] Configuration failed: {err}",
        "log_pkexec_hint": "[HELP] Administrator authentication failed or was cancelled.\n"
                           "       Enter the password in the polkit window, or check that a polkit agent\n"
                           "       is running (e.g. lxpolkit, polkit-gnome) and that your account is an administrator.",
        "log_reset_start": ">>> Resetting Ollama's GPU configuration...",
        "log_reset_ok": "[SUCCESS] GPU configuration removed, service restarted with default settings.",
        "log_reset_err": "[ERROR] Reset failed: {err}",
        "log_check_start": ">>> Checking the system service...",
        "log_engine_state": "• Engine state: {state}",
        "log_service_missing": "Service 'ollama' not found.",

        # --- Settings tab ---
        "ctx_box": "Context (conversation memory)",
        "temp_box": "Creativity (temperature)",
        "lang_box": "Language",
        "lang_hint": "Interface language. The Chat will also answer in this language.",
        "tokens": "tokens",
        "ctx_desc_2048": "Fast and light on memory (RAM or video): "
                         "short to medium conversations.",
        "ctx_desc_4096": "Double the conversation memory (long exchanges, attached documents), "
                         "but more memory used.",
        "temp_name_0.5": "Precise",
        "temp_name_0.7": "Balanced",
        "temp_name_1.0": "Creative",
        "temp_desc_0.5": "Sober, stable answers: ideal for facts, code and summaries.",
        "temp_desc_0.7": "A good compromise between reliability and variety: the most common setting.",
        "temp_desc_1.0": "More varied and imaginative answers (ideas, stories), "
                         "but a higher risk of mistakes.",

        # --- About tab ---
        "about_description": "Install Ollama and chat with local models.",
        "about_version": "Version {version}",
        "about_author": "Author: {author}",
        "about_license": "License: {license}",
    },
}
