#!/usr/bin/env python3
"""
Ollama Suite : installateur + client de chat dans une seule fenêtre.

Quatre onglets (ttk.Notebook) :
  1. « Chat »         : mini interface de discussion avec les modèles Ollama
                        (historique, pièces jointes, gestion des modèles).
  2. « Installation » : installation d'Ollama, groupes utilisateur et
                        configuration automatique GPU AMD (ROCm vs Vulkan).
  3. « Configuration » : taille du contexte, créativité (température) et langue.
  4. « À propos »     : version, auteur, licence et lien vers le projet.

Les textes de l'interface (français, espagnol, anglais) se trouvent dans le
fichier ollama_suite_i18n.py, à garder à côté de ce script.

Architecture générale :
  - OllamaSuite (tk.Tk)      : fenêtre principale, contient le Notebook.
  - ChatTab (ttk.Frame)      : onglet de discussion.
  - InstallerTab (ttk.Frame) : onglet d'installation / configuration.
  - ConfigTab (ttk.Frame)    : onglet de configuration.
  - AboutTab (ttk.Frame)     : onglet « À propos ».

Principe important : Tkinter n'est PAS thread-safe. Tout ce qui est lent
(réseau, installation, commandes système) s'exécute donc dans un thread
secondaire, et ce thread ne touche jamais directement aux widgets : il passe
par `root.after(0, fonction, *args)` pour que la mise à jour de l'interface
soit exécutée dans le thread principal.
"""

# --- Bibliothèque standard uniquement (aucune dépendance externe obligatoire) ---
import base64           # encodage des images en base64 pour l'API Ollama
import getpass          # récupération du nom de l'utilisateur courant
import glob             # recherche des fichiers sysfs donnant la VRAM (/sys/class/drm/...)
import grp             # lecture des groupes système (membres de « render » / « video »)
import http.client      # requête de chat interruptible (accès à la connexion réseau)
import json            # lecture/écriture des sessions, config et échanges API
import os               # chemins, fichiers, dossiers
import re               # découpage des colonnes de « ollama ps »
import shutil           # shutil.which() : tester si une commande existe
import socket           # coupure de la connexion pour interrompre une réponse
import subprocess       # lancement de commandes système (terminal, pkexec...)
import sys              # sys.dont_write_bytecode : pas de dossier __pycache__
import threading        # threads pour ne pas figer l'interface
import tkinter as tk    # interface graphique de base
import urllib.error     # (importé pour d'éventuelles erreurs HTTP spécifiques)
import urllib.parse     # découpage de OLLAMA_URL (hôte et port)
import urllib.request   # requêtes HTTP vers l'API d'Ollama, sans dépendance
import webbrowser       # ouverture du lien du projet (onglet « À propos »)
from dataclasses import dataclass           # fiche d'identité de l'application
from datetime import datetime               # horodatage des fichiers de session
from tkinter import filedialog, messagebox, ttk  # dialogues, popups, widgets thémés

# Pas de dossier __pycache__ à côté du script. À placer AVANT l'import ci-dessous.
sys.dont_write_bytecode = True

# Traductions : fichier ollama_suite_i18n.py placé à côté de ce script
from ollama_suite_i18n import DEFAULT_LANGUAGE, LANGUAGES, set_language, t

# ============================================================================
# CONSTANTES GLOBALES
# ============================================================================

# Dossiers de configuration et de sauvegarde des conversations
# (expanduser transforme "~" en dossier personnel, ex. /home/christophe)
CONFIG_DIR = os.path.expanduser("~/.config/mini_ollama_gui")
DATA_DIR = os.path.join(CONFIG_DIR, "sessions")          # 1 fichier JSON par conversation
CONFIG_FILE = os.path.join(CONFIG_DIR, "settings.json")  # réglages de l'application

# Adresse du serveur Ollama local (port par défaut : 11434)
OLLAMA_URL = "http://127.0.0.1:11434"

# Icône optionnelle, cherchée à côté du script (abspath(__file__) = chemin du script)
ICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ollama-suite.png")

# Version affichée dans l'onglet « À propos » (à incrémenter à chaque évolution)
APP_VERSION = "0.80"

# Polices et taille de l'icône de l'onglet « À propos »
FONT = ("DejaVu Sans", 12)
FONT_TITLE = ("DejaVu Sans", 16, "bold")
FONT_LINK = ("DejaVu Sans", 12, "underline")
ICON_SIZE = 96     # taille maximale de l'icône (pixels)


@dataclass(frozen=True)
class AppInfo:
    """Informations affichées dans l'onglet « À propos »."""

    name: str
    version: str
    author: str
    license: str = "MIT"
    url: str = ""
    icon_path: str = ""         # absent ou illisible : pas d'icône


APP_INFO = AppInfo(
    name="Ollama Suite",
    version=APP_VERSION,
    author="Christophe Buton",
    license="MIT",
    url="https://github.com/christophebuton/OllamaLauncher",
    icon_path=ICON_PATH,
)

# Seuil de VRAM (en Gio) à partir duquel on propose les modèles 7B-8B.
# 7,5 et non 8 : une carte « 8 Go » annonce souvent un peu moins (8176 Mio, 8188 Mio...).
VRAM_THRESHOLD_GB = 7.5

# Catalogues de la fenêtre de gestion (descriptions traduites dans ollama_suite_i18n.py,
# clés « model_desc_<nom> »).
# « GPU >= 8 Go de VRAM » :
LARGE_MODELS = (
    "mistral:7b", "qwen2.5-coder:7b", "llama3.1:8b", "minicpm-v:latest",
    "deepseek-r1:8b", "llava:7b", "qwen3:8b",
)

# Configuration légère : GPU < 8 Go (ex. 4 Go), iGPU ou processeur seul.
# Les noms sont ceux que renvoie /api/tags (« :latest » explicite quand il n'y a pas de tag),
# sinon le modèle serait toujours affiché « Non installé ».
SMALL_MODELS = (
    "qwen3:4b", "qwen2.5-coder:3b", "llama3.2:3b", "deepseek-r1:1.5b",
    "gemma3:4b", "moondream:latest",
)

# Valeurs proposées dans l'onglet Configuration (textes : clés « ctx_desc_<valeur> »,
# « temp_name_<valeur> » et « temp_desc_<valeur> »)
CTX_VALUES = (2048, 4096)
TEMP_VALUES = (0.5, 0.7, 1.0)

# Réglages par défaut (complétés/corrigés par load_settings)
DEFAULT_SETTINGS = {
    "last_model": "",
    "num_ctx": 4096,
    "temperature": 0.7,
    "language": DEFAULT_LANGUAGE,
}

# Extensions gérées par la pièce jointe (comparées en minuscules)
TEXT_EXTENSIONS = (".txt", ".md", ".py", ".json")   # contenu collé dans le prompt
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")        # envoyées en base64 (modèles visuels)

# Terminaux testés (dans l'ordre) pour lancer la surveillance GPU,
# avec l'option permettant d'exécuter une commande.
# Chaque tuple : (nom de l'exécutable, option qui précède la commande à lancer)
TERMINALS = [
    ("qterminal", "-e"),
    ("lxterminal", "-e"),
    ("xfce4-terminal", "-e"),
    ("gnome-terminal", "--"),
    ("xterm", "-e"),
]


def detect_vram_bytes():
    """
    Renvoie la VRAM détectée en octets (0 si aucune).
    - NVIDIA : nvidia-smi (valeur en Mio).
    - AMD    : fichiers sysfs mem_info_vram_total du pilote amdgpu (valeur en octets).
    On garde la plus grande valeur trouvée (cas d'un iGPU + GPU dédié).
    """
    best = 0
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10,
            ).stdout
            values = [int(line.strip()) for line in out.splitlines() if line.strip().isdigit()]
            if values:
                best = max(values) * 1024 * 1024
        except Exception:
            pass
    for path in glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                best = max(best, int(f.read().strip()))
        except (OSError, ValueError):
            pass
    return best


def find_ollama_binaries():
    """
    Renvoie [(chemin, version_du_client)] pour chaque binaire « ollama » distinct.
    Plusieurs résultats expliquent l'avertissement « client version is ... » :
    un ancien binaire masque celui que le script d'installation vient de mettre à jour.
    """
    folders = os.environ.get("PATH", "").split(os.pathsep)
    folders += [os.path.expanduser("~/.local/bin"), os.path.expanduser("~/bin"),
                "/usr/local/bin", "/usr/bin", "/snap/bin"]
    found, seen = [], set()
    for folder in folders:
        path = os.path.join(folder, "ollama")
        if not (os.path.isfile(path) and os.access(path, os.X_OK)):
            continue
        # /bin -> /usr/bin, liens symboliques : on ne compte le même fichier qu'une fois
        real = os.path.realpath(path)
        if real in seen:
            continue
        seen.add(real)
        try:
            res = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=10)
            # La dernière ligne donne la version du client (avec ou sans avertissement)
            lines = (res.stdout + res.stderr).strip().splitlines()
            version = lines[-1].split()[-1] if lines else "?"
        except Exception:
            version = "?"
        found.append((path, version))
    return found


def fmt_size(n):
    """Taille lisible en Mo / Go (unités et séparateur décimal selon la langue)."""
    if n >= 1024 ** 3:
        return f"{n / 1024 ** 3:.2f}".replace(".", t("decimal_sep")) + " " + t("unit_gb")
    return f"{n / 1024 ** 2:.0f} " + t("unit_mb")


def load_settings():
    """Lit settings.json et renvoie un dictionnaire complet et valide."""
    settings = dict(DEFAULT_SETTINGS)
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            settings.update(json.load(f))
    except Exception:
        pass  # fichier absent ou corrompu : valeurs par défaut
    # Garde-fous : on ne conserve que les valeurs proposées par l'interface
    if settings.get("num_ctx") not in CTX_VALUES:
        settings["num_ctx"] = DEFAULT_SETTINGS["num_ctx"]
    if settings.get("temperature") not in TEMP_VALUES:
        settings["temperature"] = DEFAULT_SETTINGS["temperature"]
    if settings.get("language") not in LANGUAGES:
        settings["language"] = DEFAULT_SETTINGS["language"]
    return settings


def ps_info():
    """
    Modèles chargés en mémoire, d'après « ollama ps » (à défaut, l'API /api/ps).
    Renvoie une liste de dictionnaires {"name", "size", "context"}. Les colonnes
    sont repérées par leur titre, séparées par au moins deux espaces.
    """
    if shutil.which("ollama"):
        try:
            out = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=5).stdout
        except Exception:
            out = ""
        lines = [line for line in out.splitlines() if line.strip()]
        if lines:
            titles = [x.upper() for x in re.split(r"\s{2,}", lines[0].strip())]
            result = []
            for line in lines[1:]:
                row = dict(zip(titles, re.split(r"\s{2,}", line.strip())))
                result.append({
                    "name": row.get("NAME", ""),
                    "size": row.get("SIZE", ""),
                    "context": row.get("CONTEXT", ""),
                })
            return result
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/ps", timeout=3) as resp:
            models = json.loads(resp.read().decode()).get("models", [])
        return [{
            "name": m.get("name", ""),
            "size": fmt_size(m["size"]) if m.get("size") else "",
            "context": str(m.get("context_length", "") or ""),
        } for m in models]
    except Exception:
        return []


# ============================================================================
# ONGLET 1 : CHAT AVEC OLLAMA
# ============================================================================
class ChatTab(ttk.Frame):
    """Onglet de discussion : historique à gauche, conversation à droite."""

    def __init__(self, parent, root):
        super().__init__(parent)
        self.root = root  # fenêtre principale (pour after() et les dialogues)

        # --- État de l'application ---
        self.current_session_id = None          # nom du fichier JSON de la session
        self.chat_history = []                  # messages envoyés/reçus (format API Ollama)
        self.current_model = tk.StringVar(value="")  # variable liée à la liste déroulante
        self.installed_models = []              # modèles présents dans Ollama
        self.sessions_files = []                # fichiers de sessions affichés dans la liste
        self.current_assistant_reply = ""       # réponse en cours de streaming
        self.attached_file_path = None          # pièce jointe en attente d'envoi
        self.generation = None                  # réponse en cours (None = au repos)
        # Dernier statut (clé de traduction, couleur, champs), réaffiché au changement de langue
        self._status = ("status_ready", "green", {})

        # Crée le dossier de sauvegarde s'il n'existe pas (sans erreur sinon)
        os.makedirs(DATA_DIR, exist_ok=True)

        # Ordre d'initialisation : interface -> config -> historique -> modèles
        self._build_ui()
        self._load_config()
        self._load_sessions_list()
        self.fetch_installed_models()

    # ------------------------------------------------------------------
    # Construction de l'interface
    # ------------------------------------------------------------------
    def _build_ui(self):
        """Crée le panneau d'historique (gauche) et la zone de chat (droite)."""
        # PanedWindow : deux zones séparées par une barre redimensionnable
        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)

        self._build_history_panel(paned)
        self._build_chat_panel(paned)

    def _build_history_panel(self, paned):
        """Panneau gauche : liste des conversations + boutons « + » et « - »."""
        left = ttk.Frame(paned, width=220)
        paned.add(left, weight=1)  # weight=1 : prend 1/5 de la largeur (le chat a weight=4)

        header = ttk.Frame(left)
        header.pack(fill=tk.X, padx=5, pady=5)

        lbl_title = ttk.Label(header, style="Title.TLabel")
        lbl_title.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.root.bind_text(lbl_title, "conversations")
        # Les boutons sont empaquetés à droite : « - » en premier, donc le plus à droite
        ttk.Button(header, text="-", width=3, command=self.delete_current_chat).pack(
            side=tk.RIGHT, padx=2
        )
        ttk.Button(header, text="+", width=3, command=self.start_new_chat).pack(side=tk.RIGHT)

        # Liste (tk.Listbox : pas d'équivalent ttk) avec ascenseur ttk
        list_frame = ttk.Frame(left)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=(0, 5))

        scroll = ttk.Scrollbar(list_frame, orient=tk.VERTICAL)
        # exportselection=False : garde la sélection même si l'on clique ailleurs
        self.lst_sessions = tk.Listbox(
            list_frame, bd=0, highlightthickness=1, exportselection=False,
            yscrollcommand=scroll.set,
        )
        scroll.config(command=self.lst_sessions.yview)  # liaison ascenseur <-> liste
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.lst_sessions.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        # Clic sur une conversation -> on la recharge
        self.lst_sessions.bind("<<ListboxSelect>>", self.on_session_select)

    def _build_chat_panel(self, paned):
        """Panneau droit : barre d'outils, zone de messages, saisie."""
        right = ttk.Frame(paned)
        paned.add(right, weight=4)

        # --- Barre supérieure : modèle, gestion, GPU, statut ---
        toolbar = ttk.Frame(right)
        toolbar.pack(fill=tk.X, padx=10, pady=5)

        lbl_model = ttk.Label(toolbar, style="Bold.TLabel")
        lbl_model.pack(side=tk.LEFT, padx=(0, 5))
        self.root.bind_text(lbl_model, "model_label")

        # state="readonly" : l'utilisateur choisit dans la liste sans pouvoir taper
        self.model_combo = ttk.Combobox(
            toolbar, textvariable=self.current_model, state="readonly", width=25
        )
        self.model_combo.pack(side=tk.LEFT, padx=(0, 10))
        # À chaque changement de modèle : choix mémorisé et bandeau d'informations actualisé
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_selected)

        btn_models = ttk.Button(toolbar, command=self.open_models_dialog)
        btn_models.pack(side=tk.LEFT, padx=(0, 5))
        self.root.bind_text(btn_models, "manage_models")
        btn_gpu = ttk.Button(toolbar, command=self.open_gpu_monitor)
        btn_gpu.pack(side=tk.LEFT, padx=(0, 10))
        self.root.bind_text(btn_gpu, "gpu_monitor")

        # Étiquette de statut : prend tout l'espace restant de la barre
        self.lbl_status = ttk.Label(toolbar, style="Status.TLabel")
        self.lbl_status.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._render_status()

        # --- Zone d'affichage des messages (tk.Text + ascenseur ttk) ---
        chat_frame = ttk.Frame(right)
        chat_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        chat_scroll = ttk.Scrollbar(chat_frame, orient=tk.VERTICAL)
        # state=DISABLED : lecture seule (on le réactive brièvement pour écrire)
        self.txt_chat = tk.Text(
            chat_frame, wrap=tk.WORD, state=tk.DISABLED, bg="#ffffff",
            font=("sans-serif", 10), yscrollcommand=chat_scroll.set,
        )
        chat_scroll.config(command=self.txt_chat.yview)
        chat_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_chat.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Styles de texte selon l'émetteur (les « tags » de tk.Text)
        self.txt_chat.tag_config("user", foreground="#0055AA", font=("sans-serif", 10, "bold"))
        self.txt_chat.tag_config("assistant", foreground="#222222")
        self.txt_chat.tag_config("system", foreground="#888888", font=("sans-serif", 9, "italic"))

        # --- Indicateur de fichier joint ---
        self.lbl_attachment = ttk.Label(right, text="", style="Attach.TLabel", foreground="#006600")
        self.lbl_attachment.pack(anchor=tk.W, padx=10)

        # --- Zone de saisie : trombone, champ de texte, bouton d'envoi ---
        input_frame = ttk.Frame(right)
        input_frame.pack(fill=tk.X, padx=10, pady=10)

        self.btn_attach = ttk.Button(input_frame, text="📎", width=3, command=self.attach_file)
        self.btn_attach.pack(side=tk.LEFT, padx=(0, 5))

        self.entry_msg = ttk.Entry(input_frame, font=("sans-serif", 10))
        self.entry_msg.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        # La touche Entrée envoie le message, comme le bouton
        self.entry_msg.bind("<Return>", lambda e: self.send_message())

        # Un seul bouton : « ↑ » envoie, « ■ » interrompt (voir set_busy)
        self.btn_send = ttk.Button(
            input_frame, text="↑", width=3, style="Send.TButton", command=self.send_message
        )
        self.btn_send.pack(side=tk.RIGHT)

    # ------------------------------------------------------------------
    # Utilitaires d'interface
    # ------------------------------------------------------------------
    def set_status(self, key, color="green", **fields):
        """Affiche le statut désigné par sa clé de traduction (green / orange / red)."""
        self._status = (key, color, fields)
        self._render_status()

    def _render_status(self):
        """Affiche le statut mémorisé dans la langue courante."""
        key, color, fields = self._status
        self.lbl_status.config(text=t(key, **fields), foreground=color)

    def set_busy(self, busy):
        """Pendant une génération : « ■ » à la place de « ↑ », trombone désactivé."""
        if busy:
            self.btn_send.config(text="■", command=self.stop_generation)
        else:
            self.btn_send.config(text="↑", command=self.send_message)
        self.btn_attach.config(state=tk.DISABLED if busy else tk.NORMAL)

    def _append_text(self, text, tag):
        """Ajoute du texte à la fin du chat (la zone est en lecture seule sinon)."""
        self.txt_chat.config(state=tk.NORMAL)    # 1. déverrouille
        self.txt_chat.insert(tk.END, text, tag)  # 2. écrit avec le style voulu
        self.txt_chat.config(state=tk.DISABLED)  # 3. reverrouille
        self.txt_chat.see(tk.END)                # 4. défile jusqu'en bas

    def _clear_chat(self):
        """Efface complètement la zone d'affichage."""
        self.txt_chat.config(state=tk.NORMAL)
        self.txt_chat.delete("1.0", tk.END)  # "1.0" = ligne 1, caractère 0 (début)
        self.txt_chat.config(state=tk.DISABLED)

    def _render_history(self):
        """Réaffiche la conversation courante (étiquettes dans la langue courante)."""
        assistant_label = self.current_model.get() or t("assistant")
        self._clear_chat()
        for msg in self.chat_history:
            label = t("you") if msg["role"] == "user" else assistant_label
            self._append_text(f"\n{label}:\n", "user")
            self._append_text(f"{msg.get('content', '')}\n", "assistant")

    def on_language_changed(self):
        """Appelé par la fenêtre principale après un changement de langue."""
        self._render_status()
        self._update_attachment_label()
        # Pas de réaffichage en pleine réponse : on ne perturbe pas le streaming
        if not self.generation and self.chat_history:
            self._render_history()

    # ------------------------------------------------------------------
    # Pièces jointes
    # ------------------------------------------------------------------
    def _update_attachment_label(self):
        """Affiche (ou efface) le nom de la pièce jointe dans la langue courante."""
        if self.attached_file_path:
            name = os.path.basename(self.attached_file_path)
            self.lbl_attachment.config(text=t("attached", name=name))
        else:
            self.lbl_attachment.config(text="")

    def attach_file(self):
        """Ouvre un sélecteur de fichier et mémorise la pièce jointe."""
        file_path = filedialog.askopenfilename(
            title=t("select_file"),
            filetypes=[
                (t("ft_all"), "*.txt *.md *.py *.json *.png *.jpg *.jpeg *.pdf"),
                (t("ft_text"), "*.txt *.md *.py *.json"),
                (t("ft_images"), "*.png *.jpg *.jpeg"),
                (t("ft_pdf"), "*.pdf"),
            ],
        )
        # file_path est une chaîne vide si l'utilisateur annule le dialogue
        if file_path:
            self.attached_file_path = file_path
            self._update_attachment_label()

    def _clear_attachment(self):
        """Oublie la pièce jointe courante."""
        self.attached_file_path = None
        self._update_attachment_label()

    def _read_attachment(self):
        """
        Lit la pièce jointe et renvoie (texte_a_ajouter, liste_images_base64).
        - Images  : encodées en base64 (champ « images » de l'API).
        - Texte   : contenu ajouté au prompt.
        - PDF     : texte extrait via pypdf si disponible.
        """
        text_to_append = ""
        images = []
        path = self.attached_file_path
        if not path:
            return text_to_append, images  # pas de pièce jointe : rien à faire

        name = os.path.basename(path)
        ext = os.path.splitext(path)[1].lower()  # extension en minuscules, ex. ".png"

        try:
            if ext in IMAGE_EXTENSIONS:
                # Lecture binaire -> base64 -> chaîne UTF-8 (format attendu par Ollama)
                with open(path, "rb") as f:
                    images.append(base64.b64encode(f.read()).decode("utf-8"))

            elif ext in TEXT_EXTENSIONS:
                # errors="ignore" : on saute les caractères illisibles plutôt que de planter
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    text_to_append = f"\n\n--- {t('file_content', name=name)} ---\n{f.read()}"

            elif ext == ".pdf":
                try:
                    # Import différé : pypdf est facultatif, le reste marche sans lui
                    import pypdf
                    reader = pypdf.PdfReader(path)
                    # extract_text() peut renvoyer None sur une page vide -> "or ''"
                    pdf_text = "".join(page.extract_text() or "" for page in reader.pages)
                    text_to_append = f"\n\n--- {t('pdf_content', name=name)} ---\n{pdf_text}"
                except ImportError:
                    text_to_append = f"\n\n{t('pdf_no_pypdf', name=name)}"
        except Exception as e:
            messagebox.showerror(t("error_title"), t("cannot_read", name=name, err=e))

        return text_to_append, images

    # ------------------------------------------------------------------
    # Boutons supplémentaires : GPU et gestion des modèles
    # ------------------------------------------------------------------
    def open_gpu_monitor(self):
        """Lance nvtop (ou rocm-smi à défaut) dans le premier terminal trouvé."""
        # nvtop si présent, sinon rocm-smi (outil AMD)
        cmd = "nvtop" if shutil.which("nvtop") else "rocm-smi"
        if not shutil.which(cmd):
            messagebox.showerror(t("error_title"), t("gpu_no_tool"))
            return

        # next(générateur, None) : premier terminal installé, ou None s'il n'y en a aucun
        term = next(((name, opt) for name, opt in TERMINALS if shutil.which(name)), None)
        try:
            if term:
                if cmd == "rocm-smi":
                    # rocm-smi affiche puis se termine : on attend une touche pour que
                    # la fenêtre ne se ferme pas instantanément
                    # Le message est passé en argument ($0) : ses apostrophes ne gênent pas le shell
                    subprocess.Popen([term[0], term[1], "bash", "-c", 'rocm-smi; read -p "$0"',
                                      t("gpu_press_enter")])
                else:
                    subprocess.Popen([term[0], term[1], cmd])
            else:
                # Aucun terminal graphique connu : lancement direct (sans fenêtre dédiée)
                subprocess.Popen([cmd])
        except Exception as e:
            messagebox.showerror(t("error_title"), t("gpu_launch_error", err=e))

    def open_models_dialog(self):
        """Fenêtre modale listant les modèles recommandés et permettant de les télécharger."""
        dlg = tk.Toplevel(self.root)
        dlg.title(t("dlg_title"))
        dlg.geometry("760x620")
        dlg.transient(self.root)  # reste au-dessus de la fenêtre principale
        dlg.grab_set()            # modale : bloque les interactions avec la fenêtre parente

        # Profil matériel : « small » = GPU < 8 Go, iGPU ou processeur seul (modèles 3B-4B).
        # Par défaut « gros » profil, le temps que la détection (thread) réponde.
        profile = {"small": False}
        vram_var = tk.StringVar(value=t("vram_detecting"))
        profile_var = tk.StringVar(value="")
        show_all = tk.BooleanVar(value=False)  # case « Afficher tous les modèles »

        ttk.Label(dlg, textvariable=vram_var, style="Bold.TLabel").pack(
            anchor=tk.W, padx=10, pady=(10, 0)
        )
        ttk.Label(dlg, textvariable=profile_var).pack(anchor=tk.W, padx=10, pady=(2, 0))
        ttk.Checkbutton(
            dlg, text=t("show_all"), variable=show_all,
            command=lambda: refresh_list(),
        ).pack(anchor=tk.W, padx=10, pady=(4, 6))

        # Bouton « Fermer » et zone de log packés en premier avec side=BOTTOM :
        # ils gardent leur place même si la fenêtre est redimensionnée.
        ttk.Button(dlg, text=t("close"), command=lambda: close_dialog()).pack(side=tk.BOTTOM, pady=10)

        # Zone « terminal » : affiche l'avancement du téléchargement (lecture seule)
        log_frame = ttk.LabelFrame(dlg, text=t("install_log"))
        log_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(5, 0))
        log_text = tk.Text(
            log_frame, height=8, wrap=tk.NONE, state=tk.DISABLED,
            bg="#1e1e1e", fg="#d4d4d4", font=("Monospace", 9), relief=tk.FLAT,
        )
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=log_text.yview)
        log_text.configure(yscrollcommand=log_scroll.set)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        def log_write(text, replace_last=False):
            """Ajoute une ligne au journal (thread principal uniquement).
            replace_last=True remplace la dernière ligne : effet « barre de progression »."""
            if not log_text.winfo_exists():
                return
            log_text.config(state=tk.NORMAL)
            if replace_last:
                # Supprime la dernière ligne (texte + retour à la ligne)
                log_text.delete("end-2c linestart", "end-1c")
            log_text.insert("end-1c", text + "\n")
            log_text.see(tk.END)
            log_text.config(state=tk.DISABLED)

        # Un seul téléchargement à la fois, pour ne pas mélanger les lignes du journal
        pull_state = {"active": False, "model": None, "cancel": None, "sock": None}

        # Zone défilante : Canvas + Frame intérieure + Scrollbar
        # (ttk n'a pas de Frame défilante native, d'où ce montage classique)
        container = ttk.Frame(dlg)
        container.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        canvas = tk.Canvas(container, highlightthickness=0, bg=self.root.cget("bg"))
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        rows_frame = ttk.Frame(canvas)

        # Quand le contenu change de taille, on met à jour la zone défilable
        rows_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=rows_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        deleting = set()  # modèles en cours de suppression

        def refresh_list():
            """Reconstruit toutes les lignes (une par modèle du catalogue)."""
            for widget in rows_frame.winfo_children():
                widget.destroy()

            # Choix du catalogue selon la VRAM détectée (ou tout, si la case est cochée)
            if show_all.get():
                catalog = tuple(dict.fromkeys(LARGE_MODELS + SMALL_MODELS))
                profile_var.set(t("profile_all"))
            elif profile["small"]:
                catalog = SMALL_MODELS
                profile_var.set(t("profile_small"))
            else:
                catalog = LARGE_MODELS
                profile_var.set(t("profile_large"))

            for name in catalog:
                row = ttk.Frame(rows_frame, padding=5)
                row.pack(fill=tk.X, expand=True, pady=2)

                installed = name in self.installed_models
                ttk.Label(row, text=name, style="Bold.TLabel", width=20).pack(side=tk.LEFT)
                ttk.Label(
                    row,
                    text=t("installed_tag") if installed else t("not_installed_tag"),
                    foreground="green" if installed else "gray",
                    width=15,
                ).pack(side=tk.LEFT)
                ttk.Label(row, text=t(f"model_desc_{name}"), wraplength=290).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

                # Modèle absent : téléchargement ; modèle présent : suppression
                if not installed:
                    if pull_state["active"] and pull_state["model"] == name:
                        # Téléchargement en cours pour ce modèle : bouton d'arrêt, comme le « ■ » du chat
                        btn = ttk.Button(row, text=t("stop"), command=lambda: stop_pull())
                    else:
                        # Un seul téléchargement à la fois : les autres boutons sont grisés
                        btn = ttk.Button(
                            row, text=t("download"),
                            state=tk.DISABLED if pull_state["active"] else tk.NORMAL,
                        )
                        # m=name : fige la valeur de la boucle dans le lambda
                        # (sans cela, tous les boutons utiliseraient le dernier modèle)
                        btn.config(command=lambda m=name: start_pull(m))
                else:
                    # Modèle présent : « Supprimer » (grisé pendant sa propre suppression)
                    btn = ttk.Button(
                        row, text=t("delete"),
                        state=tk.DISABLED if name in deleting else tk.NORMAL,
                        command=lambda m=name: delete_model(m),
                    )
                btn.pack(side=tk.RIGHT)

        def refresh_if_open():
            if dlg.winfo_exists():
                refresh_list()

        def delete_model(model_name):
            """Supprime un modèle via l'API /api/delete, après confirmation."""
            if self.generation and self.generation["model"] == model_name:
                messagebox.showwarning(
                    t("model_in_use_title"), t("model_in_use", model=model_name), parent=dlg,
                )
                return
            if not messagebox.askyesno(
                t("delete_title"), t("delete_confirm", model=model_name),
                parent=dlg, default=messagebox.NO,
            ):
                return
            deleting.add(model_name)
            log_write(f"$ ollama rm {model_name}")
            refresh_list()

            def worker():
                request = urllib.request.Request(
                    f"{OLLAMA_URL}/api/delete",
                    data=json.dumps({"model": model_name}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="DELETE",
                )
                try:
                    with urllib.request.urlopen(request, timeout=30):
                        pass
                    self.root.after(0, on_deleted, "")
                except Exception as e:
                    self.root.after(0, on_deleted, str(e))

            def on_deleted(err):
                deleting.discard(model_name)
                if err:
                    log_write(t("log_delete_failed", model=model_name, err=err))
                    self.set_status("status_delete_error", "red", model=model_name)
                    refresh_if_open()
                    return
                log_write(t("log_deleted", model=model_name))
                self.set_status("status_deleted", "green", model=model_name)
                # Met à jour la liste « Modèle : », puis les boutons du dialogue
                self.fetch_installed_models(on_done=refresh_if_open)

            threading.Thread(target=worker, daemon=True).start()

        def start_pull(model_name):
            """Télécharge un modèle via l'API /api/pull (en streaming), dans un thread."""
            if pull_state["active"]:
                return
            cancel = threading.Event()  # levé par le bouton « ■ Stop »
            pull_state.update(active=True, model=model_name, cancel=cancel, sock=None)
            self.set_status("status_downloading", "orange", model=model_name)
            log_write(f"$ ollama pull {model_name}")
            refresh_list()  # la ligne du modèle passe en « ■ Stop », les autres sont grisées

            def worker():
                # Thread secondaire : ne touche pas à l'interface directement.
                # http.client (comme le chat) : on garde la main sur la connexion pour l'interrompre.
                payload = json.dumps({"name": model_name, "stream": True}).encode("utf-8")
                url = urllib.parse.urlsplit(OLLAMA_URL)
                conn = http.client.HTTPConnection(url.hostname, url.port, timeout=600)
                try:
                    conn.connect()
                    pull_state["sock"] = conn.sock
                    conn.request("POST", "/api/pull", body=payload,
                                 headers={"Content-Type": "application/json"})
                    resp = conn.getresponse()
                    if resp.status != 200:
                        detail = resp.read().decode("utf-8", errors="replace")
                        raise RuntimeError(f"HTTP {resp.status} {resp.reason} {detail}")

                    last_digest = None  # digest de la ligne de progression en cours d'affichage
                    for raw in resp:
                        if cancel.is_set():
                            break
                        raw = raw.strip()
                        if not raw:
                            continue
                        data = json.loads(raw.decode("utf-8"))
                        if "error" in data:
                            raise RuntimeError(data["error"])

                        status = data.get("status", "")
                        digest = data.get("digest")
                        total = data.get("total")
                        if digest and total:
                            # Ligne de progression : « pulling 1a2b3c4d5e6f  42%  1.97 / 4.68 Go »
                            done = data.get("completed", 0)
                            pct = int(done * 100 / total) if total else 0
                            line = (f"{status} {digest.replace('sha256:', '')[:12]}  "
                                    f"{pct:3d}%  {fmt_size(done)} / {fmt_size(total)}")
                            # Même couche que la ligne précédente : mise à jour sur place
                            self.root.after(0, log_write, line, digest == last_digest)
                            last_digest = digest
                        else:
                            self.root.after(0, log_write, status, False)
                            last_digest = None

                    self.root.after(0, on_cancelled if cancel.is_set() else on_success)
                except Exception as e:
                    # Une coupure volontaire (shutdown du socket) lève une erreur : ce n'en est pas une
                    if cancel.is_set():
                        self.root.after(0, on_cancelled)
                    else:
                        self.root.after(0, on_failure, str(e))
                finally:
                    conn.close()

            def finish():
                """Remet l'état à zéro et réactive les boutons (thread principal)."""
                pull_state.update(active=False, model=None, cancel=None, sock=None)
                if dlg.winfo_exists():
                    refresh_list()

            def on_success():
                finish()
                log_write(t("log_installed", model=model_name))
                self.set_status("status_installed_ok", "green", model=model_name)
                # Rafraîchit la liste « Modèle : », puis les boutons du dialogue
                self.fetch_installed_models(on_done=refresh_if_open)

            def on_failure(err=""):
                finish()
                log_write(t("log_failed", model=model_name, err=err))
                self.set_status("status_download_error", "red", model=model_name)

            def on_cancelled():
                finish()
                log_write(t("log_cancelled", model=model_name))
                self.set_status("status_download_stopped", "orange", model=model_name)

            # daemon=True : le thread s'arrête si l'application est fermée
            threading.Thread(target=worker, daemon=True).start()

        def stop_pull():
            """Bouton « ■ Stop » : coupe la connexion ; Ollama arrête le téléchargement."""
            cancel = pull_state["cancel"]
            if not pull_state["active"] or cancel is None or cancel.is_set():
                return
            cancel.set()
            sock = pull_state["sock"]
            if sock:
                try:
                    # shutdown() débloque le thread même si aucune ligne n'arrive
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass  # connexion déjà fermée

        def close_dialog():
            """Ferme la fenêtre en arrêtant un éventuel téléchargement (plus de journal ni de Stop ensuite)."""
            stop_pull()
            dlg.destroy()

        dlg.protocol("WM_DELETE_WINDOW", close_dialog)

        def on_detected(vram_bytes, igpu):
            """Affiche la VRAM détectée et choisit le profil (thread principal)."""
            if not dlg.winfo_exists():
                return  # fenêtre fermée pendant la détection
            gb = vram_bytes / 1024 ** 3
            gb_txt = f"{gb:.1f}".replace(".", t("decimal_sep"))
            if igpu:
                vram_var.set(
                    t("vram_igpu") + (t("vram_reserved", size=gb_txt) if vram_bytes else "")
                )
            elif vram_bytes:
                vram_var.set(t("vram_detected", size=gb_txt))
            else:
                vram_var.set(t("vram_none"))
            profile["small"] = igpu or gb < VRAM_THRESHOLD_GB
            refresh_list()

        def detect_worker():
            # Thread secondaire : nvidia-smi / lspci peuvent prendre un instant
            vram = detect_vram_bytes()
            lspci = InstallerTab._run(["lspci"]).lower()
            igpu = InstallerTab._detect_gpu_kind(lspci) == "igpu"
            self.root.after(0, on_detected, vram, igpu)

        refresh_list()
        threading.Thread(target=detect_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Configuration et modèles installés
    # ------------------------------------------------------------------
    def _load_config(self):
        """Sélectionne le dernier modèle utilisé."""
        self.current_model.set(self.root.settings.get("last_model", ""))

    def _save_config(self):
        """Enregistre le modèle courant sans écraser les autres réglages."""
        self.root.settings["last_model"] = self.current_model.get()
        self.root.save_settings()

    def _on_model_selected(self, event=None):
        self._save_config()
        self.root.refresh_info()

    def fetch_installed_models(self, on_done=None):
        """Interroge Ollama (/api/tags) pour connaître les modèles installés."""
        def worker():
            try:
                with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=5) as resp:
                    data = json.loads(resp.read().decode())
                models = [m["name"] for m in data.get("models", [])]
                self.root.after(0, self._update_models_list, models)
                if on_done:
                    self.root.after(0, on_done)
            except Exception:
                # Serveur éteint ou non installé : on le signale dans la barre de statut
                self.root.after(0, self.set_status, "status_ollama_error", "red")

        threading.Thread(target=worker, daemon=True).start()

    def _update_models_list(self, models):
        """Met à jour la liste déroulante avec les modèles reçus."""
        self.installed_models = models
        self.model_combo["values"] = models

        current = self.current_model.get()
        # Si le modèle mémorisé n'existe plus, on choisit le premier disponible
        if models and current not in models:
            self.current_model.set(models[0])
            self._save_config()
        elif not models:
            self.current_model.set("")  # dernier modèle supprimé : on vide la liste déroulante
            self._save_config()
            self.set_status("status_no_model", "red")
        # Ollama répond de nouveau : on efface l'ancien message d'erreur
        if models and self._status[0] in ("status_ollama_error", "status_no_model"):
            self.set_status("status_ready")
        self.root.refresh_info()

    # ------------------------------------------------------------------
    # Envoi d'un message et streaming de la réponse
    # ------------------------------------------------------------------
    def send_message(self):
        """Envoie le prompt (et la pièce jointe éventuelle) au modèle sélectionné."""
        if self.generation:
            return  # la touche Entrée ne doit pas lancer une 2e réponse en parallèle

        prompt = self.entry_msg.get().strip()
        model = self.current_model.get()
        # Rien à envoyer (ni texte ni fichier) ou aucun modèle choisi : on sort
        if (not prompt and not self.attached_file_path) or not model:
            return

        # Nom du fichier à afficher + lecture de son contenu
        attachment_name = os.path.basename(self.attached_file_path) if self.attached_file_path else None
        extra_text, images = self._read_attachment()
        full_prompt = prompt + extra_text  # le contenu du fichier est ajouté au prompt

        # Première question d'une nouvelle conversation : on crée le fichier de session
        if not self.current_session_id:
            self._create_session(prompt, attachment_name)

        # Affichage du message de l'utilisateur dans la zone de chat
        self.entry_msg.delete(0, tk.END)
        display_text = prompt + (f" [📎 {attachment_name}]" if attachment_name else "")
        self._append_text(f"\n{t('you')}:\n", "user")
        self._append_text(f"{display_text}\n", "assistant")

        # Message au format de l'API Ollama : {"role", "content", ["images"]}
        message = {"role": "user", "content": full_prompt}
        if images:
            message["images"] = images
        self.chat_history.append(message)

        self._clear_attachment()
        self.set_busy(True)  # bloque l'envoi pendant que le modèle répond

        # Réglages de l'onglet Configuration, relevés au moment de l'envoi.
        # (Pas de num_gpu ici : Ollama Suite laisse Ollama utiliser la carte graphique.)
        options = {
            "num_ctx": self.root.settings["num_ctx"],
            "temperature": self.root.settings["temperature"],
        }
        # Consigne de langue en tête de requête ; elle n'est pas enregistrée dans la session
        messages = [{"role": "system", "content": t("system_prompt")}] + list(self.chat_history)

        # En-tête de la réponse, puis génération dans un thread (streaming)
        self._append_text(f"\n{model}:\n", "user")
        self.current_assistant_reply = ""
        # Un dictionnaire par réponse : permet de l'interrompre et d'ignorer ensuite
        # les fragments qui arriveraient encore de son thread
        self.generation = {"stop": threading.Event(), "sock": None, "model": model}
        threading.Thread(
            target=self._stream_worker,
            args=(model, messages, options, self.generation),
            daemon=True,
        ).start()

    def _create_session(self, prompt, attachment_name):
        """Crée un nouveau fichier de session nommé d'après la date et l'heure."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.current_session_id = f"chat_{timestamp}.json"

        # Titre = début du premier message (30 caractères max), sinon nom du fichier joint
        if prompt:
            title = prompt[:30] + "..." if len(prompt) > 30 else prompt
        else:
            title = attachment_name or t("conversation")

        self._save_session_file(self.current_session_id, title, [])
        self._load_sessions_list()

    def _stream_worker(self, model, messages, options, generation):
        """
        Thread de génération : envoie tout l'historique à /api/chat et lit la
        réponse au fil de l'eau (une ligne JSON par fragment de texte).
        On utilise http.client pour garder la main sur la connexion réseau, que
        stop_generation() peut couper à tout moment.
        """
        payload = json.dumps(
            {"model": model, "messages": messages, "stream": True, "options": options}
        ).encode("utf-8")
        url = urllib.parse.urlsplit(OLLAMA_URL)
        conn = http.client.HTTPConnection(url.hostname, url.port)

        try:
            conn.connect()
            generation["sock"] = conn.sock
            if generation["stop"].is_set():
                return  # interrompu avant même l'envoi
            conn.request("POST", "/api/chat", body=payload,
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                detail = response.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {response.status} {response.reason} {detail}")
            # La réponse est lue ligne par ligne : chaque ligne est un objet JSON
            for line in response:
                if generation["stop"].is_set():
                    return
                if not line.strip():
                    continue
                chunk = json.loads(line.decode("utf-8"))
                content = chunk.get("message", {}).get("content", "")
                if content:
                    # Affichage immédiat du fragment (dans le thread principal)
                    self.root.after(0, self._receive_chunk, generation, content)
            self.root.after(0, self._finalize_response, generation)
        except Exception as e:
            self.root.after(0, self._handle_error, generation, str(e))
        finally:
            conn.close()

    def _receive_chunk(self, generation, content):
        """Ajoute un fragment, sauf s'il vient d'une réponse interrompue."""
        if generation is not self.generation:
            return
        self.current_assistant_reply += content
        self._append_text(content, "assistant")

    def stop_generation(self):
        """Bouton « ■ » : coupe la connexion et conserve le texte déjà reçu."""
        generation = self.generation
        if not generation:
            return
        generation["stop"].set()
        if generation["sock"]:
            try:
                # shutdown() débloque le thread même si aucun texte n'est encore arrivé ;
                # Ollama voit la déconnexion et arrête de calculer
                generation["sock"].shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # connexion déjà fermée
        self._append_text(f"\n{t('interrupted')}\n", "system")
        if self.current_assistant_reply:
            self._finalize_response(generation)  # garde la réponse partielle
        else:
            self._abandon_request()              # rien reçu : on annule la question

    def _finalize_response(self, generation):
        """Fin de génération : mémorise la réponse, rétablit le bouton, sauvegarde."""
        if generation is not self.generation:
            return  # réponse déjà interrompue
        self.generation = None
        self.chat_history.append({"role": "assistant", "content": self.current_assistant_reply})
        self.set_busy(False)
        self.save_current_session()
        self.root.refresh_info()  # le modèle est maintenant chargé : taille et contexte réels

    def _handle_error(self, generation, err_msg):
        """En cas d'erreur : affiche le message et annule le dernier envoi."""
        if generation is not self.generation:
            return  # erreur provoquée par l'interruption volontaire
        self._append_text(f"\n{t('ollama_error', err=err_msg)}\n", "system")
        self._abandon_request()

    def _abandon_request(self):
        """Retire la question restée sans réponse, pour garder un historique cohérent."""
        self.generation = None
        if self.chat_history and self.chat_history[-1]["role"] == "user":
            self.chat_history.pop()
        self.set_busy(False)

    def start_new_chat(self):
        """Bouton « + » : repart d'une conversation vide (le fichier sera créé à l'envoi)."""
        self.stop_generation()  # une réponse en cours reste dans son ancienne conversation
        self.current_session_id = None
        self.chat_history = []
        self._clear_attachment()
        self._clear_chat()
        self.lst_sessions.selection_clear(0, tk.END)

    def delete_current_chat(self):
        """Bouton « - » : supprime la conversation sélectionnée dans la liste."""
        selection = self.lst_sessions.curselection()
        if not selection or selection[0] >= len(self.sessions_files):
            return

        filename = self.sessions_files[selection[0]]
        try:
            filepath = os.path.join(DATA_DIR, filename)
            # Si c'était la conversation affichée, on vide l'écran (avant la suppression,
            # sinon l'arrêt d'une réponse en cours recréerait le fichier)
            if self.current_session_id == filename:
                self.start_new_chat()
            if os.path.exists(filepath):
                os.remove(filepath)
            self._load_sessions_list()
        except Exception:
            pass

    def save_current_session(self):
        """Sauvegarde l'historique de la conversation courante en conservant son titre."""
        if not self.current_session_id or not self.chat_history:
            return

        filepath = os.path.join(DATA_DIR, self.current_session_id)
        title = t("untitled")
        # On relit le titre déjà enregistré pour ne pas l'écraser
        if os.path.exists(filepath):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    title = json.load(f).get("title", title)
            except Exception:
                pass

        self._save_session_file(self.current_session_id, title, self.chat_history)
        self._load_sessions_list()

    def _save_session_file(self, filename, title, history):
        """Écrit un fichier de session : {"title": ..., "history": [...]}."""
        with open(os.path.join(DATA_DIR, filename), "w", encoding="utf-8") as f:
            json.dump({"title": title, "history": history}, f, ensure_ascii=False, indent=2)

    def _load_sessions_list(self):
        """Remplit la liste de gauche avec les sessions (les plus récentes en premier)."""
        selected = self.current_session_id  # pour restaurer la sélection ensuite
        self.lst_sessions.delete(0, tk.END)
        self.sessions_files = []

        if not os.path.exists(DATA_DIR):
            return

        # Les noms contiennent la date : un tri inverse place les plus récents en haut
        for filename in sorted((f for f in os.listdir(DATA_DIR) if f.endswith(".json")), reverse=True):
            try:
                with open(os.path.join(DATA_DIR, filename), "r", encoding="utf-8") as f:
                    title = json.load(f).get("title", t("untitled"))
            except Exception:
                continue  # fichier illisible : on l'ignore
            self.lst_sessions.insert(tk.END, f"  {title}")
            self.sessions_files.append(filename)  # même index que dans la Listbox

        # Remet en surbrillance la conversation en cours
        if selected in self.sessions_files:
            self.lst_sessions.selection_set(self.sessions_files.index(selected))

    def on_session_select(self, event):
        """Clic sur une conversation : charge son historique et le réaffiche."""
        selection = self.lst_sessions.curselection()
        if not selection or selection[0] >= len(self.sessions_files):
            return

        filename = self.sessions_files[selection[0]]
        if self.generation:
            if filename == self.current_session_id:
                return  # reclic sur la conversation en train de répondre
            self.stop_generation()
            # La sauvegarde a reconstruit la liste : on resélectionne le choix
            self.lst_sessions.selection_clear(0, tk.END)
            self.lst_sessions.selection_set(self.sessions_files.index(filename))
        self.current_session_id = filename

        try:
            with open(os.path.join(DATA_DIR, filename), "r", encoding="utf-8") as f:
                self.chat_history = json.load(f).get("history", [])
        except Exception as e:
            messagebox.showerror(t("error_title"), t("cannot_load_chat", err=e))
            return

        # Réaffichage complet de la conversation
        self._render_history()


# ============================================================================
# ONGLET 2 : INSTALLATION D'OLLAMA ET CONFIGURATION GPU AMD (ROCm vs Vulkan)
# ============================================================================
class InstallerTab(ttk.Frame):
    """Onglet d'installation : actions et console de journal."""

    def __init__(self, parent, root, on_install_done=None):
        super().__init__(parent)
        self.root = root
        # Fonction appelée après une installation réussie (ici : rafraîchir les modèles du Chat)
        self.on_install_done = on_install_done
        self.current_user = getpass.getuser()  # nécessaire pour l'ajout aux groupes
        self.buttons = []                      # pour pouvoir tous les (dés)activer d'un coup

        self._build_ui()

    def _build_ui(self):
        """Construit l'en-tête, les 4 boutons d'action et la console de journal."""
        header = ttk.Frame(self, style="Header.TFrame", padding=12)
        header.pack(fill=tk.X)
        lbl_state = ttk.Label(header, style="HeaderSub.TLabel")
        lbl_state.pack(anchor=tk.W)
        self.root.bind_text(lbl_state, lambda: t("system_state", user=self.current_user))

        # Une ligne par état : (clé, intitulé). Le texte et la couleur de chaque
        # ligne sont mis à jour par refresh_status().
        self.status_labels = {}
        for key in ("ollama", "groups", "gpu", "rocm", "vulkan", "usage"):
            row = ttk.Frame(header, style="Header.TFrame")
            row.pack(fill=tk.X, pady=1)
            lbl_key = ttk.Label(row, style="HeaderKey.TLabel", width=28)
            lbl_key.pack(side=tk.LEFT)
            self.root.bind_text(lbl_key, f"row_{key}")
            lbl = ttk.Label(row, text=t("analyzing"), style="HeaderStatus.TLabel")
            lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.status_labels[key] = lbl

        # Chaque action : (clé de traduction, méthode appelée, style de couleur)
        actions = [
            ("btn_install", self.run_install_thread, "Install.TButton"),
            ("btn_groups", self.run_groups_thread, "Groups.TButton"),
            ("btn_gpu", self.run_gpu_config_thread, "Rdna2.TButton"),
            ("btn_check", self.run_status_thread, "Status.TButton"),
            ("btn_reset", self.run_reset_gpu_thread, "Reset.TButton"),
        ]
        btn_frame = ttk.Frame(self, padding=(10, 15))
        btn_frame.pack(fill=tk.X)
        for key, command, style in actions:
            btn = ttk.Button(btn_frame, command=command, style=style, cursor="hand2")
            self.root.bind_text(btn, key)
            btn.pack(side=tk.LEFT, padx=3, expand=True, fill=tk.X)
            self.buttons.append(btn)

        lbl_log = ttk.Label(self, style="Bold.TLabel")
        lbl_log.pack(anchor=tk.W, padx=20)
        self.root.bind_text(lbl_log, "log_label")

        # Console façon terminal : fond noir, texte vert, lecture seule
        log_frame = ttk.Frame(self)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=(5, 15))

        log_scroll = ttk.Scrollbar(log_frame, orient=tk.VERTICAL)
        self.log_area = tk.Text(
            log_frame, height=16, bg="#1e1e1e", fg="#00ff00", font=("Monospace", 10),
            state=tk.DISABLED, yscrollcommand=log_scroll.set,
        )
        log_scroll.config(command=self.log_area.yview)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_area.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.log(t("log_ready") + "\n")
        self.log("-" * 65 + "\n")

        # Premier relevé des états affichés dans l'en-tête, puis à chaque fois
        # que l'onglet redevient visible (<Map>), pour voir le modèle chargé depuis le Chat
        self.refresh_status()
        self.bind("<Map>", lambda e: self.refresh_status())

    # ------------------------------------------------------------------
    # États affichés dans l'en-tête
    # ------------------------------------------------------------------
    OK_COLOR, WARN_COLOR, KO_COLOR = "#2ecc71", "#f39c12", "#e74c3c"

    def on_language_changed(self):
        """Recalcule les états de l'en-tête dans la nouvelle langue."""
        self.refresh_status()

    def refresh_status(self):
        """Relit tous les états dans un thread, puis met l'en-tête à jour."""
        def worker():
            try:
                states = self._collect_status()
            except Exception as e:
                states = {"ollama": (t("st_analysis_error", err=e), self.KO_COLOR)}
            self.root.after(0, self._apply_status, states)

        threading.Thread(target=worker, daemon=True).start()

    def _apply_status(self, states):
        """Applique les (texte, couleur) calculés aux étiquettes (thread principal)."""
        for key, (text, color) in states.items():
            if key in self.status_labels:
                self.status_labels[key].config(text=text, foreground=color)

    @staticmethod
    def _detect_gpu_kind(lspci):
        """
        Classe le GPU AMD d'après la sortie de lspci (en minuscules) :
        'polaris' (RX 4xx/5xx : ROCm non supporté -> Vulkan), 'igpu' (APU : Vulkan),
        'rdna' (RX 6000/7000 : ROCm) ou 'unknown'.
        """
        if any(k in lspci for k in ["polaris", "ellesmere", "baffin", "lexa",
                                     "rx 460", "rx 470", "rx 480", "rx 550",
                                     "rx 560", "rx 570", "rx 580", "rx 590"]):
            return "polaris"
        is_rdna = any(k in lspci for k in ["navi 2", "navi 3", "rx 6", "rx 7", "6700", "6600",
                                            "6500", "6400", "7800", "7700", "7900"])
        if is_rdna:
            return "rdna"
        if any(k in lspci for k in ["renoir", "cezanne", "vega", "raphael", "mendocino"]):
            return "igpu"
        return "unknown"

    @staticmethod
    def _run(cmd):
        """Exécute une commande et renvoie sa sortie (chaîne vide en cas d'échec)."""
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
        except Exception:
            return ""

    def _read_override(self):
        """Contenu du fichier override.conf du service ollama (vide si absent/illisible)."""
        try:
            with open("/etc/systemd/system/ollama.service.d/override.conf", "r", encoding="utf-8") as f:
                return f.read()
        except Exception:
            return ""

    def _collect_status(self):
        """Calcule l'état de chaque ligne : {clé: (texte, couleur)}. Thread secondaire."""
        ok, warn, ko = self.OK_COLOR, self.WARN_COLOR, self.KO_COLOR
        states = {}

        # --- 1. Ollama : binaire présent + service actif ---
        if shutil.which("ollama"):
            service = self._run(["systemctl", "is-active", "ollama"]).strip()
            if service == "active":
                states["ollama"] = (t("st_installed_active"), ok)
            else:
                states["ollama"] = (t("st_installed_service", state=service or t("st_service_missing")), warn)
        else:
            states["ollama"] = (t("st_not_installed"), ko)

        # --- 2. Groupes render / video ---
        # grp lit /etc/group (déclaration) ; os.getgroups() reflète la session en cours.
        declared, active_session = [], []
        session_gids = set(os.getgroups())
        for name in ("render", "video"):
            try:
                g = grp.getgrnam(name)
            except KeyError:
                continue  # groupe inexistant sur ce système
            if self.current_user in g.gr_mem:
                declared.append(name)
                if g.gr_gid in session_gids:
                    active_session.append(name)
        if len(declared) == 2 and len(active_session) == 2:
            states["groups"] = (t("st_groups_ok"), ok)
        elif len(declared) == 2:
            states["groups"] = (t("st_groups_relog"), warn)
        elif declared:
            states["groups"] = (t("st_groups_partial", groups=", ".join(declared)), warn)
        else:
            states["groups"] = (t("st_groups_none"), ko)

        # --- Compatibilité GPU (même logique de détection que configure_amd_gpu) ---
        lspci = self._run(["lspci"]).lower()
        rocm_ok = vulkan_ok = None  # None = GPU non concerné
        if "amd" not in lspci and "ati" not in lspci:
            states["gpu"] = (t("st_no_amd"), ko)
        else:
            kind = self._detect_gpu_kind(lspci)
            if kind == "polaris":
                states["gpu"] = (t("st_polaris"), ok)
                vulkan_ok = True
            elif kind == "igpu":
                states["gpu"] = (t("st_igpu"), ok)
                vulkan_ok = True
            elif kind == "rdna":
                states["gpu"] = (t("st_rdna"), ok)
                rocm_ok = True
            else:
                states["gpu"] = (t("st_unknown_gpu"), warn)

        # --- Installation + activation de ROCm et Vulkan ---
        override = self._read_override()
        rocm_installed = bool(shutil.which("rocminfo") or shutil.which("rocm-smi")
                              or os.path.isdir("/opt/rocm"))
        vulkan_installed = bool(shutil.which("vulkaninfo")
                                or os.path.exists("/usr/lib/x86_64-linux-gnu/libvulkan.so.1"))
        vulkan_enabled = "OLLAMA_VULKAN=1" in override
        # ROCm est « activé » quand Vulkan ne l'est pas et que le service est configuré
        # (override présent, ou GPU sans override nécessaire) ; on se limite aux faits lisibles.
        rocm_enabled = bool(override) and not vulkan_enabled

        def describe(installed, enabled, needed):
            if installed and enabled:
                return (t("st_inst_enabled"), ok)
            if installed:
                return (t("st_inst_disabled") + (t("st_to_configure") if needed else ""), warn)
            if enabled:
                return (t("st_enabled_missing"), warn)
            return (t("st_neither"), ko if needed else "#95a5a6")

        states["rocm"] = describe(rocm_installed, rocm_enabled, rocm_ok is True)
        states["vulkan"] = describe(vulkan_installed, vulkan_enabled, vulkan_ok is True)

        # --- Utilisation réelle : /api/ps liste les modèles chargés en mémoire.
        # size = taille totale, size_vram = part placée sur le GPU (0 = CPU seul).
        try:
            with urllib.request.urlopen(f"{OLLAMA_URL}/api/ps", timeout=3) as resp:
                loaded = json.loads(resp.read().decode()).get("models", [])
            if not loaded:
                states["usage"] = (t("st_no_model_loaded"), "#95a5a6")
            else:
                parts = []
                for m in loaded:
                    size, vram = m.get("size", 0), m.get("size_vram", 0)
                    pct = round(100 * vram / size) if size else 0
                    where = t("st_cpu_only") if pct == 0 else ("GPU 100 %" if pct >= 100 else f"GPU {pct} % / CPU {100 - pct} %")
                    parts.append(f"{m.get('name', '?')} : {where}")
                any_gpu = any(m.get("size_vram", 0) > 0 for m in loaded)
                states["usage"] = ("✔ " if any_gpu else "⚠ ") + " ; ".join(parts), (ok if any_gpu else warn)
        except Exception:
            states["usage"] = (t("st_unreachable"), ko)
        return states

    def log(self, message):
        """Écrit dans la console. Utilisable depuis n'importe quel thread."""
        # after(0, ...) replace l'écriture dans le thread principal de Tkinter
        self.root.after(0, self._append_log, message)

    def _append_log(self, message):
        """Écriture effective dans la console (thread principal uniquement)."""
        self.log_area.config(state=tk.NORMAL)
        self.log_area.insert(tk.END, message)
        self.log_area.see(tk.END)
        self.log_area.config(state=tk.DISABLED)

    def _set_buttons(self, enabled):
        """Active ou désactive les 4 boutons (évite de lancer deux actions en parallèle)."""
        state = tk.NORMAL if enabled else tk.DISABLED
        self.root.after(0, lambda: [b.config(state=state) for b in self.buttons])

    def _run_in_thread(self, func):
        """
        Exécute `func` dans un thread : les boutons sont bloqués pendant l'action,
        toute exception est affichée dans le journal, et les boutons sont
        toujours réactivés à la fin (bloc finally).
        """
        def wrapper():
            self._set_buttons(False)
            try:
                func()
            except Exception as e:
                self.log("\n" + t("log_exception", err=e) + "\n")
            finally:
                self._set_buttons(True)
                self.refresh_status()  # met l'en-tête à jour après chaque action

        threading.Thread(target=wrapper, daemon=True).start()

    # --- Points d'entrée des boutons : chacun lance l'action dans un thread ---
    def run_install_thread(self):
        self._run_in_thread(self.install_ollama)

    def run_groups_thread(self):
        self._run_in_thread(self.configure_groups)

    def run_gpu_config_thread(self):
        self._run_in_thread(self.configure_amd_gpu)

    def run_reset_gpu_thread(self):
        self._run_in_thread(self.reset_gpu_config)

    def run_status_thread(self):
        self._run_in_thread(self.check_status)

    def install_ollama(self):
        """Installe ou met à jour Ollama avec le script officiel (relancé = mise à jour)."""
        self.log("\n" + t("log_install_start") + "\n")
        # pkexec : demande les droits administrateur via une fenêtre graphique (polkit).
        # Sans cela, le script appellerait « sudo », impossible sans terminal interactif.
        cmd = "curl -fsSL https://ollama.com/install.sh | pkexec env sh"
        process = subprocess.Popen(
            ["bash", "-c", cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # fusionne les erreurs avec la sortie normale
            text=True,
            bufsize=1,                 # lecture ligne par ligne, pour un affichage en direct
        )
        # Recopie la sortie du script dans le journal au fur et à mesure
        for line in process.stdout:
            self.log(line)
        process.wait()

        if process.returncode == 0:
            self.log("\n" + t("log_install_ok") + "\n")
            self._log_duplicate_binaries()
            if self.on_install_done:
                # Délai de 3 s : laisse au service le temps de démarrer
                self.root.after(3000, self.on_install_done)
        else:
            self.log("\n" + t("log_install_err", code=process.returncode) + "\n")

    def _log_duplicate_binaries(self):
        """Signale dans le journal la présence de plusieurs binaires « ollama »."""
        binaries = find_ollama_binaries()
        if len(binaries) < 2:
            return
        self.log("\n" + t("log_duplicates") + "\n")
        for path, version in binaries:
            self.log(t("log_version", path=path, version=version) + "\n")
        self.log(t("log_duplicates_hint") + "\n")

    def configure_groups(self):
        """Ajoute l'utilisateur aux groupes « render » et « video » (accès au GPU)."""
        self.log("\n" + t("log_groups_start", user=self.current_user) + "\n")
        # -aG : ajoute (-a) aux groupes (-G) sans retirer les groupes existants
        cmd = ["pkexec", "/usr/sbin/usermod", "-aG", "render,video", self.current_user]
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode == 0:
            self.log(t("log_groups_ok", user=self.current_user) + "\n")
            # Un messagebox doit être créé dans le thread principal, d'où after()
            self.root.after(
                0,
                lambda: messagebox.showinfo(
                    t("relog_title"), t("relog_message")
                ),
            )
        else:
            self.log(t("log_groups_err", err=result.stderr) + "\n")

    def configure_amd_gpu(self):
        """
        Détecte le GPU AMD et configure intelligemment :
        - iGPU (ex: Renoir) -> Active Vulkan + iGPU_ENABLE.
        - GPU dédié ROCm/RDNA -> Configure ROCm et **supprime impérativement** toute variable Vulkan.
        """
        self.log("\n" + t("log_gpu_start") + "\n")

        # Étape 1 : lister le matériel PCI (en minuscules pour faciliter la recherche)
        try:
            lspci_out = subprocess.run(["lspci"], capture_output=True, text=True, check=True).stdout.lower()
        except Exception as e:
            self.log(t("log_lspci_err", err=e) + "\n")
            return

        if "amd" not in lspci_out and "ati" not in lspci_out:
            self.log(t("log_no_amd") + "\n")
            return

        # Étape 2 : détection iGPU vs GPU dédié RDNA par mots-clés dans la sortie lspci
        kind = self._detect_gpu_kind(lspci_out)
        self.log(t("log_gpu_kind", kind=kind) + "\n")

        # Étape 3 : choix des variables d'environnement à écrire dans systemd
        env_lines = []
        if kind == "polaris":
            # RX 470/480/570/580/590 : ROCm ne les supporte plus, on passe par Vulkan.
            # GPU dédié : OLLAMA_IGPU_ENABLE n'est pas nécessaire.
            self.log(t("log_polaris") + "\n")
            self.log(t("log_vulkan_driver") + "\n")
            env_lines.append('Environment="OLLAMA_VULKAN=1"')
        elif kind == "igpu":
            # Cas iGPU seul : ROCm ne le supporte pas, on passe par Vulkan
            self.log(t("log_igpu") + "\n")
            env_lines.append('Environment="OLLAMA_VULKAN=1"')
            env_lines.append('Environment="OLLAMA_IGPU_ENABLE=1"')
        elif kind == "unknown":
            self.log(t("log_unknown_gpu") + "\n")
            return
        else:
            # Cas GPU dédié : ROCm, et surtout aucune variable Vulkan
            self.log(t("log_rocm") + "\n")
            if any(w in lspci_out for w in ["navi 2", "rx 6", "6700", "6600", "6500", "6400"]):
                # Les cartes RDNA2 (gfx103x) ne sont pas toutes officiellement supportées :
                # on se fait passer pour gfx 10.3.0, version reconnue par ROCm
                env_lines.append('Environment="HSA_OVERRIDE_GFX_VERSION=10.3.0"')
                self.log(t("log_rdna2") + "\n")
            # Note : OLLAMA_VULKAN et OLLAMA_IGPU_ENABLE sont volontairement omis ici pour éviter tout conflit avec ROCm.

        # Étape 4 : écriture d'un « override » systemd, puis redémarrage du service.
        # Le fichier override.conf complète le service ollama sans modifier le fichier d'origine.
        # 'EOF' entre quotes : le shell n'interprète rien dans le bloc (heredoc littéral).
        # (Le terminateur EOF doit être en colonne 0, d'où l'absence d'indentation.)
        content = "[Service]\n" + "\n".join(env_lines) + "\n"
        bash_script = (
            "mkdir -p /etc/systemd/system/ollama.service.d\n"
            "cat << 'EOF' > /etc/systemd/system/ollama.service.d/override.conf\n"
            f"{content}"
            "EOF\n"
            "systemctl daemon-reload\n"
            "systemctl restart ollama\n"
        )

        # pkexec : le script s'exécute en administrateur (mot de passe demandé)
        res = subprocess.run(["pkexec", "bash", "-c", bash_script], capture_output=True, text=True)

        if res.returncode == 0:
            self.log(t("log_gpu_ok") + "\n")
        else:
            self.log(t("log_gpu_err", err=res.stderr) + "\n")
            self._log_pkexec_hint(res.returncode)

    def _log_pkexec_hint(self, returncode):
        """Explique les codes de retour typiques de pkexec (126 : fenêtre fermée, 127 : refusé)."""
        if returncode in (126, 127):
            self.log(t("log_pkexec_hint") + "\n")

    def reset_gpu_config(self):
        """Supprime override.conf (config GPU) et redémarre Ollama avec ses réglages par défaut."""
        self.log("\n" + t("log_reset_start") + "\n")
        bash_script = (
            "rm -f /etc/systemd/system/ollama.service.d/override.conf\n"
            "rmdir --ignore-fail-on-non-empty /etc/systemd/system/ollama.service.d\n"
            "systemctl daemon-reload\n"
            "systemctl restart ollama\n"
        )
        res = subprocess.run(["pkexec", "bash", "-c", bash_script], capture_output=True, text=True)
        if res.returncode == 0:
            self.log(t("log_reset_ok") + "\n")
        else:
            self.log(t("log_reset_err", err=res.stderr) + "\n")
            self._log_pkexec_hint(res.returncode)

    def check_status(self):
        """Affiche l'état du service systemd « ollama » dans le journal."""
        self.log("\n" + t("log_check_start") + "\n")

        # 'is-active' renvoie un mot simple : active, inactive, failed...
        active = subprocess.run(["systemctl", "is-active", "ollama"], capture_output=True, text=True)
        self.log(t("log_engine_state", state=active.stdout.strip().upper()) + "\n")
        self._log_duplicate_binaries()

        # 'status' donne le détail complet (PID, dernières lignes de log...)
        full = subprocess.run(
            ["systemctl", "status", "ollama", "--no-pager"], capture_output=True, text=True
        )
        self.log((full.stdout + "\n") if full.stdout else t("log_service_missing") + "\n")


# ============================================================================
# ONGLET 3 : CONFIGURATION (contexte, créativité, langue)
# ============================================================================
class ConfigTab(ttk.Frame):
    """Onglet de configuration : les trois cadres de réglages."""

    # Largeur (pixels) à laquelle les commentaires des cadres passent à la ligne
    HINT_WRAP = 270

    def __init__(self, parent, root):
        super().__init__(parent)
        self.root = root
        self._build_ui()

    def _build_ui(self):
        # --- Réglages : Contexte | Créativité | Langue ---
        opts = ttk.Frame(self)
        opts.pack(fill=tk.X, padx=20, pady=20)
        for col in range(3):
            opts.columnconfigure(col, weight=1, uniform="opt")

        # Cadre 1 : contexte
        ctx_box = ttk.LabelFrame(opts, padding=6)
        ctx_box.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        self.root.bind_text(ctx_box, "ctx_box")
        self.var_ctx = tk.IntVar(value=self.root.settings["num_ctx"])
        for value in CTX_VALUES:
            radio = ttk.Radiobutton(
                ctx_box, value=value, variable=self.var_ctx, command=self._on_ctx_change,
            )
            radio.pack(anchor=tk.W)
            self.root.bind_text(radio, lambda v=value: f"{v} {t('tokens')}")
            hint = ttk.Label(ctx_box, style="Hint.TLabel", wraplength=self.HINT_WRAP)
            hint.pack(anchor=tk.W, padx=(22, 0), pady=(0, 6))
            self.root.bind_text(hint, f"ctx_desc_{value}")

        # Cadre 2 : créativité
        temp_box = ttk.LabelFrame(opts, padding=6)
        temp_box.grid(row=0, column=1, sticky="nsew", padx=5)
        self.root.bind_text(temp_box, "temp_box")
        # StringVar : évite les ambiguïtés d'affichage des flottants ("1" / "1.0")
        self.var_temp = tk.StringVar(value=f"{self.root.settings['temperature']:.1f}")
        for value in TEMP_VALUES:
            radio = ttk.Radiobutton(
                temp_box, value=f"{value:.1f}", variable=self.var_temp, command=self._on_temp_change,
            )
            radio.pack(anchor=tk.W)
            self.root.bind_text(radio, lambda v=value: f"{v:.1f} — {t(f'temp_name_{v:.1f}')}")
            hint = ttk.Label(temp_box, style="Hint.TLabel", wraplength=self.HINT_WRAP)
            hint.pack(anchor=tk.W, padx=(22, 0), pady=(0, 4))
            self.root.bind_text(hint, f"temp_desc_{value:.1f}")

        # Cadre 3 : langue (les noms des langues ne sont pas traduits : chacun s'écrit
        # dans sa propre langue, pour qu'on le reconnaisse même si l'interface est
        # dans une langue incomprise)
        lang_box = ttk.LabelFrame(opts, padding=6)
        lang_box.grid(row=0, column=2, sticky="nsew", padx=(5, 0))
        self.root.bind_text(lang_box, "lang_box")
        self.var_lang = tk.StringVar(value=self.root.settings["language"])
        for code, name in LANGUAGES.items():
            ttk.Radiobutton(
                lang_box, text=name, value=code, variable=self.var_lang,
                command=self._on_lang_change,
            ).pack(anchor=tk.W, pady=1)
        hint = ttk.Label(lang_box, style="Hint.TLabel", wraplength=self.HINT_WRAP)
        hint.pack(anchor=tk.W, padx=(22, 0), pady=(4, 0))
        self.root.bind_text(hint, "lang_hint")

    # ------------------------------------------------------------------
    # Réglages : contexte, créativité et langue
    # ------------------------------------------------------------------
    def _on_ctx_change(self):
        """Mémorise la taille du contexte (appliquée à partir du prochain message)."""
        self.root.settings["num_ctx"] = self.var_ctx.get()
        self.root.save_settings()
        self.root.refresh_info()

    def _on_temp_change(self):
        """Mémorise la créativité (appliquée à partir du prochain message)."""
        self.root.settings["temperature"] = float(self.var_temp.get())
        self.root.save_settings()
        self.root.refresh_info()

    def _on_lang_change(self):
        """
        Change la langue de l'interface (immédiat) et des réponses du Chat
        (à partir du prochain message).
        """
        code = self.var_lang.get()
        set_language(code)
        self.root.settings["language"] = code
        self.root.save_settings()
        self.root.retranslate()  # met à jour tous les textes de l'interface


# ============================================================================
# ONGLET 4 : À PROPOS
# ============================================================================
class AboutTab(ttk.Frame):
    """Présentation de l'application : version, auteur, licence et lien."""

    def __init__(self, parent, root, info):
        super().__init__(parent)

        # Bloc centré horizontalement et verticalement dans l'onglet
        body = ttk.Frame(self, padding=20)
        body.place(relx=0.5, rely=0.5, anchor="center")

        def add_label(source, font=FONT, **pack_options):
            label = ttk.Label(body, font=font, wraplength=600, justify="center")
            label.pack(**pack_options)
            root.bind_text(label, source)

        # Icône facultative, réduite par un facteur entier si nécessaire
        if info.icon_path and os.path.exists(info.icon_path):
            try:
                icon = tk.PhotoImage(master=self, file=info.icon_path)
                largest = max(icon.width(), icon.height())
                self._icon = icon.subsample(max(1, -(-largest // ICON_SIZE)))
                ttk.Label(body, image=self._icon).pack(pady=(0, 10))
            except tk.TclError:
                pass  # image illisible : on s'en passe

        add_label(lambda: info.name, FONT_TITLE)
        add_label(lambda: t("about_version", version=info.version), pady=(0, 10))
        add_label("about_description", pady=(0, 10))
        add_label(lambda: t("about_author", author=info.author))
        add_label(lambda: t("about_license", license=info.license))

        # Lien cliquable, placé juste après la licence
        link = ttk.Label(body, text=info.url, font=FONT_LINK,
                         foreground="#0563c1", cursor="hand2")
        link.pack(pady=(8, 0))
        link.bind("<Button-1>", lambda _event: webbrowser.open(info.url))


# ============================================================================
# FENÊTRE PRINCIPALE
# ============================================================================
class OllamaSuite(tk.Tk):
    """Fenêtre principale : un ttk.Notebook contenant les quatre onglets."""

    def __init__(self):
        super().__init__()
        self.title("Ollama Suite")
        self.geometry("1024x650")    # taille initiale
        self.minsize(1024, 650)      # taille minimale (empêche de réduire la fenêtre)

        # Réglages partagés par les onglets (chargés AVANT de les créer)
        self.settings = load_settings()
        set_language(self.settings["language"])
        self._i18n = []           # textes traduisibles : (widget, option, fonction)
        self._info_busy = False   # un relevé « ollama ps » est en cours
        self._info_dirty = False  # une actualisation a été demandée pendant ce relevé

        self._load_icon()
        self._configure_styles()     # les styles doivent exister avant de créer les widgets

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.chat_tab = ChatTab(self.notebook, self)
        # Après l'installation d'Ollama, on demande à l'onglet Chat de relire les modèles
        self.installer_tab = InstallerTab(
            self.notebook, self, on_install_done=self.chat_tab.fetch_installed_models
        )
        self.config_tab = ConfigTab(self.notebook, self)
        self.about_tab = AboutTab(self.notebook, self, APP_INFO)

        self.tabs = (
            (self.chat_tab, "tab_chat"), (self.installer_tab, "tab_install"),
            (self.config_tab, "tab_config"), (self.about_tab, "tab_about"),
        )
        for tab, key in self.tabs:
            self.notebook.add(tab, text=t(key))

        # Taille, contexte et créativité en haut à droite, sur la ligne des onglets
        self.lbl_info = ttk.Label(self, text="", foreground="#333333")
        self.lbl_info.place(relx=1.0, x=-10, y=4, anchor="ne")
        self._info_tick()

    # ------------------------------------------------------------------
    # Traduction de l'interface
    # ------------------------------------------------------------------
    def bind_text(self, widget, source, option="text"):
        """
        Affiche un texte traduit et le mémorise pour le retraduire ensuite.
        `source` : clé de traduction, ou fonction sans argument renvoyant le texte.
        """
        func = source if callable(source) else (lambda: t(source))
        self._i18n.append((widget, option, func))
        widget.config(**{option: func()})

    def retranslate(self):
        """Met à jour tous les textes de l'interface dans la langue courante."""
        alive = []
        for widget, option, func in self._i18n:
            try:
                widget.config(**{option: func()})
                alive.append((widget, option, func))
            except tk.TclError:
                pass  # widget détruit : on l'oublie
        self._i18n = alive

        for tab, key in self.tabs:
            self.notebook.tab(tab, text=t(key))
        self.chat_tab.on_language_changed()
        self.installer_tab.on_language_changed()
        self.refresh_info()

    # ------------------------------------------------------------------
    # Réglages et affichage d'informations
    # ------------------------------------------------------------------
    def save_settings(self):
        """Enregistre les réglages dans settings.json."""
        try:
            os.makedirs(CONFIG_DIR, exist_ok=True)
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(self.settings, f, ensure_ascii=False, indent=2)
        except Exception:
            pass  # non bloquant

    def _info_tick(self):
        """Actualise l'affichage toutes les 5 s (Ollama décharge le modèle après 5 min)."""
        self.refresh_info()
        self.after(5000, self._info_tick)

    def refresh_info(self):
        """
        Met à jour « Taille | Contexte | Créativité ». Taille et contexte viennent de
        « ollama ps » ; « — » tant que le modèle sélectionné n'est pas chargé.
        """
        if not hasattr(self, "lbl_info"):
            return  # appelé avant la création de l'étiquette
        if self._info_busy:
            self._info_dirty = True
            return
        self._info_busy = True

        def worker():
            try:
                loaded = ps_info()
            except Exception:
                loaded = []
            try:
                self.after(0, self._apply_info, loaded)
            except Exception:
                pass  # fenêtre déjà fermée

        threading.Thread(target=worker, daemon=True).start()

    def _apply_info(self, loaded):
        """Affiche le relevé (thread principal)."""
        self._info_busy = False
        model = self.chat_tab.current_model.get()
        entry = next((m for m in loaded if m["name"] == model), None)
        size = (entry or {}).get("size") or "—"
        ctx = (entry or {}).get("context") or "—"
        self.lbl_info.config(
            text=t("info_line", size=size, ctx=ctx, temp=f"{self.settings['temperature']:.1f}")
        )
        if self._info_dirty:
            self._info_dirty = False
            self.refresh_info()

    def _load_icon(self):
        """Charge l'icône de la fenêtre si le fichier PNG est présent."""
        if not os.path.exists(ICON_PATH):
            return
        try:
            # On garde une référence (self._icon) sinon Python supprime l'image
            self._icon = tk.PhotoImage(file=ICON_PATH)
            self.iconphoto(True, self._icon)
        except Exception as e:
            print(f"Impossible de charger l'icône : {e}")

    def _configure_styles(self):
        """Définit les styles ttk (polices, couleurs des boutons et de l'en-tête)."""
        style = ttk.Style(self)
        # Le thème « clam » respecte mieux les couleurs personnalisées que le thème par défaut
        if "clam" in style.theme_names():
            style.theme_use("clam")

        # Styles des étiquettes de l'onglet Chat
        style.configure("Title.TLabel", font=("sans-serif", 10, "bold"))
        style.configure("Bold.TLabel", font=("sans-serif", 9, "bold"))
        style.configure("Status.TLabel", font=("sans-serif", 9, "italic"))
        style.configure("Attach.TLabel", font=("sans-serif", 8, "italic"))
        style.configure("Hint.TLabel", font=("sans-serif", 9), foreground="#555555")
        style.configure("Send.TButton", font=("sans-serif", 11, "bold"), padding=2)

        # Styles de l'en-tête de l'onglet Installation
        style.configure("Header.TFrame", background="#2c3e50")
        style.configure("HeaderTitle.TLabel", background="#2c3e50", foreground="white",
                        font=("Helvetica", 14, "bold"))
        style.configure("HeaderSub.TLabel", background="#2c3e50", foreground="#bdc3c7",
                        font=("Helvetica", 10))
        style.configure("HeaderKey.TLabel", background="#2c3e50", foreground="white",
                        font=("Helvetica", 10, "bold"))
        style.configure("HeaderStatus.TLabel", background="#2c3e50", foreground="#bdc3c7",
                        font=("Helvetica", 10))

        # Boutons colorés : nom du style -> (couleur normale, couleur au survol)
        colors = {
            "Install.TButton": ("#27ae60", "#2ecc71"),
            "Groups.TButton": ("#2980b9", "#3498db"),
            "Rdna2.TButton": ("#d35400", "#e67e22"),
            "Status.TButton": ("#8e44ad", "#9b59b6"),
            "Reset.TButton": ("#c0392b", "#e74c3c"),
        }
        for name, (normal, hover) in colors.items():
            style.configure(name, background=normal, foreground="white",
                            font=("Helvetica", 11, "bold"), padding=8, anchor="center")
            # style.map : couleurs selon l'état du bouton (grisé, survolé)
            style.map(name,
                      background=[("disabled", "#95a5a6"), ("active", hover)],
                      foreground=[("disabled", "#ecf0f1")])


# Point d'entrée : exécuté uniquement si le fichier est lancé directement
# (et non importé comme module).
if __name__ == "__main__":
    OllamaSuite().mainloop()  # mainloop() démarre la boucle d'événements Tkinter
