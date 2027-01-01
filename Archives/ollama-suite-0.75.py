#!/usr/bin/env python3
"""
Ollama Suite : installateur + client de chat dans une seule fenêtre.

Trois onglets (ttk.Notebook) :
  1. « Chat »         : mini interface de discussion avec les modèles Ollama
                        (historique, pièces jointes, gestion des modèles).
  2. « Installation » : installation d'Ollama, groupes utilisateur et
                        configuration automatique GPU AMD (ROCm vs Vulkan).
  3. « À propos »     : version, auteur, licence et lien vers le projet.

Architecture générale :
  - OllamaSuite (tk.Tk)      : fenêtre principale, contient le Notebook.
  - ChatTab (ttk.Frame)      : onglet de discussion.
  - InstallerTab (ttk.Frame) : onglet d'installation / configuration.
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
import shutil           # shutil.which() : tester si une commande existe
import socket           # coupure de la connexion pour interrompre une réponse
import subprocess       # lancement de commandes système (terminal, pkexec...)
import threading        # threads pour ne pas figer l'interface
import tkinter as tk    # interface graphique de base
import urllib.error     # (importé pour d'éventuelles erreurs HTTP spécifiques)
import urllib.parse     # découpage de OLLAMA_URL (hôte et port)
import urllib.request   # requêtes HTTP vers l'API d'Ollama, sans dépendance
import webbrowser       # ouverture du lien du projet (onglet « À propos »)
from dataclasses import dataclass           # fiche d'identité de l'application
from datetime import datetime               # horodatage des fichiers de session
from tkinter import filedialog, messagebox, ttk  # dialogues, popups, widgets thémés

# ============================================================================
# CONSTANTES GLOBALES
# ============================================================================

# Dossiers de configuration et de sauvegarde des conversations
# (expanduser transforme "~" en dossier personnel, ex. /home/christophe)
CONFIG_DIR = os.path.expanduser("~/.config/mini_ollama_gui")
DATA_DIR = os.path.join(CONFIG_DIR, "sessions")          # 1 fichier JSON par conversation
CONFIG_FILE = os.path.join(CONFIG_DIR, "settings.json")  # réglages (dernier modèle utilisé)

# Adresse du serveur Ollama local (port par défaut : 11434)
OLLAMA_URL = "http://127.0.0.1:11434"

# Icône optionnelle, cherchée à côté du script (abspath(__file__) = chemin du script)
ICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ollama-suite.png")

# Version affichée dans l'onglet « À propos » (à incrémenter à chaque évolution)
APP_VERSION = "0.75"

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
    description: str = ""
    icon_path: str = ""         # absent ou illisible : pas d'icône


APP_INFO = AppInfo(
    name="Ollama Suite",
    version=APP_VERSION,
    author="Christophe Buton",
    license="MIT",
    url="https://github.com/christophebuton/OllamaLauncher",
    description="Installation d'Ollama et discussion avec les modèles locaux.",
    icon_path=ICON_PATH,
)

# Seuil de VRAM (en Gio) à partir duquel on propose les modèles 7B-8B.
# 7,5 et non 8 : une carte « 8 Go » annonce souvent un peu moins (8176 Mio, 8188 Mio...).
VRAM_THRESHOLD_GB = 7.5

# Catalogue « GPU >= 8 Go de VRAM » affiché dans la fenêtre de gestion :
# clé = nom Ollama du modèle, valeur = description affichée à l'utilisateur.
AVAILABLE_MODELS_INFO = {
    "mistral:7b": "Modèle généraliste performant, idéal pour le français.",
    "qwen2.5-coder:7b": "Spécialisé dans la génération et l'analyse de code informatique.",
    "llama3.1:8b": "Modèle polyvalent développé par Meta, excellent pour le raisonnement général.",
    "minicpm-v:latest": "Modèle multimodal ultra-léger, capable d'analyser et de décrire des images.",
    "deepseek-r1:8b": "Modèle axé sur le raisonnement logique avancé et la résolution de problèmes complexes.",
    "llava:7b": "Modèle visuel et textuel permettant d'interagir et de poser des questions sur des images.",
    "qwen3:8b": "Modèle polyvalent pour le raisonnement, la compréhension et la génération de contenus structurés.",
}

# Catalogue « configuration légère » : GPU < 8 Go (ex. 4 Go), iGPU ou processeur seul.
# Les noms sont ceux que renvoie /api/tags (« :latest » explicite quand il n'y a pas de tag),
# sinon le modèle serait toujours affiché « Non installé ».
SMALL_MODELS_INFO = {
    "qwen3:4b": "Version compacte de Qwen3 (≈ 2,5 Go) : bon raisonnement et rédaction structurée avec peu de mémoire.",
    "qwen2.5-coder:3b": "Petit modèle spécialisé en code (≈ 1,9 Go) : génération, explication et correction de programmes.",
    "llama3.2:3b": "Modèle léger de Meta (≈ 2 Go), rapide et polyvalent pour les questions et résumés courants.",
    "deepseek-r1:1.5b": "Modèle de raisonnement ultra-léger (≈ 1,1 Go), adapté aux machines modestes ou sans GPU.",
    "gemma3:4b": "Modèle de Google (≈ 3,3 Go), multilingue, capable aussi de décrire des images.",
    "moondream:latest": "Modèle visuel minuscule (≈ 1,7 Go) pour décrire des images et répondre à des questions simples.",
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

        ttk.Label(header, text="Conversations", style="Title.TLabel").pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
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

        ttk.Label(toolbar, text="Modèle :", style="Bold.TLabel").pack(side=tk.LEFT, padx=(0, 5))

        # state="readonly" : l'utilisateur choisit dans la liste sans pouvoir taper
        self.model_combo = ttk.Combobox(
            toolbar, textvariable=self.current_model, state="readonly", width=25
        )
        self.model_combo.pack(side=tk.LEFT, padx=(0, 10))
        # À chaque changement de modèle, on mémorise le choix dans settings.json
        self.model_combo.bind("<<ComboboxSelected>>", lambda e: self._save_config())

        ttk.Button(toolbar, text="Gestion des modèles", command=self.open_models_dialog).pack(
            side=tk.LEFT, padx=(0, 5)
        )
        ttk.Button(toolbar, text="Surveillance du GPU", command=self.open_gpu_monitor).pack(
            side=tk.LEFT, padx=(0, 10)
        )

        # Étiquette de statut : prend tout l'espace restant de la barre
        self.lbl_status = ttk.Label(toolbar, text="Prêt", style="Status.TLabel", foreground="green")
        self.lbl_status.pack(side=tk.LEFT, fill=tk.X, expand=True)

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
    def set_status(self, text, color="green"):
        """Met à jour le message de statut (couleur : green / orange / red)."""
        self.lbl_status.config(text=text, foreground=color)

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

    # ------------------------------------------------------------------
    # Pièces jointes
    # ------------------------------------------------------------------
    def attach_file(self):
        """Ouvre un sélecteur de fichier et mémorise la pièce jointe."""
        file_path = filedialog.askopenfilename(
            title="Sélectionner un fichier",
            filetypes=[
                ("Tous les fichiers supportés", "*.txt *.md *.py *.json *.png *.jpg *.jpeg *.pdf"),
                ("Fichiers texte", "*.txt *.md *.py *.json"),
                ("Images", "*.png *.jpg *.jpeg"),
                ("Documents PDF", "*.pdf"),
            ],
        )
        # file_path est une chaîne vide si l'utilisateur annule le dialogue
        if file_path:
            self.attached_file_path = file_path
            self.lbl_attachment.config(text=f"Fichier joint : {os.path.basename(file_path)}")

    def _clear_attachment(self):
        """Oublie la pièce jointe courante."""
        self.attached_file_path = None
        self.lbl_attachment.config(text="")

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
                    text_to_append = f"\n\n--- Contenu de {name} ---\n{f.read()}"

            elif ext == ".pdf":
                try:
                    # Import différé : pypdf est facultatif, le reste marche sans lui
                    import pypdf
                    reader = pypdf.PdfReader(path)
                    # extract_text() peut renvoyer None sur une page vide -> "or ''"
                    pdf_text = "".join(page.extract_text() or "" for page in reader.pages)
                    text_to_append = f"\n\n--- Contenu PDF ({name}) ---\n{pdf_text}"
                except ImportError:
                    text_to_append = f"\n\n[Fichier PDF attaché : {name} (pypdf non installé)]"
        except Exception as e:
            messagebox.showerror("Erreur", f"Impossible de lire « {name} » : {e}")

        return text_to_append, images

    # ------------------------------------------------------------------
    # Boutons supplémentaires : GPU et gestion des modèles
    # ------------------------------------------------------------------
    def open_gpu_monitor(self):
        """Lance nvtop (ou rocm-smi à défaut) dans le premier terminal trouvé."""
        # nvtop si présent, sinon rocm-smi (outil AMD)
        cmd = "nvtop" if shutil.which("nvtop") else "rocm-smi"
        if not shutil.which(cmd):
            messagebox.showerror("Erreur", "Ni nvtop ni rocm-smi n'est installé.")
            return

        # next(générateur, None) : premier terminal installé, ou None s'il n'y en a aucun
        term = next(((t, opt) for t, opt in TERMINALS if shutil.which(t)), None)
        try:
            if term:
                if cmd == "rocm-smi":
                    # rocm-smi affiche puis se termine : on attend une touche pour que
                    # la fenêtre ne se ferme pas instantanément
                    subprocess.Popen([term[0], term[1], "bash", "-c", "rocm-smi; read -p 'Entrée pour fermer'"])
                else:
                    subprocess.Popen([term[0], term[1], cmd])
            else:
                # Aucun terminal graphique connu : lancement direct (sans fenêtre dédiée)
                subprocess.Popen([cmd])
        except Exception as e:
            messagebox.showerror("Erreur", f"Impossible de lancer la surveillance GPU : {e}")

    def open_models_dialog(self):
        """Fenêtre modale listant les modèles recommandés et permettant de les télécharger."""
        dlg = tk.Toplevel(self.root)
        dlg.title("Gestionnaire de modèles Ollama")
        dlg.geometry("760x620")
        dlg.transient(self.root)  # reste au-dessus de la fenêtre principale
        dlg.grab_set()            # modale : bloque les interactions avec la fenêtre parente

        # Profil matériel : « small » = GPU < 8 Go, iGPU ou processeur seul (modèles 3B-4B).
        # Par défaut « gros » profil, le temps que la détection (thread) réponde.
        profile = {"small": False}
        vram_var = tk.StringVar(value="Détection de la mémoire vidéo...")
        profile_var = tk.StringVar(value="")
        show_all = tk.BooleanVar(value=False)  # case « Afficher tous les modèles »

        ttk.Label(dlg, textvariable=vram_var, style="Bold.TLabel").pack(
            anchor=tk.W, padx=10, pady=(10, 0)
        )
        ttk.Label(dlg, textvariable=profile_var).pack(anchor=tk.W, padx=10, pady=(2, 0))
        ttk.Checkbutton(
            dlg, text="Afficher tous les modèles (7B-8B et 3B-4B)", variable=show_all,
            command=lambda: refresh_list(),
        ).pack(anchor=tk.W, padx=10, pady=(4, 6))

        # Bouton « Fermer » et zone de log packés en premier avec side=BOTTOM :
        # ils gardent leur place même si la fenêtre est redimensionnée.
        ttk.Button(dlg, text="Fermer", command=lambda: close_dialog()).pack(side=tk.BOTTOM, pady=10)

        # Zone « terminal » : affiche l'avancement du téléchargement (lecture seule)
        log_frame = ttk.LabelFrame(dlg, text="Journal d'installation")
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
                catalog = {**AVAILABLE_MODELS_INFO, **SMALL_MODELS_INFO}
                profile_var.set("Tous les modèles sont affichés.")
            elif profile["small"]:
                catalog = SMALL_MODELS_INFO
                profile_var.set("Modèles légers 3B-4B recommandés (VRAM < 8 Go, iGPU ou processeur seul).")
            else:
                catalog = AVAILABLE_MODELS_INFO
                profile_var.set("Modèles 7B-8B recommandés (VRAM ≥ 8 Go).")

            for name, desc in catalog.items():
                row = ttk.Frame(rows_frame, padding=5)
                row.pack(fill=tk.X, expand=True, pady=2)

                installed = name in self.installed_models
                ttk.Label(row, text=name, style="Bold.TLabel", width=20).pack(side=tk.LEFT)
                ttk.Label(
                    row,
                    text="[ Installé ]" if installed else "[ Non installé ]",
                    foreground="green" if installed else "gray",
                    width=15,
                ).pack(side=tk.LEFT)
                ttk.Label(row, text=desc, wraplength=330).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

                # Modèle absent : téléchargement ; modèle présent : suppression
                if not installed:
                    if pull_state["active"] and pull_state["model"] == name:
                        # Téléchargement en cours pour ce modèle : bouton d'arrêt, comme le « ■ » du chat
                        btn = ttk.Button(row, text="■ Stop", command=lambda: stop_pull())
                    else:
                        # Un seul téléchargement à la fois : les autres boutons sont grisés
                        btn = ttk.Button(
                            row, text="Télécharger",
                            state=tk.DISABLED if pull_state["active"] else tk.NORMAL,
                        )
                        # m=name : fige la valeur de la boucle dans le lambda
                        # (sans cela, tous les boutons utiliseraient le dernier modèle)
                        btn.config(command=lambda m=name: start_pull(m))
                else:
                    # Modèle présent : « Supprimer » (grisé pendant sa propre suppression)
                    btn = ttk.Button(
                        row, text="Supprimer",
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
                    "Modèle utilisé",
                    f"{model_name} est en train de répondre. Interrompez la réponse avant de le supprimer.",
                    parent=dlg,
                )
                return
            if not messagebox.askyesno(
                "Supprimer le modèle",
                f"Supprimer définitivement {model_name} ?\nIl faudra le retélécharger pour le réutiliser.",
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
                    log_write(f"✘ Échec de la suppression de {model_name} : {err}")
                    self.set_status(f"Erreur lors de la suppression de {model_name}", "red")
                    refresh_if_open()
                    return
                log_write(f"✔ {model_name} supprimé.")
                self.set_status(f"Modèle {model_name} supprimé", "green")
                # Met à jour la liste « Modèle : », puis les boutons du dialogue
                self.fetch_installed_models(on_done=refresh_if_open)

            threading.Thread(target=worker, daemon=True).start()

        def start_pull(model_name):
            """Télécharge un modèle via l'API /api/pull (en streaming), dans un thread."""
            if pull_state["active"]:
                return
            cancel = threading.Event()  # levé par le bouton « ■ Stop »
            pull_state.update(active=True, model=model_name, cancel=cancel, sock=None)
            self.set_status(f"Téléchargement de {model_name} en cours...", "orange")
            log_write(f"$ ollama pull {model_name}")
            refresh_list()  # la ligne du modèle passe en « ■ Stop », les autres sont grisées

            def fmt_size(n):
                """Taille lisible (Mo / Go)."""
                return f"{n / 1024 ** 3:.2f} Go" if n >= 1024 ** 3 else f"{n / 1024 ** 2:.0f} Mo"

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
                log_write(f"✔ {model_name} installé.")
                self.set_status(f"Modèle {model_name} installé avec succès !", "green")
                # Rafraîchit la liste « Modèle : », puis les boutons du dialogue
                self.fetch_installed_models(on_done=refresh_if_open)

            def on_failure(err=""):
                finish()
                log_write(f"✘ Échec du téléchargement de {model_name} : {err}")
                self.set_status(f"Erreur lors du téléchargement de {model_name}", "red")

            def on_cancelled():
                finish()
                log_write(f"■ Téléchargement de {model_name} interrompu.")
                self.set_status(f"Téléchargement de {model_name} interrompu", "orange")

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
            gb_txt = f"{gb:.1f}".replace(".", ",")
            if igpu:
                vram_var.set(
                    "GPU intégré (iGPU) détecté"
                    + (f" — mémoire vidéo réservée : {gb_txt} Go" if vram_bytes else "")
                )
            elif vram_bytes:
                vram_var.set(f"Mémoire vidéo (VRAM) détectée : {gb_txt} Go")
            else:
                vram_var.set("Aucune VRAM détectée — exécution sur processeur seul")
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
        """Relit le dernier modèle utilisé depuis settings.json (s'il existe)."""
        if not os.path.exists(CONFIG_FILE):
            return
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                last_model = json.load(f).get("last_model", "")
            if last_model:
                self.current_model.set(last_model)
        except Exception:
            pass  # fichier corrompu : on l'ignore, ce n'est pas bloquant

    def _save_config(self):
        """Enregistre le modèle courant dans settings.json."""
        try:
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump({"last_model": self.current_model.get()}, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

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
                self.root.after(0, lambda: self.set_status("Erreur connexion Ollama", "red"))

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
            self.set_status("Aucun modèle trouvé dans Ollama", "red")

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
        self._append_text("\nVous:\n", "user")
        self._append_text(f"{display_text}\n", "assistant")

        # Message au format de l'API Ollama : {"role", "content", ["images"]}
        message = {"role": "user", "content": full_prompt}
        if images:
            message["images"] = images
        self.chat_history.append(message)

        self._clear_attachment()
        self.set_busy(True)  # bloque l'envoi pendant que le modèle répond

        # En-tête de la réponse, puis génération dans un thread (streaming)
        self._append_text(f"\n{model}:\n", "user")
        self.current_assistant_reply = ""
        # Un dictionnaire par réponse : permet de l'interrompre et d'ignorer ensuite
        # les fragments qui arriveraient encore de son thread
        self.generation = {"stop": threading.Event(), "sock": None, "model": model}
        threading.Thread(
            target=self._stream_worker,
            args=(model, list(self.chat_history), self.generation),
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
            title = attachment_name or "Conversation"

        self._save_session_file(self.current_session_id, title, [])
        self._load_sessions_list()

    def _stream_worker(self, model, messages, generation):
        """
        Thread de génération : envoie tout l'historique à /api/chat et lit la
        réponse au fil de l'eau (une ligne JSON par fragment de texte).
        On utilise http.client pour garder la main sur la connexion réseau, que
        stop_generation() peut couper à tout moment.
        """
        payload = json.dumps(
            {"model": model, "messages": messages, "stream": True}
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
        self._append_text("\n[Réponse interrompue]\n", "system")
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

    def _handle_error(self, generation, err_msg):
        """En cas d'erreur : affiche le message et annule le dernier envoi."""
        if generation is not self.generation:
            return  # erreur provoquée par l'interruption volontaire
        self._append_text(f"\n[Erreur Ollama: {err_msg}]\n", "system")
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
        title = "Sans titre"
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
                    title = json.load(f).get("title", "Sans titre")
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
            messagebox.showerror("Erreur", f"Impossible de charger la conversation : {e}")
            return

        # Réaffichage complet de la conversation
        assistant_label = self.current_model.get() or "Assistant"
        self._clear_chat()
        for msg in self.chat_history:
            label = "Vous" if msg["role"] == "user" else assistant_label
            self._append_text(f"\n{label}:\n", "user")
            self._append_text(f"{msg.get('content', '')}\n", "assistant")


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
        ttk.Label(
            header,
            text=f"État du système — utilisateur : {self.current_user}",
            style="HeaderSub.TLabel",
        ).pack(anchor=tk.W)

        # Une ligne par état : (clé, intitulé). Le texte et la couleur de chaque
        # ligne sont mis à jour par refresh_status().
        self.status_labels = {}
        status_rows = [
            ("ollama", "1. Ollama"),
            ("groups", "2. Groupes render / video"),
            ("gpu", "    Compatibilité GPU"),
            ("rocm", "    ROCm"),
            ("vulkan", "    Vulkan"),
            ("usage", "    Ollama utilise"),
        ]
        for key, title in status_rows:
            row = ttk.Frame(header, style="Header.TFrame")
            row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=title, style="HeaderKey.TLabel", width=28).pack(side=tk.LEFT)
            lbl = ttk.Label(row, text="Analyse en cours...", style="HeaderStatus.TLabel")
            lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.status_labels[key] = lbl

        # Chaque action : (texte du bouton, méthode appelée, style de couleur)
        actions = [
            ("1. Installer ou mettre\nà jour Ollama", self.run_install_thread, "Install.TButton"),
            ("2. Groupes\n(render, video)", self.run_groups_thread, "Groups.TButton"),
            ("3. Config GPU AMD\n(ROCm / Vulkan)", self.run_gpu_config_thread, "Rdna2.TButton"),
            ("4. Vérifier\nle Service", self.run_status_thread, "Status.TButton"),
            ("Réinitialiser\nGPU", self.run_reset_gpu_thread, "Reset.TButton"),
        ]
        btn_frame = ttk.Frame(self, padding=(10, 15))
        btn_frame.pack(fill=tk.X)
        for text, command, style in actions:
            btn = ttk.Button(btn_frame, text=text, command=command, style=style, cursor="hand2")
            btn.pack(side=tk.LEFT, padx=3, expand=True, fill=tk.X)
            self.buttons.append(btn)

        ttk.Label(self, text="Journal d'exécution :", style="Bold.TLabel").pack(anchor=tk.W, padx=20)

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

        self.log("Prêt. Suivez les étapes de gauche à droite.\n")
        self.log("-" * 65 + "\n")

        # Premier relevé des états affichés dans l'en-tête, puis à chaque fois
        # que l'onglet redevient visible (<Map>), pour voir le modèle chargé depuis le Chat
        self.refresh_status()
        self.bind("<Map>", lambda e: self.refresh_status())

    # ------------------------------------------------------------------
    # États affichés dans l'en-tête
    # ------------------------------------------------------------------
    OK_COLOR, WARN_COLOR, KO_COLOR = "#2ecc71", "#f39c12", "#e74c3c"

    def refresh_status(self):
        """Relit tous les états dans un thread, puis met l'en-tête à jour."""
        def worker():
            try:
                states = self._collect_status()
            except Exception as e:
                states = {"ollama": (f"Erreur d'analyse : {e}", self.KO_COLOR)}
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
                states["ollama"] = ("✔ Installé — service actif", ok)
            else:
                states["ollama"] = (f"⚠ Installé — service {service or 'introuvable'}", warn)
        else:
            states["ollama"] = ("✘ Non installé", ko)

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
            states["groups"] = ("✔ Déclarés et actifs dans la session", ok)
        elif len(declared) == 2:
            states["groups"] = ("⚠ Déclarés — fermez la session pour les activer", warn)
        elif declared:
            states["groups"] = (f"⚠ Partiel : seulement {', '.join(declared)}", warn)
        else:
            states["groups"] = ("✘ Non déclarés", ko)

        # --- Compatibilité GPU (même logique de détection que configure_amd_gpu) ---
        lspci = self._run(["lspci"]).lower()
        rocm_ok = vulkan_ok = None  # None = GPU non concerné
        if "amd" not in lspci and "ati" not in lspci:
            states["gpu"] = ("✘ Aucun GPU AMD détecté", ko)
        else:
            kind = self._detect_gpu_kind(lspci)
            if kind == "polaris":
                states["gpu"] = ("✔ GPU AMD Polaris (RX 4xx/5xx) — Vulkan recommandé (ROCm non supporté)", ok)
                vulkan_ok = True
            elif kind == "igpu":
                states["gpu"] = ("✔ iGPU AMD — Vulkan recommandé (ROCm non supporté)", ok)
                vulkan_ok = True
            elif kind == "rdna":
                states["gpu"] = ("✔ GPU dédié AMD RDNA — ROCm recommandé", ok)
                rocm_ok = True
            else:
                states["gpu"] = ("⚠ GPU AMD non identifié", warn)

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
                return ("✔ Installé — activé", ok)
            if installed:
                return ("⚠ Installé — non activé" + (" (à configurer, bouton 3)" if needed else ""), warn)
            if enabled:
                return ("⚠ Activé mais non installé", warn)
            return ("✘ Non installé — non activé", ko if needed else "#95a5a6")

        states["rocm"] = describe(rocm_installed, rocm_enabled, rocm_ok is True)
        states["vulkan"] = describe(vulkan_installed, vulkan_enabled, vulkan_ok is True)

        # --- Utilisation réelle : /api/ps liste les modèles chargés en mémoire.
        # size = taille totale, size_vram = part placée sur le GPU (0 = CPU seul).
        try:
            with urllib.request.urlopen(f"{OLLAMA_URL}/api/ps", timeout=3) as resp:
                loaded = json.loads(resp.read().decode()).get("models", [])
            if not loaded:
                states["usage"] = ("— Aucun modèle chargé (lancez une question dans l'onglet Chat)", "#95a5a6")
            else:
                parts = []
                for m in loaded:
                    size, vram = m.get("size", 0), m.get("size_vram", 0)
                    pct = round(100 * vram / size) if size else 0
                    where = "CPU seul" if pct == 0 else ("GPU 100 %" if pct >= 100 else f"GPU {pct} % / CPU {100 - pct} %")
                    parts.append(f"{m.get('name', '?')} : {where}")
                any_gpu = any(m.get("size_vram", 0) > 0 for m in loaded)
                states["usage"] = ("✔ " if any_gpu else "⚠ ") + " ; ".join(parts), (ok if any_gpu else warn)
        except Exception:
            states["usage"] = ("✘ Serveur Ollama injoignable", ko)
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
                self.log(f"\n[EXCEPTION] {e}\n")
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
        self.log("\n>>> Installation / mise à jour d'Ollama...\n")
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
            self.log("\n[SUCCÈS] Ollama est installé et à jour !\n")
            self._log_duplicate_binaries()
            if self.on_install_done:
                # Délai de 3 s : laisse au service le temps de démarrer
                self.root.after(3000, self.on_install_done)
        else:
            self.log(f"\n[ERREUR] Fin avec le code {process.returncode}.\n")

    def _log_duplicate_binaries(self):
        """Signale dans le journal la présence de plusieurs binaires « ollama »."""
        binaries = find_ollama_binaries()
        if len(binaries) < 2:
            return
        self.log("\n[ATTENTION] Plusieurs binaires « ollama » sont présents :\n")
        for path, version in binaries:
            self.log(f"    {path}  (version {version})\n")
        self.log("Un ancien binaire peut masquer le nouveau dans le terminal "
                 "(« client version is ... »).\n")

    def configure_groups(self):
        """Ajoute l'utilisateur aux groupes « render » et « video » (accès au GPU)."""
        self.log(f"\n>>> Ajout de '{self.current_user}' aux groupes 'render' et 'video'...\n")
        # -aG : ajoute (-a) aux groupes (-G) sans retirer les groupes existants
        cmd = ["pkexec", "/usr/sbin/usermod", "-aG", "render,video", self.current_user]
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode == 0:
            self.log(f"[SUCCÈS] Utilisateur '{self.current_user}' ajouté aux groupes.\n")
            # Un messagebox doit être créé dans le thread principal, d'où after()
            self.root.after(
                0,
                lambda: messagebox.showinfo(
                    "Redémarrage requis", "Fermez votre session pour valider les groupes."
                ),
            )
        else:
            self.log(f"[ERREUR] Échec de modification : {result.stderr}\n")

    def configure_amd_gpu(self):
        """
        Détecte le GPU AMD et configure intelligemment :
        - iGPU (ex: Renoir) -> Active Vulkan + iGPU_ENABLE.
        - GPU dédié ROCm/RDNA -> Configure ROCm et **supprime impérativement** toute variable Vulkan.
        """
        self.log("\n>>> Analyse du GPU AMD et configuration (ROCm vs Vulkan)...\n")

        # Étape 1 : lister le matériel PCI (en minuscules pour faciliter la recherche)
        try:
            lspci_out = subprocess.run(["lspci"], capture_output=True, text=True, check=True).stdout.lower()
        except Exception as e:
            self.log(f"[ERREUR] Impossible d'exécuter lspci : {e}\n")
            return

        if "amd" not in lspci_out and "ati" not in lspci_out:
            self.log("[INFO] Aucun GPU AMD détecté sur ce système.\n")
            return

        # Étape 2 : détection iGPU vs GPU dédié RDNA par mots-clés dans la sortie lspci
        kind = self._detect_gpu_kind(lspci_out)
        self.log(f"[INFO] Type de GPU détecté : {kind}\n")

        # Étape 3 : choix des variables d'environnement à écrire dans systemd
        env_lines = []
        if kind == "polaris":
            # RX 470/480/570/580/590 : ROCm ne les supporte plus, on passe par Vulkan.
            # GPU dédié : OLLAMA_IGPU_ENABLE n'est pas nécessaire.
            self.log("[INFO] GPU Polaris (RX 4xx/5xx) détecté : ROCm non supporté. Activation de **Vulkan** (OLLAMA_VULKAN=1)...\n")
            self.log("[INFO] Pilote Vulkan requis : sudo apt install mesa-vulkan-drivers vulkan-tools (ou équivalent).\n")
            env_lines.append('Environment="OLLAMA_VULKAN=1"')
        elif kind == "igpu":
            # Cas iGPU seul : ROCm ne le supporte pas, on passe par Vulkan
            self.log("[INFO] iGPU AMD détecté (ROCm non supporté). Activation de **Vulkan** (OLLAMA_VULKAN=1, OLLAMA_IGPU_ENABLE=1)...\n")
            env_lines.append('Environment="OLLAMA_VULKAN=1"')
            env_lines.append('Environment="OLLAMA_IGPU_ENABLE=1"')
        elif kind == "unknown":
            self.log("[INFO] GPU AMD non identifié : aucune configuration appliquée. Utilisez « Réinitialiser GPU » si besoin.\n")
            return
        else:
            # Cas GPU dédié : ROCm, et surtout aucune variable Vulkan
            self.log("[INFO] GPU AMD compatible ROCm détecté. **Désactivation de Vulkan** et configuration de ROCm...\n")
            if any(w in lspci_out for w in ["navi 2", "rx 6", "6700", "6600", "6500", "6400"]):
                # Les cartes RDNA2 (gfx103x) ne sont pas toutes officiellement supportées :
                # on se fait passer pour gfx 10.3.0, version reconnue par ROCm
                env_lines.append('Environment="HSA_OVERRIDE_GFX_VERSION=10.3.0"')
                self.log("[INFO] Application du correctif HSA_OVERRIDE_GFX_VERSION=10.3.0 pour RDNA2.\n")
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
            self.log("[SUCCÈS] Configuration GPU appliquée avec succès et service redémarré !\n")
        else:
            self.log(f"[ERREUR] Échec de la configuration : {res.stderr}\n")
            self._log_pkexec_hint(res.returncode)

    def _log_pkexec_hint(self, returncode):
        """Explique les codes de retour typiques de pkexec (126 : fenêtre fermée, 127 : refusé)."""
        if returncode in (126, 127):
            self.log("[AIDE] L'authentification administrateur a échoué ou a été annulée.\n"
                     "       Saisissez le mot de passe dans la fenêtre polkit, ou vérifiez qu'un agent\n"
                     "       polkit tourne (ex. lxpolkit, polkit-gnome) et que votre compte est administrateur.\n")

    def reset_gpu_config(self):
        """Supprime override.conf (config GPU) et redémarre Ollama avec ses réglages par défaut."""
        self.log("\n>>> Réinitialisation de la configuration GPU d'Ollama...\n")
        bash_script = (
            "rm -f /etc/systemd/system/ollama.service.d/override.conf\n"
            "rmdir --ignore-fail-on-non-empty /etc/systemd/system/ollama.service.d\n"
            "systemctl daemon-reload\n"
            "systemctl restart ollama\n"
        )
        res = subprocess.run(["pkexec", "bash", "-c", bash_script], capture_output=True, text=True)
        if res.returncode == 0:
            self.log("[SUCCÈS] Configuration GPU supprimée, service redémarré avec les réglages par défaut.\n")
        else:
            self.log(f"[ERREUR] Échec de la réinitialisation : {res.stderr}\n")
            self._log_pkexec_hint(res.returncode)

    def check_status(self):
        """Affiche l'état du service systemd « ollama » dans le journal."""
        self.log("\n>>> Vérification du service système...\n")

        # 'is-active' renvoie un mot simple : active, inactive, failed...
        active = subprocess.run(["systemctl", "is-active", "ollama"], capture_output=True, text=True)
        self.log(f"• État du moteur : {active.stdout.strip().upper()}\n")
        self._log_duplicate_binaries()

        # 'status' donne le détail complet (PID, dernières lignes de log...)
        full = subprocess.run(
            ["systemctl", "status", "ollama", "--no-pager"], capture_output=True, text=True
        )
        self.log((full.stdout + "\n") if full.stdout else "Service 'ollama' introuvable.\n")


# ============================================================================
# ONGLET 3 : À PROPOS
# ============================================================================
class AboutTab(ttk.Frame):
    """Présentation de l'application : version, auteur, licence et lien."""

    def __init__(self, parent, info):
        super().__init__(parent)

        # Bloc centré horizontalement et verticalement dans l'onglet
        body = ttk.Frame(self, padding=20)
        body.place(relx=0.5, rely=0.5, anchor="center")

        def add_label(text, font=FONT, **pack_options):
            ttk.Label(body, text=text, font=font, wraplength=600,
                      justify="center").pack(**pack_options)

        # Icône facultative, réduite par un facteur entier si nécessaire
        if info.icon_path and os.path.exists(info.icon_path):
            try:
                icon = tk.PhotoImage(master=self, file=info.icon_path)
                largest = max(icon.width(), icon.height())
                self._icon = icon.subsample(max(1, -(-largest // ICON_SIZE)))
                ttk.Label(body, image=self._icon).pack(pady=(0, 10))
            except tk.TclError:
                pass  # image illisible : on s'en passe

        add_label(info.name, FONT_TITLE)
        add_label("Version " + info.version, pady=(0, 10))
        add_label(info.description, pady=(0, 10))
        add_label("Auteur : " + info.author)
        add_label("Licence : " + info.license)

        # Lien cliquable, placé juste après la licence
        link = ttk.Label(body, text=info.url, font=FONT_LINK,
                         foreground="#0563c1", cursor="hand2")
        link.pack(pady=(8, 0))
        link.bind("<Button-1>", lambda _event: webbrowser.open(info.url))


# ============================================================================
# FENÊTRE PRINCIPALE
# ============================================================================
class OllamaSuite(tk.Tk):
    """Fenêtre principale : un ttk.Notebook contenant les trois onglets."""

    def __init__(self):
        super().__init__()
        self.title("Ollama Suite")
        self.geometry("1024x650")    # taille initiale
        self.minsize(1024, 650)      # taille minimale (empêche de réduire la fenêtre)

        self._load_icon()
        self._configure_styles()     # les styles doivent exister avant de créer les widgets

        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True)

        self.chat_tab = ChatTab(notebook, self)
        # Après l'installation d'Ollama, on demande à l'onglet Chat de relire les modèles
        self.installer_tab = InstallerTab(
            notebook, self, on_install_done=self.chat_tab.fetch_installed_models
        )

        self.about_tab = AboutTab(notebook, APP_INFO)

        notebook.add(self.chat_tab, text="  💬 Chat  ")
        notebook.add(self.installer_tab, text="  🛠 Installation  ")
        notebook.add(self.about_tab, text="  À propos...  ")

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
