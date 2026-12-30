#!/usr/bin/env python3
"""
Ollama Suite : installateur + client de chat dans une seule fenêtre.

Deux onglets (ttk.Notebook) :
  1. « Chat »         : mini interface de discussion avec les modèles Ollama
                        (historique, pièces jointes, gestion des modèles).
  2. « Installation » : installation d'Ollama, groupes utilisateur et
                        configuration automatique GPU AMD (ROCm vs Vulkan).

Architecture générale :
  - OllamaSuite (tk.Tk)      : fenêtre principale, contient le Notebook.
  - ChatTab (ttk.Frame)      : onglet de discussion.
  - InstallerTab (ttk.Frame) : onglet d'installation / configuration.

Principe important : Tkinter n'est PAS thread-safe. Tout ce qui est lent
(réseau, installation, commandes système) s'exécute donc dans un thread
secondaire, et ce thread ne touche jamais directement aux widgets : il passe
par `root.after(0, fonction, *args)` pour que la mise à jour de l'interface
soit exécutée dans le thread principal.
"""

# --- Bibliothèque standard uniquement (aucune dépendance externe obligatoire) ---
import base64           # encodage des images en base64 pour l'API Ollama
import getpass          # récupération du nom de l'utilisateur courant
import grp              # lecture des groupes système (membres de « render » / « video »)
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

# Catalogue des modèles proposés dans la fenêtre de gestion :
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
        dlg.geometry("680x380")
        dlg.transient(self.root)  # reste au-dessus de la fenêtre principale
        dlg.grab_set()            # modale : bloque les interactions avec la fenêtre parente

        ttk.Label(
            dlg, text="Modèles recommandés (installés ou téléchargeables) :", style="Bold.TLabel"
        ).pack(anchor=tk.W, padx=10, pady=10)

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

        def refresh_list():
            """Reconstruit toutes les lignes (une par modèle du catalogue)."""
            for widget in rows_frame.winfo_children():
                widget.destroy()

            for name, desc in AVAILABLE_MODELS_INFO.items():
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
                ttk.Label(row, text=desc, wraplength=250).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

                # Bouton de téléchargement uniquement pour les modèles absents
                if not installed:
                    btn = ttk.Button(row, text="Télécharger")
                    # m=name, b=btn : fige les valeurs de la boucle dans le lambda
                    # (sans cela, tous les boutons utiliseraient le dernier modèle)
                    btn.config(command=lambda m=name, b=btn: start_pull(m, b))
                    btn.pack(side=tk.RIGHT)

        def start_pull(model_name, btn):
            """Télécharge un modèle via l'API /api/pull, dans un thread."""
            btn.config(state=tk.DISABLED, text="Téléchargement...")
            self.set_status(f"Téléchargement de {model_name} en cours...", "orange")

            def worker():
                # Thread secondaire : ne touche pas à l'interface directement
                try:
                    # stream=False : l'API répond une seule fois, à la fin du téléchargement
                    payload = json.dumps({"name": model_name, "stream": False}).encode("utf-8")
                    req = urllib.request.Request(
                        f"{OLLAMA_URL}/api/pull", data=payload,
                        headers={"Content-Type": "application/json"},
                    )
                    # Timeout de 10 minutes : un modèle fait plusieurs Go
                    with urllib.request.urlopen(req, timeout=600) as resp:
                        resp.read()
                    self.root.after(0, on_success)   # retour dans le thread principal
                except Exception:
                    self.root.after(0, on_failure)

            def on_success():
                self.fetch_installed_models()  # rafraîchit la liste des modèles installés
                self.set_status(f"Modèle {model_name} installé avec succès !", "green")
                # Le dialogue peut avoir été fermé entre-temps : on vérifie
                if dlg.winfo_exists():
                    dlg.after(800, refresh_list)  # petit délai pour laisser fetch_installed_models finir

            def on_failure():
                if btn.winfo_exists():
                    btn.config(state=tk.NORMAL, text="Télécharger")
                self.set_status(f"Erreur lors du téléchargement de {model_name}", "red")

            # daemon=True : le thread s'arrête si l'application est fermée
            threading.Thread(target=worker, daemon=True).start()

        refresh_list()
        ttk.Button(dlg, text="Fermer", command=dlg.destroy).pack(pady=10)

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

    def fetch_installed_models(self):
        """Interroge Ollama (/api/tags) pour connaître les modèles installés."""
        def worker():
            try:
                with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=5) as resp:
                    data = json.loads(resp.read().decode())
                models = [m["name"] for m in data.get("models", [])]
                self.root.after(0, self._update_models_list, models)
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
        self.generation = {"stop": threading.Event(), "sock": None}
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
            ("1. Installer\nOllama", self.run_install_thread, "Install.TButton"),
            ("2. Groupes\n(render, video)", self.run_groups_thread, "Groups.TButton"),
            ("3. Config GPU AMD\n(ROCm / Vulkan)", self.run_gpu_config_thread, "Rdna2.TButton"),
            ("4. Vérifier\nle Service", self.run_status_thread, "Status.TButton"),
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
            is_igpu = any(k in lspci for k in ["renoir", "cezanne", "vega", "raphael", "mendocino"])
            is_rdna = any(k in lspci for k in ["navi 2", "navi 3", "rx 6", "rx 7", "6700", "6600",
                                                 "6500", "6400", "7800", "7700", "7900"])
            if is_igpu and not is_rdna:
                states["gpu"] = ("✔ iGPU AMD — Vulkan recommandé (ROCm non supporté)", ok)
                vulkan_ok = True
            elif is_rdna:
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

    def run_status_thread(self):
        self._run_in_thread(self.check_status)

    def install_ollama(self):
        """Télécharge et exécute le script d'installation officiel d'Ollama."""
        self.log("\n>>> Démarrage de l'installation d'Ollama...\n")
        # pkexec : demande les droits administrateur via une fenêtre graphique (polkit)
        cmd = "curl -fsSL https://ollama.com/install.sh | pkexec env bash"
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
            self.log("\n[SUCCÈS] Ollama a été installé correctement !\n")
            if self.on_install_done:
                # Délai de 3 s : laisse au service le temps de démarrer
                self.root.after(3000, self.on_install_done)
        else:
            self.log(f"\n[ERREUR] Fin avec le code {process.returncode}.\n")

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
        is_igpu = any(kw in lspci_out for kw in ["renoir", "cezanne", "vega", "raphael", "mendocino"])
        is_rdna_discrete = any(kw in lspci_out for kw in ["navi 2", "navi 3", "rx 6", "rx 7", "6700", "6600", "6500", "6400", "7800", "7700", "7900"])

        self.log(f"[INFO] Analyse lspci - iGPU type Renoir/Cezanne: {is_igpu}, GPU Dédié RDNA: {is_rdna_discrete}\n")

        # Étape 3 : choix des variables d'environnement à écrire dans systemd
        env_lines = []
        if is_igpu and not is_rdna_discrete:
            # Cas iGPU seul : ROCm ne le supporte pas, on passe par Vulkan
            self.log("[INFO] iGPU AMD détecté (ROCm non supporté). Activation de **Vulkan** (OLLAMA_VULKAN=1, OLLAMA_IGPU_ENABLE=1)...\n")
            env_lines.append('Environment="OLLAMA_VULKAN=1"')
            env_lines.append('Environment="OLLAMA_IGPU_ENABLE=1"')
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
        env_str = "\n".join(env_lines)
        bash_script = f"""
        mkdir -p /etc/systemd/system/ollama.service.d
        cat << 'EOF' > /etc/systemd/system/ollama.service.d/override.conf
        [Service]
        {env_str}
        EOF
        systemctl daemon-reload
        systemctl restart ollama
        """

        # pkexec : le script s'exécute en administrateur (mot de passe demandé)
        res = subprocess.run(["pkexec", "bash", "-c", bash_script], capture_output=True, text=True)

        if res.returncode == 0:
            self.log("[SUCCÈS] Configuration GPU appliquée avec succès et service redémarré !\n")
        else:
            self.log(f"[ERREUR] Échec de la configuration : {res.stderr}\n")

    def check_status(self):
        """Affiche l'état du service systemd « ollama » dans le journal."""
        self.log("\n>>> Vérification du service système...\n")

        # 'is-active' renvoie un mot simple : active, inactive, failed...
        active = subprocess.run(["systemctl", "is-active", "ollama"], capture_output=True, text=True)
        self.log(f"• État du moteur : {active.stdout.strip().upper()}\n")

        # 'status' donne le détail complet (PID, dernières lignes de log...)
        full = subprocess.run(
            ["systemctl", "status", "ollama", "--no-pager"], capture_output=True, text=True
        )
        self.log((full.stdout + "\n") if full.stdout else "Service 'ollama' introuvable.\n")


# ============================================================================
# FENÊTRE PRINCIPALE
# ============================================================================
class OllamaSuite(tk.Tk):
    """Fenêtre principale : un ttk.Notebook contenant les deux onglets."""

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

        notebook.add(self.chat_tab, text="  💬 Chat  ")
        notebook.add(self.installer_tab, text="  🛠 Installation  ")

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
