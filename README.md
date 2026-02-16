# AT&T Spam Detector 🕵️‍♀️

## Détecteur automatique de SPAM par Deep Learning

## 🎯 Vue d'ensemble du projet

Ce projet développe un **système de détection automatique de spam** utilisant le **Deep Learning** pour AT&T Inc., la plus grande entreprise de télécommunications au monde. L'objectif est de protéger les utilisateurs contre l'exposition constante aux messages spam en identifiant automatiquement les messages indésirables basé uniquement sur leur contenu textuel.

**Approche** : LSTM Bidirectionnel avec Embeddings
**Dataset** : 5,572 SMS labelisés (ham/spam)
**Performance** : **98.83% d'accuracy**

---

## 💼 Contexte business

### À propos d'AT&T
AT&T Inc. est une multinationale américaine de télécommunications dont le siège est à Dallas, Texas. C'est :
- 🌍 La plus grande entreprise de télécommunications au monde (par revenu)
- 📱 Le 3ème fournisseur de services mobiles aux États-Unis
- 💰 Classée 13ème au Fortune 500 avec des revenus de **168,8 milliards $** (2022)

### Problématique
Les utilisateurs d'AT&T font face à une **exposition constante aux messages spam**, ce qui dégrade leur expérience utilisateur et peut présenter des risques de sécurité. AT&T a pu manuellement signaler les spams pendant un temps, mais recherche maintenant une **solution automatisée** pour :

- ✅ Détecter les spams en temps réel
- ✅ Protéger les utilisateurs sans intervention manuelle
- ✅ Réduire les coûts de modération
- ✅ Améliorer l'expérience client

---

## 📊 Jeu de données

### Structure
**Source** : Dataset SMS Spam Collection
**Format** : CSV (`spam-data.csv`)
**Taille** : 5,572 messages SMS

### Distribution
| Classe | Nombre | Pourcentage |
|--------|--------|-------------|
| **Ham (légitimes)** | 4,825 | 86.6% |
| **Spam** | 747 | 13.4% |

### Caractéristiques
```
Colonnes : v1 (label), v2 (message)
Encodage : latin-1
Langues  : Principalement anglais
```

### Insights sur les données
- **Longueur moyenne des messages Ham** : 71 caractères (~14 mots)
- **Longueur moyenne des messages Spam** : 139 caractères (~24 mots)
- **Les spams sont 2x plus longs** que les messages légitimes
- **Mots-clés spam fréquents** : FREE, WINNER, URGENT, CLAIM, PRIZE

### Exemples de messages

**Ham (légitimes)** :
```
"Ok lar... Joking wif u oni..."
"I'm gonna be home soon and i don't want to talk about this stuff anymore tonight"
"Nah I don't think he goes to usf, he lives around here though"
```

**Spam** :
```
"WINNER!! As a valued network customer you have been selected to receive a £900 prize reward!"
"Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121"
"URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot!"
```

---

## 🛠️ Stack technique

### Frameworks & Bibliothèques
```python
# Deep Learning
tensorflow, keras
tensorflow.keras.layers (Embedding, LSTM, Dense, Dropout, Bidirectional)

# Data Processing
pandas, numpy
sklearn (train_test_split, metrics)

# Text Processing
tensorflow.keras.preprocessing (Tokenizer, pad_sequences)

# Visualization
matplotlib, seaborn
```

### Environnement
- **Python** : 3.8+
- **TensorFlow** : 2.20.0
- **Jupyter Notebook** : Pour le développement interactif
- **GPU** : Non requis (entraînement rapide sur CPU)

---

## 📁 Structure du projet

```
att_project/
├── README.md                          # Documentation du projet
├── Contexte_projet.txt                # Brief et guide du projet
├── spam-data.csv                      # Dataset (5,572 SMS)
├── spam_detector_final.ipynb          # Notebook principal
├── att_spam_detector_lstm.h5          # Modèle LSTM entraîné (9 MB)
├── tokenizer.pkl                      # Tokenizer sauvegardé
├── model_params.pkl                   # Hyperparamètres du modèle
└── .gitignore                         # Fichier git ignore
```

---

## 🧠 Architecture du modèle

### Modèle : LSTM Bidirectionnel

```
Input (SMS texte)
    ↓
Tokenization + Padding (séquences de 100 tokens)
    ↓
┌─────────────────────────────────────┐
│  Embedding Layer (128 dimensions)   │  → Conversion mots → vecteurs
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  Bidirectional LSTM (64 units)      │  → Capture du contexte bidirectionnel
│  • Dropout : 0.2                    │
│  • Recurrent Dropout : 0.2          │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  Dense Layer (64 units, ReLU)       │  → Extraction de features
└─────────────────────────────────────┘
    ↓
│  Dropout (0.5)                      │  → Régularisation
    ↓
┌─────────────────────────────────────┐
│  Dense Layer (32 units, ReLU)       │  → Combinaison de features
└─────────────────────────────────────┘
    ↓
│  Dropout (0.3)                      │  → Régularisation
    ↓
┌─────────────────────────────────────┐
│  Dense Layer (1 unit, Sigmoid)      │  → Prédiction binaire (0-1)
└─────────────────────────────────────┘
    ↓
Output : Probabilité SPAM (0 = Ham, 1 = Spam)
```

### Hyperparamètres

| Paramètre | Valeur | Description |
|-----------|--------|-------------|
| **MAX_WORDS** | 5,000 | Taille du vocabulaire |
| **MAX_LEN** | 100 | Longueur maximale des séquences |
| **EMBEDDING_DIM** | 128 | Dimension des embeddings |
| **LSTM Units** | 64 | Unités LSTM (bidirectionnel = 128 total) |
| **Batch Size** | 32 | Taille des batches |
| **Epochs** | 15 | Maximum d'époques (early stopping) |
| **Optimizer** | Adam | Optimiseur adaptatif |
| **Loss** | Binary Crossentropy | Fonction de perte binaire |

### Techniques utilisées

✅ **Bidirectional LSTM** : Capture le contexte dans les deux sens (passé → futur, futur → passé)
✅ **Dropout régulier** : Prévient l'overfitting (0.3-0.5)
✅ **Recurrent Dropout** : Régularisation spécifique aux RNN
✅ **Early Stopping** : Arrête l'entraînement si pas d'amélioration (patience=3)
✅ **ReduceLROnPlateau** : Réduit le learning rate si stagnation
✅ **Stratified Split** : Préserve la distribution des classes (80/20)

---

## 🚀 Installation

### Prérequis
```bash
# Python 3.8 ou supérieur
python --version
```

### Étape 1 : Cloner le repository
```bash
git clone <repository-url>
cd att_project
```

### Étape 2 : Installer les dépendances
```bash
# Installer TensorFlow et les autres packages
pip install tensorflow pandas numpy scikit-learn matplotlib seaborn jupyter

# Vérifier l'installation
python -c "import tensorflow as tf; print(tf.__version__)"
```

### Étape 3 : Lancer le notebook
```bash
# Démarrer Jupyter Notebook
jupyter notebook spam_detector_final.ipynb
```

---

## 💻 Utilisation

### Option 1 : Exécuter le notebook complet
Ouvrir `spam_detector_final.ipynb` et exécuter toutes les cellules séquentiellement.

### Option 2 : Charger le modèle pré-entraîné
```python
import pickle
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Charger le modèle
model = load_model('att_spam_detector_lstm.h5')

# Charger le tokenizer
with open('tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

# Charger les paramètres
with open('model_params.pkl', 'rb') as f:
    params = pickle.load(f)

print("✅ Modèle chargé avec succès!")
```

### Option 3 : Faire des prédictions
```python
def predict_spam(message):
    """
    Prédit si un message est un spam

    Args:
        message (str): Le message à analyser

    Returns:
        tuple: (label, probabilité)
    """
    # Prétraitement
    sequence = tokenizer.texts_to_sequences([message])
    padded = pad_sequences(sequence, maxlen=params['MAX_LEN'], padding='post')

    # Prédiction
    prediction = model.predict(padded, verbose=0)[0][0]
    label = 'SPAM' if prediction > 0.5 else 'HAM'

    return label, prediction

# Exemples
messages = [
    "Hey, are you free for dinner tonight?",
    "WINNER!! You have won a $1000 prize! Call now!",
    "Meeting at 3pm in conference room B"
]

for msg in messages:
    label, prob = predict_spam(msg)
    emoji = "🚨" if label == 'SPAM' else "✅"
    print(f"{emoji} {label} ({prob:.2%}): {msg}")
```

**Résultat** :
```
✅ HAM (0.11%): Hey, are you free for dinner tonight?
🚨 SPAM (99.97%): WINNER!! You have won a $1000 prize! Call now!
✅ HAM (0.03%): Meeting at 3pm in conference room B
```

---

## 📈 Résultats & Performance

### Performances sur le Test Set (1,115 messages)

| Métrique | Score | Détail |
|----------|-------|--------|
| **Accuracy** | **98.83%** | 1,102 / 1,115 messages correctement classés |
| **Precision** | **100.00%** | Aucun faux positif (0 Ham classé Spam) |
| **Recall** | **91.28%** | 91.28% des spams détectés |
| **F1-Score** | **95.44%** | Équilibre précision/rappel |
| **Loss** | **0.0549** | Très faible erreur de classification |

### Performance par classe

**Classe Ham (messages légitimes) - 966 messages**
| Métrique | Score |
|----------|-------|
| Precision | 98.67% |
| Recall | 100.00% |
| F1-Score | 99.33% |

✅ **Aucun message légitime classé comme spam** (0 faux positifs)
✅ Tous les messages légitimes sont préservés

**Classe Spam - 149 messages**
| Métrique | Score |
|----------|-------|
| Precision | 100.00% |
| Recall | 91.28% |
| F1-Score | 95.44% |

✅ **Tous les messages détectés comme spam sont effectivement des spams**
⚠️ 13 spams (8.72%) ne sont pas détectés (faux négatifs)

### Matrice de confusion

```
                    Prédiction
              Ham           Spam
Réel  Ham    966 (100%)     0 (0%)      → 0 faux positifs
      Spam    13 (8.7%)   136 (91.3%)   → 13 faux négatifs
```

### Interprétation

✅ **Points forts** :
- **Precision parfaite (100%)** : Aucun message légitime n'est incorrectement bloqué
- **Recall excellent sur Ham (100%)** : Tous les messages légitimes passent
- **Accuracy très élevée (98.83%)** : Performance globale exceptionnelle
- **Pas de faux positifs** : Aucun risque de bloquer des messages importants

⚠️ **Point d'attention** :
- **Recall sur Spam (91.28%)** : 13 spams sur 149 ne sont pas détectés
- Ces spams non détectés sont souvent des messages subtils ou ambigus

**Conclusion** : Le modèle privilégie la **protection des messages légitimes** (0 faux positifs) tout en maintenant une excellente détection du spam (91.28%). Ce compromis est **optimal pour un environnement de production** où bloquer un message important serait plus critique que laisser passer quelques spams.

### Courbes d'apprentissage

**Loss** : Décroissance rapide et convergence en ~6 époques
**Accuracy** : Atteint 98%+ dès l'époque 2, stable ensuite
**Early Stopping** : Activé à l'époque 6 (pas d'amélioration après époque 3)

---

## 🔍 Analyse des erreurs

### Faux Positifs : 0 cas ✅
Aucun message légitime n'a été incorrectement classé comme spam. **Performance parfaite** sur cette métrique critique.

### Faux Négatifs : 13 cas (8.72% des spams)

Exemples de spams non détectés :

1. **"ringtoneking 84484"**
   - Confiance : 0.50% (classé Ham)
   - Raison : Message très court, pas de mots-clés spam évidents

2. **"Sorry I missed your call let's talk when you have the time. I'm on 07090201529"**
   - Confiance : 0.09% (classé Ham)
   - Raison : Ton conversationnel, ressemble à un message légitime

3. **"Latest News! Police station toilet stolen, cops have nothing to go on!"**
   - Confiance : 1.57% (classé Ham)
   - Raison : Ressemble à une blague, pas de call-to-action spam

4. **"Bloomberg - Message center +447797706009 Why wait? Apply for your future http://careers.bloomberg.com"**
   - Confiance : 33.45% (classé Ham)
   - Raison : Message professionnel légitime de Bloomberg

**Conclusion** : Les faux négatifs sont majoritairement des **spams subtils** ou des **messages ambigus** qui ressemblent à du contenu légitime. Le modèle est conservateur pour éviter les faux positifs.

---

## 🧪 Tests sur nouveaux messages

Le modèle a été testé sur 8 messages inédits :

| Message | Prédiction | Confiance |
|---------|------------|-----------|
| "Hey, are you free for dinner tonight?" | ✅ HAM | 0.11% |
| "WINNER!! You have won a $1000 prize! Call now!" | 🚨 SPAM | **99.97%** |
| "Can you pick up some milk on your way home?" | ✅ HAM | 0.02% |
| "URGENT: Your account will be closed. Click here!" | 🚨 SPAM | **75.09%** |
| "Meeting at 3pm in conference room B" | ✅ HAM | 0.03% |
| "Congratulations! FREE iPhone. Text YES to claim" | 🚨 SPAM | **99.77%** |
| "Sorry I'm running late, be there in 10 minutes" | ✅ HAM | 0.05% |
| "CLAIM YOUR FREE PRIZE NOW! Limited time!!" | 🚨 SPAM | **99.20%** |

**Résultat** : 8/8 prédictions correctes (100%) avec des niveaux de confiance très élevés.

