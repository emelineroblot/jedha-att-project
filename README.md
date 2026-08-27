# AT&T Spam Detector

## Détection automatique de SPAM par Deep Learning

Projet de formation Jedha — détecteur de spam SMS pour **AT&T Inc.**, entraîné
uniquement sur le contenu textuel des messages.

**Livrable** : `spam_detector_final.ipynb` — un notebook qui exécute le preprocessing,
entraîne **quatre familles de modèles** (du baseline trivial au transfer learning) et
énonce les performances atteintes.

---

## Résultat en une ligne

> **F1 de 0,9435 sur la classe spam** (accuracy 98,64 %, ROC-AUC 0,990), mesuré sur
> 1 028 messages de test dont 124 spams, **après suppression de 435 doublons qui
> faisaient fuiter 11,6 % du jeu de test dans le jeu d'entraînement**.
>
> Au seuil de production retenu (0,935, réglé sur la validation selon un coût métier
> de 10:1), le modèle bloque **103 spams sur 124 sans bloquer un seul message
> légitime** : precision 100 %, recall 83,06 %.

Le baseline à battre — tout classer en « ham » — atteint déjà **87,94 %** d'accuracy.
C'est pourquoi la métrique de décision de ce projet est le **F1 sur la classe spam**,
pas l'accuracy.

---

## Contexte business

AT&T Inc. est la plus grande entreprise de télécommunications au monde par le revenu
(168,8 Md$ en 2022, 13ᵉ au Fortune 500). Ses utilisateurs subissent une exposition
constante aux SMS indésirables. Le signalement manuel ne passe pas à l'échelle : il
faut une détection automatique.

**L'arbitrage métier est asymétrique**, et c'est lui qui pilote tout le projet :

| Erreur | Conséquence | Coût |
|---|---|---|
| **Faux positif** — un SMS légitime est bloqué | Code bancaire perdu, message d'un proche jamais reçu | **Élevé**, et directement imputable à l'opérateur |
| **Faux négatif** — un spam passe | Désagréable | **Faible** : c'est la situation actuelle sans filtre |

Le seuil de décision est donc choisi en minimisant `10 × FP + 1 × FN`, et non laissé
à la valeur par défaut de 0,5.

---

## Données

**Source** : UCI *SMS Spam Collection* — Almeida & Gómez Hidalgo, 2011.

### Nettoyage : trois problèmes réels dans le fichier source

| Problème | Constat | Traitement |
|---|---|---|
| **Colonnes `Unnamed`** | 50 lignes ont leur message débordé sur `Unnamed: 2/3/4` (guillemets mal échappés) | Texte reconstitué, pas jeté |
| **Encodage** | 258 messages contiennent `å£` au lieu de `£` | Cause identifiée : UTF-8 interprété en MacRoman → aller-retour d'encodage |
| **Doublons** | 435 messages strictement identiques | Supprimés **avant** le split |

> **`£` est un marqueur de spam majeur** : 33,9 % des spams en contiennent. Corrompu,
> il était tokenisé comme un mot exotique et le signal était perdu.

### Fuite de données : le point le plus important du nettoyage

Sans déduplication, `train_test_split` répartit les doublons des deux côtés :
**129 des 1 115 messages de test (11,6 %) étaient présents à l'identique dans le train**,
dont 30 des 149 spams. Un cinquième des spams de test pouvait donc être classé
correctement par simple mémorisation.

La déduplication se fait en **deux temps**, et c'est le point subtil :

```
1. sur le texte brut                    → 414 doublons
2. sur le texte normalisé               →  21 doublons supplémentaires
```

Après normalisation, deux spams qui ne différaient que par leur numéro de téléphone
(`...call 09061701461` / `...call 08007654321`) deviennent **le même exemple** pour le
modèle. La déduplication doit porter sur la représentation réellement vue par le
modèle, pas sur le fichier source.

### Dataset final

| | Messages | Part |
|---|---|---|
| Ham | 4 516 | 87,9 % |
| Spam | 621 | 12,1 % |
| **Total** | **5 137** | (5 572 bruts − 435 doublons) |

### Split en trois, stratifié

| Jeu | Taille | Rôle |
|---|---|---|
| Train | 3 287 | Apprentissage des poids |
| **Validation** | **822** | EarlyStopping **et choix du seuil** |
| Test | 1 028 (124 spams) | Mesure finale, consulté une seule fois |

Le notebook vérifie par assertion qu'aucun message ne fuit entre les trois jeux,
sur les deux représentations (texte normalisé et texte brut).

> **Le seuil de décision est réglé sur la validation, jamais sur le test.** Un seuil
> choisi en regardant le test est un paramètre appris sur le test : le score rapporté
> ne serait plus une estimation honnête de la performance en production.

---

## Modèles et résultats

Tous les modèles sont évalués sur **le même jeu de test**. Le tableau est **généré par
code** depuis un registre de résultats : aucun chiffre n'est recopié à la main.

### Performances sur le jeu de test (1 028 messages, 124 spams), seuil 0,5

| Modèle | Accuracy | Precision | Recall | **F1 (spam)** | ROC-AUC | FP | FN |
|---|---|---|---|---|---|---|---|
| **TF-IDF + Régression logistique** | 0,9864 | 0,9435 | 0,9435 | **0,9435** | 0,9898 | 7 | 7 |
| **DistilBERT** (transfer learning) | 0,9864 | 0,9583 | 0,9274 | **0,9426** | **0,9945** | 5 | 9 |
| TF-IDF + Naive Bayes | 0,9844 | 0,9909 | 0,8790 | 0,9316 | 0,9865 | 1 | 15 |
| BiLSTM | 0,9825 | 0,9649 | 0,8871 | 0,9244 | 0,9835 | 4 | 14 |
| BiLSTM — tête dense simplifiée | 0,9805 | 0,9407 | 0,8952 | 0,9174 | 0,9893 | 7 | 13 |
| BiLSTM + `class_weight` | 0,9786 | 0,9113 | 0,9113 | 0,9113 | 0,9804 | 11 | 11 |
| Baseline trivial (tout ham) | 0,8794 | 0,0000 | 0,0000 | 0,0000 | — | 0 | 124 |

### Ces écarts ne sont pas significatifs, et il faut le dire

La validation croisée 5 folds donne **F1 = 0,9442 ± 0,0101**. L'écart-type inter-folds
(0,0101) est **onze fois plus grand** que l'écart entre la régression logistique
(0,9435) et DistilBERT (0,9426).

**Sur ce jeu de test, ces deux modèles sont à égalité.** Les départager sur la
troisième décimale n'aurait aucun sens statistique. Le classement ci-dessus est
indicatif, pas un verdict.

### Le point qui compte : un baseline de 5 lignes fait aussi bien

Une régression logistique sur TF-IDF fait au moins aussi bien qu'un BiLSTM et qu'un
DistilBERT fine-tuné. Sur un corpus de 5 000 messages, très lexical — les spams se
signalent par un vocabulaire commercial explicite (`FREE`, `WINNER`, `claim`, `£`) —
**le deep learning n'apporte aucun gain d'accuracy**.

C'est un résultat, pas un échec : sans baseline mesuré, on ne peut pas savoir si un
modèle complexe sert à quelque chose.

---

## Choix du seuil de décision

Le seuil 0,5 est une valeur par défaut, pas un choix. Les trois seuils testés
(les deux premiers réglés sur la **validation**, appliqués ensuite au **test**) :

| Seuil | Valeur | Precision | Recall | F1 | FP | FN | Coût (10×FP+FN) |
|---|---|---|---|---|---|---|---|
| Défaut | 0,500 | 0,9435 | 0,9435 | **0,9435** | 7 | 7 | 77 |
| Optimal F1 (validation) | 0,530 | 0,9431 | 0,9355 | 0,9393 | 7 | 8 | 78 |
| **Coût métier 10:1 (retenu)** | **0,935** | **1,0000** | 0,8306 | 0,9075 | **0** | 21 | **21** |

**Interprétation.** Le seuil retenu sacrifie 11 points de rappel pour éliminer
*tous* les faux positifs. C'est un choix délibéré, pas une optimisation aveugle du
F1 : pour un opérateur télécom, bloquer le SMS de confirmation bancaire d'un client
coûte bien plus cher que laisser passer un spam de plus.

### Projection sur 1 000 000 de SMS reçus

| | Volume |
|---|---|
| Spams bloqués | 100 195 |
| Spams passés au travers | 20 428 |
| **Messages légitimes bloqués à tort** | **0** |

C'est la dernière ligne qui pilote le choix du seuil : c'est la seule erreur dont
l'opérateur est directement responsable vis-à-vis de son client.

---

## Transfer learning

L'énoncé le suggère explicitement :

> *You do not have access to a whole lot of data, perhaps channeling the power of a
> more sophisticated model trained on billions of observations might help!*

**DistilBERT** (`distilbert-base-uncased`, 66 955 010 paramètres, contre 749 185 pour
le BiLSTM) a été fine-tuné 2 epochs sur CPU (15 min), lr 2e-5, `max_length=64`.

### Ce que le transfer learning apporte réellement ici

**Pas l'accuracy** — DistilBERT est à égalité avec une régression logistique.

**La robustesse aux graphies déformées**, mesurée explicitement. Les spammeurs écrivent
`FR33`, `cl4im`, `W1NNER` pour passer les filtres lexicaux. Le notebook prend les vrais
spams du jeu de test détectés par les deux modèles, leur applique une substitution
leetspeak, et compte combien sont encore détectés (**107 spams** concernés) :

| | BiLSTM | DistilBERT |
|---|---|---|
| Probabilité moyenne avant | 99,0 % | 99,7 % |
| Probabilité moyenne après | 94,1 % | 99,9 % |
| **Encore détectés** | **96,3 %** | **100,0 %** |
| Spams perdus | 4 | 0 |

Le mécanisme est vérifiable : le vocabulaire du BiLSTM est figé à 5 000 mots, donc
`fr33` devient un `<OOV>` vide de sens. Le tokenizer WordPiece de DistilBERT le découpe
en sous-mots (`fr` + `##33`) et conserve une partie du signal.

L'avantage est **modeste** à ce niveau de déformation, mais il va dans le sens attendu —
et c'est exactement ce qu'un jeu de test figé ne peut pas mesurer.

---

## Architecture du BiLSTM

```
Input (100 tokens)
    ↓ Embedding (5 000 mots × 128 dims)
    ↓ Bidirectional LSTM (64 unités → 128)
    ↓ Dense (64, ReLU) + Dropout (0.5)
    ↓ Dense (32, ReLU) + Dropout (0.3)
    ↓ Dense (1, Sigmoid)
```

**749 185 paramètres.** EarlyStopping (patience 3, `restore_best_weights`) +
ReduceLROnPlateau, `validation_data` explicite.

Deux variantes ont été testées en ablation : `class_weight` équilibré (recall spam ↑,
mais 11 faux positifs au lieu de 4) et une tête dense simplifiée (résultat équivalent —
la profondeur de la tête n'apportait rien).

`recurrent_dropout` a été retiré : il désactive le noyau LSTM optimisé et divise la
vitesse d'entraînement par ~5 pour un gain de régularisation nul ici.

---

## Reproductibilité

Toutes les graines sont fixées (`random`, `numpy`, `tensorflow`, `torch`), et
`TF_ENABLE_ONEDNN_OPTS=0` garantit un calcul CPU déterministe. **Deux exécutions du
notebook donnent exactement les mêmes chiffres** — c'est ce qui permet au README de
rester aligné sur le notebook.

Le notebook a été exécuté de bout en bout (« Restart & Run All ») : **46 cellules de
code, compteurs d'exécution contigus de 1 à 46, aucune erreur.**

---

## Installation

```bash
pip install -r requirements.txt
jupyter notebook spam_detector_final.ipynb
```

Python 3.11+ (testé sur 3.13.5), TensorFlow 2.20, Keras 3.13, PyTorch 2.13 CPU,
transformers 5.1. Aucun GPU requis (~20 min de bout en bout, dominées par le
fine-tuning de DistilBERT).

> **Proxy TLS d'entreprise** : si le téléchargement HuggingFace échoue avec
> `CERTIFICATE_VERIFY_FAILED`, le notebook reconstitue automatiquement un bundle CA
> depuis le magasin de certificats Windows (section 7). Aucune vérification SSL n'est
> désactivée.

---

## Utilisation du modèle sauvegardé

```python
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

modele = load_model('att_spam_detector_lstm.keras')
tokenizer = pickle.load(open('tokenizer.pkl', 'rb'))
params = pickle.load(open('model_params.pkl', 'rb'))

def predire_spam(message):
    seq = tokenizer.texts_to_sequences([normalise(message)])   # normalise() : cf. notebook §4
    pad = pad_sequences(seq, maxlen=params['MAX_LEN'],
                        padding=params['padding'], truncating=params['truncating'])
    proba = float(modele.predict(pad, verbose=0)[0][0])
    return ('SPAM' if proba > params['seuil_lstm'] else 'HAM'), proba
```

`model_params.pkl` embarque le **seuil de décision** en plus des hyperparamètres : un
modèle sauvegardé sans son seuil est inutilisable, on ne saurait pas où couper. Les
paramètres de padding y sont aussi stockés, ce qui garantit que l'inférence encode le
texte **exactement** comme l'entraînement.

Le notebook vérifie que le modèle rechargé depuis le disque produit des prédictions
strictement identiques (écart maximal mesuré : `0.00e+00`).

### Démonstration sur 8 messages inédits

| Message | Attendu | BiLSTM | DistilBERT |
|---|---|---|---|
| Hey, are you free for dinner tonight? | HAM | ✅ 0,5 % | ✅ 0,1 % |
| WINNER!! You have won a $1000 prize! Call now to claim! | SPAM | ✅ 99,5 % | ✅ 99,7 % |
| Can you pick up some milk on your way home? | HAM | ✅ 0,1 % | ✅ 0,1 % |
| URGENT: Your account will be closed. Click here immediately! | SPAM | ❌ 6,7 % | ✅ 65,7 % |
| Meeting at 3pm in conference room B | HAM | ✅ 0,0 % | ✅ 2,1 % |
| Congratulations! You've been selected for a FREE iPhone… | SPAM | ✅ 88,6 % | ✅ 99,8 % |
| Sorry I'm running late, be there in 10 minutes | HAM | ✅ 0,0 % | ✅ 0,1 % |
| CLAIM YOUR FREE PRIZE NOW! Limited time offer!!! | SPAM | ✅ 88,1 % | ✅ 99,7 % |
| | | **7/8** | **8/8** |

Le seul échec du BiLSTM est un message de **phishing** sans marqueur commercial
(`URGENT`, `account`, `click here`) — un registre sous-représenté dans un corpus de
2011, dominé par le spam publicitaire. DistilBERT le rattrape.

---

## Analyse des erreurs

Au seuil retenu : **0 faux positif**, 21 faux négatifs.

Les spams manqués ne sont pas plus courts que les autres (138 vs 136 caractères), mais
ils affichent nettement moins de marqueurs commerciaux explicites : **52 % contre 70 %**
pour les spams détectés. Ce sont des messages au ton conversationnel, des quiz, ou des
marques légitimes détournées :

```
"In The Simpsons Movie released in July 2007 name the band that died..."   6,6 %
"dating:i have had two of these. Only started after i sent a text..."     10,7 %
```

C'est la limite d'un modèle purement lexical, et l'argument principal pour un
réentraînement continu en production.

---

## Limites

- **Taille du jeu de test** : 1 028 messages dont 124 spams. Le notebook affiche les
  intervalles de Wilson à 95 % : la precision de 100 % au seuil retenu repose sur
  103 détections, son IC est **[96,4 % ; 100 %]**. On ne revendique pas la perfection.
- **Corpus daté (2011) et anglophone** : le spam SMS de 2026 a évolué (smishing,
  usurpation de marque, liens raccourcis). C'est exactement le cas où le BiLSTM échoue
  dans la démo ci-dessus.
- **Vocabulaire figé à 5 000 mots** pour le BiLSTM (couverture 96 % des occurrences) :
  tout mot nouveau devient `<OOV>`.

## Pistes de mise en production

1. **Boucle de retour utilisateur** : le bouton « signaler comme spam » alimente le jeu
   d'entraînement, réentraînement mensuel.
2. **Surveillance de la dérive** : suivre la distribution des probabilités prédites ;
   un décalage signale que les spammeurs ont changé de méthode.
3. **Deux seuils plutôt qu'un** : bloquer au-dessus d'un seuil haut, mettre en
   quarantaine dans la zone d'incertitude, laisser passer en dessous.
4. **A/B test du seuil** sur une fraction du trafic avant généralisation.

---

## Structure du projet

```
jedha-att-project/
├── README.md                       # Ce document
├── requirements.txt                # Dépendances épinglées
├── spam-data.csv                   # Dataset (5 572 SMS bruts)
├── spam_detector_final.ipynb       # Notebook principal (exécuté de bout en bout)
├── att_spam_detector_lstm.keras    # BiLSTM entraîné (format natif Keras 3)
├── att_spam_detector_lstm.h5       # Idem, format legacy (compatibilité)
├── tokenizer.pkl                   # Tokenizer Keras
├── model_params.pkl                # Hyperparamètres + seuils de décision
├── metrics.json                    # Métriques de tous les modèles
└── distilbert_spam/                # DistilBERT fine-tuné (~257 Mo, non versionné)
```
