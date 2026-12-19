# Seven-Class Mental-Health Text Classification

<a href="https://colab.research.google.com/github/nafisanazlee/CSE440-project/blob/main/notebook/project.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

CSE440 (Natural Language Processing) lab project, BRAC University.
We compare classical, recurrent and transformer models for classifying social-media posts into seven mental-health classes.

> **Not a diagnostic tool.** These models are a course project. They must not be used to make decisions about any person. The dataset contains posts about suicide and self-harm.

## Team

| Name | Student ID |
|---|---|
| Nafisa Karim Nazlee | 24211008 |
| Rafeed Ahmed | 24301069 |
| Tazreean Shahariyr | 24301501 |
| Avinabo Tarafder | 22101004 |

## Results

Test-set scores of each model's best configuration, chosen on validation macro-F1. The 95% intervals come from 1,000 bootstrap resamples of the 7,626 test posts.

| Model | Best run | Accuracy | Macro-F1 | Weighted-F1 | 95% interval (macro-F1) |
|---|---|---|---|---|---|
| **BERT** | BERT_c3 | **0.8041** | **0.7687** | **0.8050** | 0.7540–0.7817 |
| Logistic Regression (TF-IDF) | LR_c3 | 0.7773 | 0.7265 | 0.7762 | 0.7113–0.7413 |
| BiGRU (frozen GloVe) | BiGRU_c3 | 0.7564 | 0.7080 | 0.7579 | 0.6935–0.7207 |
| GRU (frozen GloVe) | GRU_c3 | 0.7360 | 0.6884 | 0.7352 | 0.6737–0.7019 |
| BiLSTM (frozen GloVe) | BiLSTM_c3 | 0.7380 | 0.6864 | 0.7353 | 0.6708–0.7008 |
| LSTM (frozen GloVe) | LSTM_c3 | 0.7266 | 0.6666 | 0.7297 | 0.6531–0.6800 |
| Random Forest (TF-IDF) | RF_c2 | 0.7200 | 0.6424 | 0.7135 | 0.6233–0.6592 |
| Naive Bayes (TF-IDF) | NB_c3 | 0.6894 | 0.6126 | 0.6967 | 0.5973–0.6284 |
| BiSimpleRNN | BiSimpleRNN_c4 | 0.5990 | 0.5165 | 0.5806 | 0.5025–0.5302 |
| SimpleRNN | SimpleRNN_c4 | 0.5447 | 0.3880 | 0.5382 | 0.3755–0.3999 |

![Test macro-F1 with 95% bootstrap intervals](figures/test_macro_f1_ci.png)

**Main findings**
- BERT is the best model. Its lead over Logistic Regression (0.042) has a paired bootstrap interval of 0.027–0.057.
- TF-IDF with Logistic Regression is a strong, cheap baseline: 78 s of training against 659 s on a GPU for the best BERT run. Its lead over BiGRU (0.018) is within our run-to-run variation, so the two are close.
- Simple RNNs trained unstably. Gradient clipping helped SimpleRNN only a little.
- The most frequent error is Depression predicted as Suicidal. BERT made it on 570 of 2,258 Depression test posts.
- The two smallest classes, Personality disorder and Stress, are the hardest.

## Dataset

[*Sentiment Analysis for Mental Health*](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health) on Kaggle (Sarkar, 2024), file `Combined Data.csv`, with columns `statement` (text) and `status` (label).

- **Classes:** Normal, Depression, Suicidal, Anxiety, Bipolar, Stress, Personality disorder.
- **Raw:** 53,043 posts. **After cleaning:** 50,943. Cleaning removed missing texts, every copy of texts that appear with more than one label, and duplicate texts.
- **Split:** stratified 70/15/15 with seed 42: 35,652 train, 7,631 validation and 7,626 test posts.
- **Imbalance:** after cleaning, Normal is 17.8 times larger than Personality disorder. Models are trained with class weights and ranked by macro-F1.

The dataset is **not included** in this repository. `data/splits/` holds only the `row_id` lists of each split, so the exact split can be rebuilt from the original file.

## Methods

| Phase | What it does |
|---|---|
| 0 | Setup: Google Drive, seeds, imports and a shared `tuning_log` |
| 1 | EDA, cleaning and the train/validation/test split |
| 2 | Compares five preprocessing pipelines (P0 to P4) with a fixed TF-IDF and Logistic Regression probe |
| 3 | Representations: TF-IDF, Word2Vec (skip-gram, trained on the training split) and GloVe 6B 100d |
| 4 | Logistic Regression, Multinomial Naive Bayes and Random Forest |
| 5 | SimpleRNN, GRU and LSTM, each unidirectional and bidirectional |
| 6 | Fine-tuned `bert-base-uncased` with a class-weighted loss |
| 7 | Picks the best configuration of each model on validation macro-F1 |
| 8 | Test evaluation, bootstrap intervals and error analysis |

Every model was tuned on the validation set with at least three configurations. TF-IDF, the tokenizer, Word2Vec and the label encoder are fitted on the training split only. The test set is used once per model.

## How to run

The notebook is written for **Google Colab** with a **T4 GPU** (free tier).

1. Download `Combined Data.csv` from Kaggle and upload it to your Google Drive at `MyDrive/CSE440_Project/data/raw/Combined Data.csv`.
2. Open `notebook/project.ipynb` in Colab with the badge above and choose **Runtime → Change runtime type → T4 GPU**.
3. Run the cells in order. The first cell mounts Drive and creates the project folders under `BASE = "/content/drive/MyDrive/CSE440_Project"`. GloVe 6B is downloaded automatically from Stanford NLP on first use.
4. After a runtime restart, rerun the Phase 0 setup cells and the cells that load the splits and the label encoder, then continue. Each phase loads what it needs from Drive. Runs already in `results/tuning_log.csv` are skipped.

**Approximate training times on a T4:** classical models up to about 10 minutes per run (Random Forest is the slowest), recurrent models under 3 minutes per run, and BERT 7–15 minutes per run.

Library versions used in Colab are listed in `requirements.txt`. Results can differ slightly between runs, because GPU training is not fully deterministic even with a fixed seed. Two reruns differed by 0.005 and 0.020 validation macro-F1.

## Repository structure

```
├── notebook/project.ipynb   # the full pipeline, one section per phase
├── data/splits/             # row_id lists of the train, validation and test splits (no text)
├── figures/                 # EDA plots, training curves, confusion matrices, comparisons
├── results/                 # test_results.csv, bootstrap_ci.csv, tuning_log.csv
├── requirements.txt
└── README.md
```

Trained models, embeddings and any file that contains post text are kept on Google Drive and excluded by `.gitignore`.

## Limitations

- Each configuration was trained once with one seed, so gaps below about 0.02 macro-F1 are not reliable.
- One fixed split was used.
- Labels come from the original source datasets, not from clinicians.
- BERT reads only the first 128 tokens of each post.
- Normal posts are much shorter than the others (median 10 words against 86–133), so post length may act as a shortcut.

## References

- Suchintika Sarkar. 2024. *Sentiment Analysis for Mental Health*. Kaggle dataset.
- Jacob Devlin, Ming-Wei Chang, Kenton Lee and Kristina Toutanova. 2019. BERT: Pre-training of deep bidirectional transformers for language understanding. NAACL.
- Jeffrey Pennington, Richard Socher and Christopher Manning. 2014. GloVe: Global vectors for word representation. EMNLP.
- Tomas Mikolov, Kai Chen, Greg Corrado and Jeffrey Dean. 2013. Efficient estimation of word representations in vector space. arXiv:1301.3781.

