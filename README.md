# World Class Smart Gym – AI-Based Crowd Prediction

**Predicția nivelului de aglomerație într-o sală de fitness folosind algebră liniară, statistică și regresie liniară.**

- **Universitate:** Academia de Studii Economice din București (ASE)
- **Facultate:** Cibernetică, Statistică și Informatică Economică (CSIE)
- **Disciplina:** Matematică – Anul I
- **Studiu de caz:** World Class
- **Tip proiect:** prototip didactic în Python

> **Notă privind datele:** setul de date inclus este simulat în scop educațional. Nu reprezintă date oficiale World Class și nu a fost furnizat de companie. Pragurile pentru nivelul de aglomerație sunt ipoteze ilustrative, nu standarde oficiale.

## 1. Descrierea proiectului

Proiectul propune un prototip care estimează numărul de persoane aflate într-o sală de fitness în funcție de oră și ziua săptămânii. Scopul este să ofere utilizatorilor o orientare asupra intervalelor potențial mai libere și să ilustreze cum analiza datelor poate sprijini deciziile operaționale ale unei companii din domeniul fitness.

Programul folosește un set de observații simulate, construiește un model de regresie liniară, evaluează predicțiile și generează grafice.

## 2. Metode matematice utilizate

### Algebră liniară

- Reprezentarea observațiilor prin matricea de caracteristici `X`.
- Transpusa matricei și produsul matriceal.
- Rangul matricei.
- Regresie liniară prin metoda celor mai mici pătrate (OLS).
- Estimarea coeficienților modelului prin rezolvarea problemei `min ||Xβ − y||²`.

În formă teoretică, dacă matricea `XᵀX` este inversabilă, soluția ecuațiilor normale este:

`β = (XᵀX)⁻¹ Xᵀy`.

În cod este folosit `numpy.linalg.lstsq`, o metodă numerică stabilă pentru rezolvarea problemei celor mai mici pătrate.

### Statistică și evaluarea modelului

- Media aritmetică și deviația standard.
- Eroarea absolută medie (MAE).
- Rădăcina erorii pătratice medii (RMSE).
- Coeficientul de determinare `R²`.

### Modelare predictivă

Modelul folosește ora, pătratul orei, indicatorul de weekend și indicatori pentru intervalele de vârf. Coeficienții sunt estimați pe o parte din date, iar performanța este verificată pe observații păstrate separat.

## 3. Structura repository-ului

```text
World-Class-Smart-Gym-AI/
├── data/
│   └── attendance_data.csv
├── outputs/
│   └── (graficele și predicțiile se generează la rulare)
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 4. Cum se rulează proiectul

Este necesar Python 3.10 sau o versiune mai nouă.

1. Descarcă sau clonează repository-ul.
2. Deschide terminalul în folderul proiectului.
3. Instalează bibliotecile:

```bash
pip install -r requirements.txt
```

4. Rulează programul:

```bash
python main.py
```

La final, folderul `outputs/` va conține:

- `real_vs_predicted.png` – comparația dintre valorile reale simulate și predicțiile modelului;
- `average_crowd_by_hour.png` – aglomerația medie estimată în funcție de oră;
- `weekly_predictions.csv` – predicțiile pentru o săptămână demonstrativă.

## 5. Interpretarea rezultatelor

Programul afișează indicatorii de evaluare și identifică intervalele cu cel mai mic, respectiv cel mai mare număr estimat de persoane. Rezultatele trebuie interpretate ca demonstrație a metodei, nu ca prognoză operațională pentru o anumită locație World Class.

## 6. Limitări și dezvoltări viitoare

- Datele sunt simulate și nu surprind toate particularitățile unei săli reale.
- Modelul este un prototip de regresie liniară, nu un sistem AI implementat de World Class.
- Pentru utilizare reală ar fi necesare date anonimizate, colectate în mod legal, din mai multe locații și perioade.
- Modelul ar putea fi extins prin comparația cu alte metode de predicție și prin actualizarea periodică a datelor.

## 7. Concluzie

Proiectul ilustrează modul în care algebra liniară și statistica pot fi aplicate unei probleme de business din industria fitness. Printr-un model predictiv simplu, datele istorice pot fi transformate în estimări utile pentru planificarea vizitelor și înțelegerea intervalelor aglomerate.
