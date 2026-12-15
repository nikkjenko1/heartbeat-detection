# Detekcija abnormalnega srčnega utripa (EKG)

Študijski projekt pri predmetu Digitalno procesiranje signalov (DPS).

Program v dvokanalnem EKG zapisu **106** iz baze [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/) samodejno najde srčne utripe in jih razvrsti na **normalne (N)** in **ventrikularne / abnormalne (V)**. Iz prvih anotiranih utripov zgradi dva referenčna templata, nato pa s korelacijo med signalom in templatoma poišče vse utripe v celotnem zapisu.

> Celoten opis metod, slik in analize napak je v poročilu `Porocilo_EKG_NV_detekcija.pdf`.

## Rezultati

Zapis 106: 1507 N in 520 V referenčnih utripov, fs = 360 Hz, toleranca ujemanja ±20 vzorcev (~56 ms).

| Kanal | Tip | Zaznano | Referenca | Precision | Recall | F1 |
|:-----:|:---:|:-------:|:---------:|:---------:|:------:|:-----:|
| 1 | N | 1553 | 1507 | 0.969 | 0.999 | **0.984** |
| 1 | V | 463 | 520 | 0.985 | 0.877 | **0.928** |
| 2 | N | 1461 | 1507 | 0.916 | 0.889 | **0.902** |
| 2 | V | 466 | 520 | 0.858 | 0.769 | **0.811** |

Kanal 2 je bistveno težji: R-vrh tam sproti obrača polariteto (~78 % negativnih, ~22 % pozitivnih), N in V templata pa sta si zelo podobna (cosine podobnost 0.76 proti 0.47 pri kanalu 1).

## Kako deluje

1. **Predobdelava**: odstranitev baseline drifta (medianski filter), pasovni filter 0.5–40 Hz (Butterworth, `filtfilt`), rahlo glajenje (Savitzky–Golay) in notch filter pri 60 Hz.
2. **Gradnja templatov**: iz prvih 30 anotiranih N in V utripov. Okoli vsake anotacije se poišče pravi R-vrh, izreže okno, normalizira, outlierji se izločijo, ostali se povprečijo.
3. **Detekcija s korelacijo**: drsna korelacija med signalom in templatoma, iskanje vrhov (`find_peaks`) z minimalno razdaljo 400 ms (da se T-val ne zamenja za nov utrip).
4. **Klasifikacija N/V**: vsak najden utrip dobi natanko eno oznako glede na to, kateri templat se bolje ujema.

### Posebnosti za kanal 2

- **Polarity-normalizirani templat**: pred povprečenjem se vsak utrip poravna na prevladujočo polariteto.
- **Lokalno normalizirana korelacija** (Pearsonov koeficient na vsaki poziciji, računan z rolling sum) in energijski filter, ker amplituda v tem kanalu niha.
- **Daljše post-R okno** (`PRE2=10, POST2=110`), ki zajame del signala, kjer se N in V najbolj razlikujeta.
- **Klasifikacijska margina** (0.12): utrip je V le, če `score_v - score_n > 0.12`. Brez nje se veliko pravih N utripov napačno označi kot V.

## Zagon

Potrebuješ Python 3 in naslednje knjižnice:

```bash
pip install numpy scipy pandas matplotlib
```

Podatke postavi v mapo `ecg_data/`:

```
heartbeat-detection/
├── ecg_detect.py
├── Porocilo_EKG_NV_detekcija.pdf
├── README.md
└── ecg_data/
    ├── 106.mat       #dvokanalni EKG signal
    └── 106NV.txt     #anotacije: indeks utripa + tip (N / V)
```

Nato:

```bash
python ecg_detect.py
```

Program izpiše statistiko (zaznano, zadetki, precision, recall, F1) za oba kanala ter primerjavo števila zaznanih utripov med kanaloma. Grafa z izsekom signala, korelacijami in templati se shranita kot `kanal_1.png` in `kanal_2.png`.

## Omejitve

- Templata se gradita le iz prvih 30 pojavitev vsakega tipa, zato se lahko ujemanje proti koncu zapisa poslabša, če se morfologija spreminja.
- Prag detekcije in klasifikacijska margina so kalibrirani na istih anotacijah, na katerih so rezultati izmerjeni (in-sample), zato rahlo precenjujejo uspešnost na novih podatkih.
- Testirano samo na zapisu 106, na drugih pacientih in vrstah aritmij ni preverjeno.
- Linearna korelacija je občutljiva na časovni premik in raztezanje QRS-kompleksa. Možne nadgradnje so DTW, dodatne značilke (širina QRS) ali majhna nevronska mreža (1D-CNN).

## Podatki

Zapis 106 je del baze MIT-BIH Arrhythmia Database na [PhysioNetu](https://physionet.org/):

- Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng in Medicine and Biology 20(3):45–50, 2001.
- Goldberger AL et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23):e215–e220, 2000.
