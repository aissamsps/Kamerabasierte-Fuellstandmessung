Masterarbeit: Entwicklung und Umsetzung einer KI-Bilddatenverarbeitung
zur Füllstandbestimmung mit transparenten Flüssigkeiten

Autor: Aissam El Mesoudi Hochschule: Hochschule Merseburg Studiengang:
Automatisierungstechnik und Informatik

1. PROJEKTÜBERSICHT

In diesem Projekt wurde ein KI-basiertes Verfahren zur kameragestützten
Bestimmung des Füllstands transparenter Flüssigkeiten entwickelt und
experimentell untersucht.

Dazu wird ein vortrainiertes Convolutional Neural Network (CNN) auf
Basis von ResNet-18 mithilfe von Transfer Learning an eine
Regressionsaufgabe angepasst. Das Modell verarbeitet Bilder einer
Füllstandssäule und gibt einen kontinuierlichen Füllstandswert in
Millimetern aus.

2. VERSUCHSAUFBAU UND DATENERFASSUNG

Die Bilddaten wurden mit einer Smartphone-Kamera aufgenommen. Während
der Aufzeichnung wurden unterschiedliche Füllstände sowie verschiedene
Beleuchtungsbedingungen und Kameraperspektiven berücksichtigt. Es wurden
sowohl steigende als auch sinkende Füllstände erfasst.

Die Referenzfüllstände wurden parallel zur Videoaufnahme protokolliert
und mit Zeitstempeln versehen. Anschließend wurden die Videos mithilfe
von FFmpeg in Einzelbilder zerlegt. Über die Zeitstempel wurden die
Einzelbilder den zugehörigen Referenzfüllständen zugeordnet und
beschriftet.

Der Datensatz wurde in Trainings-, Validierungs- und Testdaten
aufgeteilt. Die Aufteilung umfasst:

-   Training: 837 Bilder
-   Validierung: 102 Bilder
-   Test: 102 Bilder
-   Gesamt: 1.041 Bilder

3. VERWENDETE METHODEN

Modellarchitektur ~~~~~~~~~~~~~~~~~

Als Grundlage dient das vortrainierte ResNet-18 aus Torchvision. Der
ursprüngliche Klassifikationskopf wurde durch einen Regressionskopf
ersetzt, der einen einzelnen kontinuierlichen Füllstandswert vorhersagt.

Zu Beginn wurden die vortrainierten Parameter eingefroren. Für die
Anpassung an die Füllstandsregression wurden die Parameter des letzten
Residual Layers (layer4) sowie des neu implementierten Regressionskopfs
freigegeben.

Hyperparameteroptimierung ~~~~~~~~~~~~~~~~~~~~~~~~~

Vor dem abschließenden Training wurde eine Random-Search-Optimierung
durchgeführt. Untersucht wurden unter anderem:

-   Lernrate
-   Batch-Größe
-   Optimierungsalgorithmus (Adam und AdamW)
-   Weight Decay
-   Scheduler-Patience

Es wurden maximal 16 Optimierungsläufe mit jeweils höchstens 25 Epochen
durchgeführt. Als Auswahlkriterium diente der MAE auf dem
Validierungsdatensatz.

Die beste untersuchte Konfiguration (Trial 13) erreichte einen
Validierungs-MAE von 9,42 mm. Verwendete Parameter:

-   Lernrate: 2,90 · 10⁻⁴
-   Batch-Größe: 16
-   Optimierer: Adam

Abschließende Trainingsläufe ~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Für das abschließende Training wurden drei Eingabekonfigurationen
untersucht:

-   224 × 224 Pixel
-   448 × 448 Pixel
-   224 × 896 Pixel

Für jede Eingabekonfiguration wurden drei unabhängige Trainingsläufe
durchgeführt, insgesamt also neun Trainingsläufe.

Die maximale Epochenzahl betrug 100. Zusätzlich wurden Early Stopping
mit einer Patience von 10 Epochen und der Scheduler ReduceLROnPlateau
mit einer Patience von 5 Epochen und einem Reduktionsfaktor von 0,5
eingesetzt.

4. SOFTWARE UND RECHENUMGEBUNG

Für die Experimente wurden zwei Rechnerumgebungen verwendet.

GPU-Rechner: - Prozessor: Intel Core i5-8250U @ 1,60 GHz -
Arbeitsspeicher: 8 GB RAM - Grafikkarte: NVIDIA GeForce RTX 3060, 12 GB
VRAM - Betriebssystem: Windows 10 Pro, 64-Bit - Python: 3.9.0 - PyTorch:
1.10.0+cu113 - Torchvision: 0.11.1+cu113 - CUDA: 11.3 - CUDA Toolkit:
11.3

CPU-Rechner: - Prozessor: Intel Core i5-8250U @ 1,60 GHz -
Arbeitsspeicher: 8 GB RAM - Grafikkarte: Intel UHD Graphics 620 -
Betriebssystem: Windows 11 Home - Python: 3.12.3 - PyTorch: 2.11.0+cpu -
Torchvision: 0.26.0+cpu - OpenCV: 4.13.0 - NumPy: 2.4.3

Weitere eingesetzte Werkzeuge: - FFmpeg zur Extraktion von Einzelbildern
aus Videos - PowerShell zur Unterstützung der Datenaufbereitung

5. ERGEBNISSE

Bewertung des ausgewählten finalen Modells
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Die Auswahl des finalen Modells erfolgte ausschließlich anhand des
Validierungs-MAE. Der erste Trainingslauf mit der Eingabekonfiguration
224 × 896 Pixel erzielte den niedrigsten Validierungs-MAE und wurde
deshalb als finales Modell ausgewählt.

Auf dem unabhängigen Testdatensatz erreichte dieses Modell:

-   MAE: 9,75 mm
-   RMSE: 12,41 mm
-   Standardabweichung: 13,00 mm

Der Testdatensatz wurde weder für das Training noch für die
Hyperparameteroptimierung oder die Modellauswahl verwendet.

Vergleich der Eingabekonfigurationen
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Für den Vergleich wurde jeweils der beste der drei Trainingsläufe einer
Eingabekonfiguration herangezogen. Die Ergebnisse auf dem Testdatensatz
lauten:

Eingabebildgröße MAE [mm]     RMSE [mm]    Standardabweichung[mm] 
224 × 224       12,52         15,09        19,37 
448 × 448       8,71          11,92        12,76 
224 × 896       9,75          12,41        13,00

Die Konfiguration 448 × 448 Pixel erzielte im Vergleich die niedrigsten
Werte für MAE, RMSE und Standardabweichung. Sie weist damit die beste
Testleistung unter den drei verglichenen Eingabekonfigurationen auf.

Wichtig: Die Konfiguration mit der besten Testleistung ist nicht mit dem
final ausgewählten Modell gleichzusetzen. Das finale Modell wurde
unabhängig davon anhand des Validierungs-MAE ausgewählt.

6. MODELLINTERPRETATION

Zur ergänzenden Untersuchung der Bildbereiche, die für die Vorhersage
relevant sind, wurde Grad-CAM verwendet. Die Visualisierungen zeigen
beispielhaft die Modellreaktionen bei unterschiedlichen tatsächlichen
Füllständen und den dazugehörigen Vorhersagen.

7. PROJEKTSTATUS

Das Projekt wurde im Rahmen der Masterarbeit an der Hochschule Merseburg
durchgeführt und abgeschlossen.

8. HINWEIS ZUR REPRODUZIERBARKEIT

Die oben genannten Ergebnisse und Versuchsbedingungen beziehen sich auf
die in der Masterarbeit dokumentierten Experimente. Für eine
vollständige Reproduktion werden zusätzlich der verwendete Quellcode,
die Datensatz- struktur, die Modellgewichte und die jeweils benötigten
Python-Pakete benötigt.