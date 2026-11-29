import os
import csv
import torch
from torch.utils.data import DataLoader

from dataset import FillLevelDataset
from model import FillLevelNet




TRAIN_DIR = "dataset/images/train1"
VAL_DIR = "dataset/images/val1"

BATCH_SIZE = 16


EPOCHS = 100


LEARNING_RATE = 2.900e-4


EARLY_STOPPING_PATIENCE = 10


LR_PATIENCE = 5
LR_FACTOR = 0.5


MAX_LEVEL = 980.0

# Speicherordner
SAVE_DIR = "saved_models"
os.makedirs(SAVE_DIR, exist_ok=True)

# CSV-Datei
CSV_PATH = os.path.join(SAVE_DIR, "training_results.csv")




device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)




train_dataset = FillLevelDataset(TRAIN_DIR)
val_dataset = FillLevelDataset(VAL_DIR)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)




model = FillLevelNet().to(device)


# Verlustfunktion
criterion = torch.nn.MSELoss()


# Optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)
"""optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)"""




scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=LR_FACTOR,
    patience=LR_PATIENCE
)





best_val_loss = float("inf")
epochs_without_improvement = 0




with open(CSV_PATH, "w", newline="", encoding="utf-8") as csv_file:

    csv_writer = csv.writer(csv_file)

    csv_writer.writerow([
        "Epoch",
        "Train_Loss",
        "Val_Loss",
        "Learning_Rate",
        "Best_Val_Loss",
        "Improved"
    ])


for epoch in range(EPOCHS):

   

    model.train()

    train_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)

        labels = labels.to(device) / MAX_LEVEL

        optimizer.zero_grad()

        prediction = model(images)

        loss = criterion(prediction, labels)

        loss.backward()

        optimizer.step()

        train_loss += loss.item()


    train_loss /= len(train_loader)


  

    model.eval()

    val_loss = 0.0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)

            labels = labels.to(device) / MAX_LEVEL

            prediction = model(images)

            loss = criterion(prediction, labels)

            val_loss += loss.item()


    val_loss /= len(val_loader)



    current_lr = optimizer.param_groups[0]["lr"]


    

    improved = False

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        epochs_without_improvement = 0

        improved = True

        # Bestes Modell speichern
        torch.save(
            model.state_dict(),
            os.path.join(
                SAVE_DIR,
                "best_model.pth"
            )
        )

    else:

        epochs_without_improvement += 1


    

    scheduler.step(val_loss)


   

    with open(
        CSV_PATH,
        "a",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        csv_writer = csv.writer(csv_file)

        csv_writer.writerow([
            epoch + 1,
            train_loss,
            val_loss,
            current_lr,
            best_val_loss,
            improved
        ])


    

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss = {train_loss:.5f} | "
        f"Val Loss = {val_loss:.5f} | "
        f"LR = {current_lr:.2e} | "
        f"Best Val Loss = {best_val_loss:.5f}"
    )


  

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

        print()
        print("Early Stopping aktiviert.")
        print(
            f"Keine Verbesserung seit "
            f"{EARLY_STOPPING_PATIENCE} Epochen."
        )

        break




print()
print("Training abgeschlossen.")
print("Bestes Modell:")
print(
    os.path.join(
        SAVE_DIR,
        "best_model.pth"
    )
)

print("Trainingsdaten:")
print(CSV_PATH)
