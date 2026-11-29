import os
import cv2
import torch
import numpy as np

from model import FillLevelNet
import matplotlib.pyplot as plt

# Einstellungen
tat_full=[]
vorhersage=[]
fehler=[]

MODEL_PATH = "ergbnisse_auschneid_448/Lauf2/best_model.pth"
TEST_DIR = "dataset/images/test1"

MAX_LEVEL = 980.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)


# Modell laden

model = FillLevelNet()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.to(device)
model.eval()


# Test
st=0.0
mae2=0.0
co2=0.0
st2=0.0
mae4=0.0
co4=0.0
st4=0.0
mae6=0.0
co6=0.0
st6=0.0
mae8=0.0
co8=0.0
st8=0.0
mae1=0.0
co1=0.0
st1=0.0
rmse2=0.0
rmse4=0.0
rmse6=0.0
rmse8=0.0
rmse1=0.0
mae = 0.0
rmse = 0.0
count = 0
fehler=[[],[],[],[],[]]
for file in sorted(os.listdir(TEST_DIR)):

    if not file.endswith((".png", ".jpg", ".jpeg")):
        continue

    image = cv2.imread(os.path.join(TEST_DIR, file))

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image = cv2.resize(image, (448, 448))

    image = image.astype(np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    image = (image - mean) / std

    image = np.transpose(image, (2, 0, 1))

    image = torch.from_numpy(image).float().unsqueeze(0).to(device)

    with torch.no_grad():
        prediction = model(image)

    prediction = prediction.item() * MAX_LEVEL

    prediction = max(0, min(prediction, MAX_LEVEL))

    target = float(os.path.splitext(file)[0])

    error = prediction - target

    mae += abs(error)
    rmse += error ** 2
    count += 1
    if (target>0 and target<201):
        fehler[0].append(error)
        mae2+= abs(error)
        co2+=1
        rmse2 += error ** 2
    elif (target>200 and target<401):
        fehler[1].append(error)
        mae4+= abs(error)
        co4+=1
        rmse4 += error ** 2
    elif (target>400 and target<601):
         fehler[2].append(error)
         mae6+= abs(error)
         co6+=1
         rmse6 += error ** 2
    elif (target>600 and target<801):
        fehler[3].append(error)
        mae8+= abs(error)
        co8+=1
        rmse8 += error ** 2
    else:
        fehler[4].append(error)
        mae1+= abs(error)
        co1+=1
        rmse1 += error ** 2
        
    tat_full.append(target)
    vorhersage.append(prediction)
    fehler.append(error)
    
    """print(
        f"{file:15s} "
        f"Target={target:6.1f} mm "
        f"Prediction={prediction:6.1f} mm "
        f"Error={error:6.1f} mm"
    )"""

mae /= count
"""
mae2 /= co2
mae4 /= co4
mae6 /= co6
mae8 /= co8
mae1 /= co1
rmse2=np.sqrt(rmse2/co2)
rmse4=np.sqrt(rmse4/co4)
rmse6=np.sqrt(rmse6/co6)
rmse8=np.sqrt(rmse8/co8)
rmse1=np.sqrt(rmse1/co1)
"""
rmse = np.sqrt(rmse / count)


for j in fehler[0]:
    st2+=(j-mae2)**2
    st+=(j-mae)**2
for j in fehler[1]:
    st4+=(j-mae4)**2
    st+=(j-mae)**2
for j in fehler[2]:
    st6+=(j-mae6)**2  
for j in fehler[3]:
    st8+=(j-mae8)**2
    st+=(j-mae)**2
for j in fehler[4]:
    st1+=(j-mae1)**2
    st+=(j-mae)**2
st2=np.sqrt(st2/(co2-1))
st4=np.sqrt(st4/(co4-1))
st6=np.sqrt(st6/(co6-1))
st8=np.sqrt(st8/(co8-1))
st1=np.sqrt(st1/(co1-1))
st=np.sqrt(st/(count-1))
print("mae",mae,"rmse",rmse,"standardabweichung",st)
"""
#print("mae von 200mm:",mae2,"rmse von 200",rmse2,"mae von 400mm:",mae4,"rmse von 400",rmse4,"mae von 600mm:",mae6,"rmse von 600",rmse6,"mae von 800mm:",mae8,"rmse von 800",rmse8,"mae von 1000mm:",mae1,"rmse von 1000",rmse1)
print("standardabweichung von 200mm",st2,"standardabweichung von 400mm",st4,"standardabweichung von 600mm",st6,"standardabweichung von 800mm",st8,"standardabweichung von 1000mm",st1,"gesammt standard abweichung ist",st)

x = np.linspace(0, 980, 500)

# Näherungsweiser 95-%-Streubereich
untere_grenze = x - 1.96 * st
obere_grenze = x + 1.96 * st
plt.figure(figsize=(8, 6))

plt.scatter(
    tat_full,
    vorhersage,
    alpha=0.7
)

plt.plot(
    [0, 980],
    [0, 980],
    linestyle="--",
    label="Ideallinie"
)
plt.fill_between(
    x,
    untere_grenze,
    obere_grenze,
    alpha=0.2,
    label=r"95-%-Streubereich $\pm 1{,}96s$"
)

plt.xlabel("Tatsächlicher Füllstand [mm]")
plt.ylabel("Vorhergesagter Füllstand [mm]")

plt.xlim(0, 980)
plt.ylim(0, 980)

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    "fuellstand_vorhersage.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()"""