# ===============================
# Tkinter GUI
# ===============================
from tkinter import *
from tkinter import filedialog
import os

# ===============================
# Libraries
# ===============================
import numpy as np
import librosa
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import *
from sklearn.model_selection import train_test_split
from sklearn.ensemble import BaggingClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from PIL import Image, ImageTk
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
# ===============================
# GLOBAL VARIABLES
# ===============================
accuracy=[]
precision=[]
recall=[]
fscore=[]
all_overall_metrics=[]

categories=[]
dataset_path=""

X=Y=None
x_train=x_test=y_train=y_test=None

model_folder="model"
os.makedirs(model_folder,exist_ok=True)

# auto-load labels if exist
if os.path.exists("labels.npy"):
    categories=list(np.load("labels.npy",allow_pickle=True))

# ===============================
# CLEAR TEXT
# ===============================
def clearText():
    text.delete('1.0', END)


    
# ===============================
# FEATURE EXTRACTION
# ===============================
def extract_audio_features(audio,sr):

    try:
        if audio is None or len(audio)<512:
            return None

        audio=np.nan_to_num(audio)

        mfcc=librosa.feature.mfcc(y=audio,sr=sr,n_mfcc=20)
        chroma=librosa.feature.chroma_stft(y=audio,sr=sr)
        mel=librosa.feature.melspectrogram(y=audio,sr=sr,n_mels=20)
        contrast=librosa.feature.spectral_contrast(y=audio,sr=sr,n_bands=3)
        zcr=librosa.feature.zero_crossing_rate(y=audio)
        rms=librosa.feature.rms(y=audio)

        return np.hstack([
            np.mean(mfcc,axis=1),
            np.mean(chroma,axis=1),
            np.mean(mel,axis=1),
            np.mean(contrast,axis=1),
            np.mean(zcr),
            np.mean(rms)
        ])

    except Exception as e:
        text.insert(END,f"Feature error skipped file\n{e}\n\n")
        return None


# ===============================
# UPLOAD DATASET
# ===============================
def uploadDataset():
    clearText()
    global dataset_path,categories

    dataset_path=filedialog.askdirectory()

    if dataset_path=="":
        text.insert(END,"No directory selected\n")
        return

    categories=[d for d in os.listdir(dataset_path)
                if os.path.isdir(os.path.join(dataset_path,d))]

    if len(categories)==0:
        text.insert(END,"No class folders found!\n")
        return

    text.insert(END,"Dataset Loaded\nClasses:\n\n")
    for c in categories:
        text.insert(END,"• "+c+"\n")


# ===============================
# PREPROCESS
# ===============================
def Preprocess_Dataset():
    clearText()
    global X,Y

    # ---------- LOAD SAVED ----------
    if os.path.exists("X.npy") and os.path.exists("Y.npy"):

        X=np.load("X.npy")
        Y=np.load("Y.npy")

        if X.size>0:
            text.insert(END,"Saved Features Loaded\n")
            text.insert(END,f"Samples: {X.shape[0]}\n")

            if len(X.shape)>1:
                text.insert(END,f"Features: {X.shape[1]}\n")

            return
        else:
            text.insert(END,"Saved arrays empty → re-extracting\n\n")

    # ---------- CHECK DATASET ----------
    if dataset_path=="":
        text.insert(END,"Upload dataset first\n")
        return

    features=[]
    labels=[]
    class_to_idx={name:i for i,name in enumerate(categories)}

    text.insert(END,"Extracting Audio Features...\n\n")

    # ---------- EXTRACTION LOOP ----------
    for cls in categories:

        folder=os.path.join(dataset_path,cls)

        for file in os.listdir(folder):

            if file.lower().endswith(".wav"):

                try:
                    path=os.path.join(folder,file)
                    text.insert(END,f"Reading: {file}\n")
                    text.update()

                    audio,sr=librosa.load(path,sr=16000)

                    feat=extract_audio_features(audio,sr)

                    if feat is not None:
                        features.append(feat)
                        labels.append(class_to_idx[cls])

                except Exception as e:
                    text.insert(END,f"Skipped {file}\n")

    # ---------- NO DATA SAFETY ----------
    if len(features)==0:
        text.insert(END,"\nNo valid audio processed!\nCheck dataset.\n")
        return

    # ---------- SAVE ----------
    X=np.array(features)
    Y=np.array(labels)

    np.save("X.npy",X)
    np.save("Y.npy",Y)
    np.save("labels.npy",categories)

    text.insert(END,"\nExtraction Completed\n")
    text.insert(END,f"Samples: {X.shape[0]}\n")
    text.insert(END,f"Features: {X.shape[1]}\n")


# ===============================
# SPLIT
# ===============================
def Train_Test_Split():
    clearText()
    global x_train,x_test,y_train,y_test

    if X is None or len(X)==0:
        text.insert(END,"Run preprocess first\n")
        return

    x_train,x_test,y_train,y_test=train_test_split(
        X,Y,test_size=0.2,stratify=Y,random_state=0)

    text.insert(END,"Train test split Done\n")
    text.insert(END,f"Train: {x_train.shape}\n")
    text.insert(END,f"Test : {x_test.shape}\n")


# =========================
# METRICS
# =========================
def calculateMetrics(name, pred, true, labels):

    acc = accuracy_score(true, pred) * 100
    pre = precision_score(true, pred, average='macro', zero_division=0) * 100
    rec = recall_score(true, pred, average='macro', zero_division=0) * 100
    f1  = f1_score(true, pred, average='macro', zero_division=0) * 100

    accuracy.append(acc)
    precision.append(pre)
    recall.append(rec)
    fscore.append(f1)

    all_overall_metrics.append([name, acc, pre, rec, f1])

    text.insert(END, f"\n{name} Results\n")
    text.insert(END, "----------------------------------\n")
    text.insert(END, f"Accuracy  : {acc:.2f}%\n")
    text.insert(END, f"Precision : {pre:.2f}%\n")
    text.insert(END, f"Recall    : {rec:.2f}%\n")
    text.insert(END, f"F1 Score  : {f1:.2f}%\n\n")

    report = classification_report(true, pred, target_names=labels, zero_division=0)
    text.insert(END, "Classification Report\n")
    text.insert(END, report + "\n")

    text.see(END)

    cm = confusion_matrix(true, pred)

    plt.figure(figsize=(5,5))
    sns.heatmap(cm,annot=True,fmt="d",xticklabels=labels,yticklabels=labels,cmap="Blues")
    plt.title(name + " Confusion Matrix")
    plt.show()



def run_Bagging():

    clearText()
    global x_train, x_test, y_train, y_test, categories

    # check split
    if x_train is None:
        text.insert(END, "Please run Train-Test Split first\n")
        return

    model_path = "model/Bagging.pkl"
    os.makedirs("model", exist_ok=True)

    # ================= LOAD MODEL =================
    if os.path.exists(model_path) and os.path.getsize(model_path) > 0:
        model = joblib.load(model_path)
        text.insert(END, "Bagging Model Loaded\n\n")

    # ================= TRAIN MODEL =================
    else:
        text.insert(END, "Training Bagging Model...\n\n")
        text.update()

        from sklearn.ensemble import BaggingClassifier

        model = BaggingClassifier(
            n_estimators=50,
            random_state=42,
            n_jobs=-1
        )

        model.fit(x_train, y_train)
        joblib.dump(model, model_path)

        text.insert(END, "Model Trained and Saved\n\n")

    # ================= PREDICT =================
    y_pred = model.predict(x_test)

    # ================= METRICS =================
    calculateMetrics("Bagging", y_pred, y_test, categories)
def run_ETC():
    clearText()
    global x_train,x_test,y_train,y_test,categories

    # check split
    if x_train is None:
        text.insert(END,"Please run Train-Test Split first\n")
        return

    

    model_path = "model/ETC.pkl"
    os.makedirs("model",exist_ok=True)

    # ================= LOAD MODEL =================
    if os.path.exists(model_path) and os.path.getsize(model_path)>0:
        ETC = joblib.load(model_path)
        text.insert(END,"ETC Loaded\n\n")

    # ================= TRAIN MODEL =================
    else:
        text.insert(END,"Training ETC Model...\n\n")
        text.update()

        ETC = ExtraTreesClassifier()
        ETC.fit(x_train,y_train)
        joblib.dump(ETC,model_path)

        text.insert(END,"Model Trained and Saved\n\n")

    # ================= PREDICT =================
    y_pred = ETC.predict(x_test)

    # ================= METRICS =================
    calculateMetrics("ETC", y_pred, y_test, categories)
            

def run_MLP():
    
    clearText()
    global x_train, x_test, y_train, y_test, categories

    # check split
    if x_train is None:
        text.insert(END, "Please run Train-Test Split first\n")
        return

    model_path = "model/MLP.pkl"
    os.makedirs("model", exist_ok=True)

    # ================= LOAD MODEL =================
    if os.path.exists(model_path) and os.path.getsize(model_path) > 0:
        model = joblib.load(model_path)
        text.insert(END, "MLP Model Loaded\n\n")

    # ================= TRAIN MODEL =================
    else:
        text.insert(END, "Training MLP Model...\n\n")
        text.update()

        from sklearn.neural_network import MLPClassifier

        model = MLPClassifier(
            hidden_layer_sizes=(100,),
            max_iter=300,
            random_state=42
        )

        model.fit(x_train, y_train)
        joblib.dump(model, model_path)

        text.insert(END, "Model Trained and Saved\n\n")

    # ================= PREDICT =================
    y_pred = model.predict(x_test)

    # ================= METRICS =================
    calculateMetrics("MLP", y_pred, y_test, categories)

def run_SVC():
    clearText()
    global x_train, x_test, y_train, y_test, categories

    from sklearn.svm import SVC
    import os
    import joblib

    # check split
    if x_train is None:
        text.insert(END, "Please run Train-Test Split first\n")
        return

    model_path = os.path.join("model/SV.pkl")
    os.makedirs("model", exist_ok=True)

    # ================= LOAD MODEL =================
    if os.path.exists(model_path) and os.path.getsize(model_path) > 0:
        model = joblib.load(model_path)
        text.insert(END, "SVC Model Loaded\n\n")

    # ================= TRAIN MODEL =================
    else:
        text.insert(END, "Training SVC Model...\n\n")
        text.update()

        model = SVC()   # ✅ correct model
        model.fit(x_train, y_train)

        joblib.dump(model, model_path)   # ✅ correct saving

        text.insert(END, "Model Trained and Saved\n\n")

    # ================= PREDICT =================
    y_pred = model.predict(x_test)

    # ================= METRICS =================
    calculateMetrics("SVC", y_pred, y_test, categories)

def run_RandomForest():
    clearText()
    global x_train, x_test, y_train, y_test, categories

    # check split
    if x_train is None:
        text.insert(END, "Please run Train-Test Split first\n")
        return

    model_path = "model/RandomForest.pkl"

    if os.path.exists(model_path):
        model = joblib.load(model_path)
        text.insert(END, "Saved Random Forest Loaded\n\n")

    else:
        text.insert(END, "Training Random Forest...\n\n")
        text.update()

        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            n_jobs=-1,
            random_state=42
        )

        model.fit(x_train, y_train)
        joblib.dump(model, model_path)

        text.insert(END, "Model Trained and Saved\n\n")

    y_pred = model.predict(x_test)

    calculateMetrics("Random Forest", y_pred, y_test, categories)
def showComparisonGraph():
    clearText()

    if len(all_overall_metrics) == 0:
        text.insert(END, "Run models first\n")
        return

    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    df = pd.DataFrame(all_overall_metrics,
                      columns=["Algorithm", "Accuracy", "Precision", "Recall", "F1"])

    df = df.sort_values(by="Accuracy", ascending=False)

    plt.figure(figsize=(12, 8))
    for i, m in enumerate(["Accuracy", "Precision", "Recall", "F1"]):
        plt.subplot(2, 2, i + 1)
        sns.barplot(x="Algorithm", y=m, data=df)
        plt.xticks(rotation=15)
        plt.title(m)

    plt.tight_layout()
    plt.show()

    text.insert(END, "Comparison Graph Generated Successfully\n")

def predict_audio():
    clearText()
    global categories

    model_path = "model/MLP.pkl"

    # ---------- check model ----------
    if not os.path.exists(model_path):
        text.insert(END,"MLP\n")
        return

    # ---------- choose file ----------
    file_path = filedialog.askopenfilename(
        title="Select Audio File",
        filetypes=[("WAV files","*.wav")]
    )

    if file_path=="":
        text.insert(END,"No file selected\n")
        return

    text.insert(END,"Selected File:\n"+file_path+"\n\n")

    # ---------- load model ----------
    model = joblib.load(model_path)

    # ---------- load audio ----------
    try:
        audio,sr = librosa.load(file_path,sr=16000)
    except:
        text.insert(END,"Error reading audio file\n")
        return

    # ---------- extract features ----------
    feat = extract_audio_features(audio,sr)

    if feat is None:
        text.insert(END,"Feature extraction failed\n")
        return

    feat = feat.reshape(1,-1)

    # ---------- predict ----------
    pred = model.predict(feat)[0]
    predicted_class = categories[pred]

    # ---------- print result ----------
    text.insert(END,"Prediction Result\n")
    text.insert(END,"-------------------------\n")
    text.insert(END,f"Predicted Class : {predicted_class}\n")

    # ---------- waveform plot ----------
    plt.figure(figsize=(12,4))
    plt.plot(audio)
    plt.title(os.path.basename(file_path)+"  →  "+predicted_class)
    plt.xlabel("Time")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.show()


# ===============================
# Exit
# ===============================
def close():
    main.destroy()


# ===============================
# GUI Window
# ===============================
main = Tk()
main.title("Dysarthric Speech Patterns Prediction for Clinical and Assistive Applications")

screen_width = main.winfo_screenwidth()
screen_height = main.winfo_screenheight()
main.geometry(f"{screen_width}x{screen_height}")

# ===============================
# Title
# ===============================
title_font = ('times', 16, 'bold')
title = Label(main, text='Dysarthric Speech Patterns Prediction for Clinical and Assistive Applications')
title.config(bg='lightpink', fg='black')
title.config(font=title_font)
title.config(height=3, width=120)
title.place(x=0, y=5)

# ===============================
# Buttons
# ===============================
btn_style = {
    "font": ('times',12,'bold'),
    "width": 20,
    "bd": 4,
    "relief": "raised",
    "activeforeground": "white"
}
Button(main,text="Upload Dataset",command=uploadDataset,
       bg="#3498db",fg="white",activebackground="#2980b9",**btn_style).place(x=20,y=120)

Button(main,text="Extract Features",command=Preprocess_Dataset,
       bg="#9b59b6",fg="white",activebackground="#8e44ad",**btn_style).place(x=20,y=160)

Button(main,text="Train Test Split",command=Train_Test_Split,
       bg="#1abc9c",fg="white",activebackground="#16a085",**btn_style).place(x=20,y=200)

Button(main,text="Bagging",command=run_Bagging,
       bg="#e67e22",fg="white",activebackground="#d35400",**btn_style).place(x=20,y=240)
    
Button(main,text="ETC",command=run_ETC,
       bg="#e67e22",fg="white",activebackground="#d35400",**btn_style).place(x=20, y=280)

Button(main,text="MLP",command=run_MLP,
       bg="#e67e22",fg="white",activebackground="#d35400",**btn_style).place(x=20, y=320)

Button(main,text="SVM",command=run_SVC,
       bg="#f39c12",fg="white",activebackground="#e67e22",**btn_style).place(x=20,y=360)

Button(main,text="Random Forest",command=run_RandomForest,
    bg="#27ae60",fg="white",activebackground="#1e8449",**btn_style).place(x=20,y=400)

Button(main,text="Comparison Graph",command=showComparisonGraph,
       bg="#2ecc71",fg="white",activebackground="#27ae60",**btn_style).place(x=20,y=440)

Button(main,text="Predict Audio",command=predict_audio,
       bg="#e74c3c",fg="white",activebackground="#c0392b",**btn_style).place(x=20,y=480)

Button(main,text="Exit",command=close,
       bg="#34495e",fg="white",activebackground="#2c3e50",**btn_style).place(x=20,y=520)



from PIL import Image, ImageTk
from tkinter import Label

main.update()

bg_image = Image.open("chitti.jpg")
bg_image = bg_image.resize(
    (main.winfo_width(), main.winfo_height()),
    Image.LANCZOS
)

bg_photo = ImageTk.PhotoImage(bg_image)

bg_label = Label(main, image=bg_photo)
bg_label.place(x=0, y=0, relwidth=1, relheight=1)

main.bg_photo = bg_photo
bg_label.lower()



font1 = ('times', 12, 'bold')
text=Text(main,height=20,width=70)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=350,y=120)
text.config(font=font1)


main.mainloop()
