import json, os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from skl2onnx import to_onnx
import onnxruntime as ort

CSV_PATH = r"D:\sign_language_project\data\landmarks.csv"
OUT_DIR = r"D:\sign_language_project\docs"
MAX_MB = 25
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)
X = df.drop("label", axis=1).values.astype(np.float32)
y = df["label"].values
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# (trees, max_depth, min_samples_leaf), from larger to smaller
configs = [(40, 14, 10), (40, 12, 20), (30, 12, 30), (30, 10, 40), (20, 10, 60)]
path = os.path.join(OUT_DIR, "model.onnx")

for n, depth, leaf in configs:
    print(f"\nTrying trees={n}, depth={depth}, min_leaf={leaf}")
    model = RandomForestClassifier(
        n_estimators=n, max_depth=depth, min_samples_leaf=leaf,
        random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print("  Test accuracy:", round(acc * 100, 2), "%")
    try:
        onx = to_onnx(model, X[:1], options={id(model): {"zipmap": False}}, target_opset=15)
        data = onx.SerializeToString()
    except Exception as e:
        print("  Export failed:", type(e).__name__)
        continue
    mb = len(data) / 1e6
    print("  ONNX size MB:", round(mb, 1))
    if mb > MAX_MB:
        continue
    with open(path, "wb") as f:
        f.write(data)
    classes = [str(c) for c in model.classes_]
    with open(os.path.join(OUT_DIR, "labels.json"), "w") as f:
        json.dump(classes, f)
    sess = ort.InferenceSession(path)
    out = sess.run(None, {sess.get_inputs()[0].name: X_test[:500]})
    probs = [o for o in out if o.ndim == 2][0]
    agree = (probs.argmax(1) == model.predict_proba(X_test[:500]).argmax(1)).mean()
    print("  ONNX vs sklearn agreement:", agree)
    print("\nSAVED. Use this one.")
    break
else:
    print("\nNo config fit. Tell me the output.")