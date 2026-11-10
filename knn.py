
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# 1. Datos: [accion, exploracion, estrategia]
X = [
    [9, 3, 2], [8, 4, 2], [10, 2, 1], [7, 5, 3],
    [3, 9, 2], [2, 10, 1], [4, 8, 3], [3, 7, 2],
    [2, 3, 9], [1, 4, 10], [3, 2, 8], [4, 3, 7],
    [8, 6, 2], [5, 9, 3], [2, 5, 8], [7, 3, 4],
    [4, 6, 7], [9, 5, 1], [3, 8, 4], [5, 2, 9]
]

y = [
    "Accion", "Accion", "Accion", "Accion",
    "Aventura", "Aventura", "Aventura", "Aventura",
    "Estrategia", "Estrategia", "Estrategia", "Estrategia",
    "Accion", "Aventura", "Estrategia", "Accion",
    "Estrategia", "Accion", "Aventura", "Estrategia"
]

# 2. Separar datos para entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 3. Normalizar los datos
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Crear y entrenar el modelo KNN
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# 5. Evaluar el modelo
predicciones = knn.predict(X_test)
precision = accuracy_score(y_test, predicciones)

print("=== CLASIFICADOR KNN DE VIDEOJUEGOS ===")
print(f"Precision del modelo: {precision * 100:.2f}%")

# 6. Clasificar videojuegos nuevos
nuevos = [
    [9, 2, 1],
    [2, 9, 3],
    [2, 3, 9]
]

nuevos_escalados = scaler.transform(nuevos)
resultados = knn.predict(nuevos_escalados)
probabilidades = knn.predict_proba(nuevos_escalados)

for i, resultado in enumerate(resultados):
    confianza = max(probabilidades[i]) * 100
    print(f"Videojuego {i + 1}: {resultado}")
    print(f"Confianza estimada: {confianza:.1f}%")

# 7. Mostrar matriz de confusion
cm = confusion_matrix(y_test, predicciones, labels=knn.classes_)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=knn.classes_
)

disp.plot()
plt.title("Matriz de confusion - KNN")
plt.tight_layout()
plt.show()

# 8. Graficar videojuegos
plt.figure(figsize=(8, 5))

for genero in sorted(set(y)):
    indices = [
        i for i, etiqueta in enumerate(y)
        if etiqueta == genero
    ]

    plt.scatter(
        [X[i][0] for i in indices],
        [X[i][1] for i in indices],
        label=genero
    )

plt.xlabel("Nivel de accion")
plt.ylabel("Nivel de exploracion")
plt.title("Clasificacion de videojuegos con KNN")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
